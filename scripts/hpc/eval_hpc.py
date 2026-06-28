"""TRIDENT comprehensive HPC evaluation — produces every table in the paper.

Outputs:
  results/hpc_eval.json        — all metrics in machine-readable form
  Stdout                       — all LaTeX table rows, copy-paste ready

Tables produced:
  T1  — image- and subject-level classification (macro-F1, bal-acc, ECE, Brier)
  T2  — per-QF degradation sweep (action distribution + macro-F1)
  T3  — equity: referral rate by Fitzpatrick phototype and country
  T4  — ablation: confidence-only vs. cost rule (mean clinical cost, val set)
  T5  — impetiginization detection (precision, recall, F1, AUROC)
  T6  — clinical utility: tau_imp sweep on test set

Optionally ensembles all seed checkpoints found in out_dir.

Usage:
    python scripts/hpc/eval_hpc.py \\
        --ckpt_dir results/hpc_single \\
        --best_seed 42 \\
        --arch single \\
        --ensemble          # average all 3 seeds (optional, recommended)
"""
import argparse, json, os, sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HUGGINGFACE_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import cv2
cv2.setNumThreads(0)

import numpy as np
import torch
from sklearn.metrics import classification_report

from trident import config, data as D, metrics as Met, calibrate, triage, model as M

# ── args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt_dir",   default="results/hpc_single")
parser.add_argument("--best_seed",  type=int, default=42)
parser.add_argument("--arch",       default="single", choices=["single", "dual"])
parser.add_argument("--ensemble",   action="store_true",
                    help="Average calibrated probabilities from all seed checkpoints")
parser.add_argument("--out",        default="results/hpc_eval.json")
args = parser.parse_args()

def log(msg): print(msg, flush=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
config.seed_everything(42)
log(f"Device: {DEVICE}  ensemble={args.ensemble}")

# ── data ──────────────────────────────────────────────────────────────────────
label_csv  = os.environ.get("PASSION_LABEL_CSV",
             str(REPO / "PASSION_MICCAI_2024" / "label.csv"))
split_csv  = os.environ.get("PASSION_SPLIT_CSV",
             str(REPO / "PASSION_project" / "MICCAI_2024" / "PASSION_split.csv"))
images_dir = os.environ.get("PASSION_IMAGES_DIR",
             str(REPO / "PASSION_MICCAI_2024" / "images"))

df     = D.load_labels(label_csv, split_csv)
img_df = D.build_image_table(df, images_dir)
sp     = D.make_splits(df)
val_f  = D.frame_for(img_df, sp["val"])
test_f = D.frame_for(img_df, sp["test"])
log(f"val {len(val_f)} | test {len(test_f)} images")


# ── inference helper ──────────────────────────────────────────────────────────
def infer(net, frame, fixed_qf=None):
    """Return dict of arrays: logits, q, p_imp, y, impetig, q_true, subject_id."""
    from torch.utils.data import DataLoader
    ds = D.PassionDataset(frame, train=False, fixed_qf=fixed_qf)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0,
                    pin_memory=(DEVICE == "cuda"))
    LG, QP, IL, Y, IM, QT = [], [], [], [], [], []
    net.eval()
    with torch.no_grad():
        for xb, yb, ib, qb in dl:
            lg, qp, il = net(xb.to(DEVICE))
            LG.append(lg.cpu().numpy())
            QP.append(torch.sigmoid(qp).cpu().numpy())
            IL.append(torch.sigmoid(il).cpu().numpy())
            Y.append(yb.numpy()); IM.append(ib.numpy()); QT.append(qb.numpy())
    return {
        "logits":    np.concatenate(LG), "q":      np.concatenate(QP),
        "p_imp":     np.concatenate(IL), "y":      np.concatenate(Y),
        "impetig":   np.concatenate(IM), "q_true": np.concatenate(QT),
        "subject_id": frame["subject_id"].values,
    }


def load_net(seed):
    ckpt = REPO / args.ckpt_dir / f"best_model_{args.arch}_seed{seed}.pt"
    net  = M.build_model(args.arch, pretrained=False).to(DEVICE)
    net.load_state_dict(torch.load(str(ckpt), map_location=DEVICE))
    net.eval()
    return net


def calibrate_net(net, fixed_qf=None):
    """Fit temperature on val; return (T, scale_fn, val_preds_dict)."""
    vp = infer(net, val_f, fixed_qf=fixed_qf)
    T, scale = calibrate.fit_temperature(vp["logits"], vp["y"])
    return T, scale, vp


# ── load model(s) and calibrate ───────────────────────────────────────────────
ckpt_dir = REPO / args.ckpt_dir
seed_ckpts = sorted(ckpt_dir.glob(f"best_model_{args.arch}_seed*.pt"))
seeds_found = [int(p.stem.split("seed")[1]) for p in seed_ckpts]
log(f"Checkpoints found: {seeds_found}")

if args.ensemble and len(seeds_found) > 1:
    log("Building ensemble...")
    all_val_probs, all_test_logits, all_test_q, all_test_pimp = [], [], [], []
    temperatures = {}
    net0 = load_net(seeds_found[0])
    ref_val  = infer(net0, val_f)
    ref_test = infer(net0, test_f)
    for s in seeds_found:
        net = load_net(s)
        T, scale, vp = calibrate_net(net)
        temperatures[s] = T
        all_val_probs.append(scale(vp["logits"]))
        tp = infer(net, test_f)
        all_test_logits.append(tp["logits"])
        all_test_q.append(tp["q"])
        all_test_pimp.append(tp["p_imp"])
    # Average calibrated val probs; average then re-calibrate for test
    ens_val_prob  = np.mean(all_val_probs, axis=0)
    # For test: average raw logits then apply best-seed temperature
    best_T = temperatures[args.best_seed]
    ens_test_logits = np.mean(all_test_logits, axis=0)
    from trident.calibrate import softmax_np
    tprob  = softmax_np(ens_test_logits / best_T)
    q      = np.mean(all_test_q, axis=0)
    p_imp  = np.mean(all_test_pimp, axis=0)
    log(f"Ensemble of {len(seeds_found)} seeds. Best T={best_T:.4f}")
    net_for_sweep = load_net(args.best_seed)  # use best seed for QF sweep
    T_report = best_T
else:
    net = load_net(args.best_seed)
    T_report, scale, vp = calibrate_net(net)
    tp    = infer(net, test_f)
    tprob = scale(tp["logits"])
    q     = tp["q"]
    p_imp = tp["p_imp"]
    ens_val_prob = scale(vp["logits"])
    net_for_sweep = net
    log(f"Single model (seed {args.best_seed})  T={T_report:.4f}")

y    = infer(net_for_sweep, test_f)["y"] if args.ensemble else tp["y"]
imp  = infer(net_for_sweep, test_f)["impetig"].astype(int) if args.ensemble else tp["impetig"].astype(int)
pred = tprob.argmax(1)

# Reload clean references
tp_ref  = infer(net_for_sweep, test_f)
y       = tp_ref["y"]
imp     = tp_ref["impetig"].astype(int)
sids    = tp_ref["subject_id"]

# ── T1: image-level classification ───────────────────────────────────────────
log("\n" + "="*70)
log("T1: Classification metrics")
mf1   = Met.macro_f1(y, pred)
bacc  = Met.bal_acc(y, pred)
ece   = Met.ece(tprob, y)
brier = Met.brier_multiclass(tprob, y)
log(f"  Test macro-F1:     {mf1:.4f}")
log(f"  Test balanced-acc: {bacc:.4f}")
log(f"  ECE:               {ece:.4f}")
log(f"  Brier:             {brier:.4f}")
log(classification_report(y, pred, target_names=config.CLASS_NAMES, digits=3))

# ── T1 continued: subject-level metrics ───────────────────────────────────────
subj_probs, subj_ids = Met.subject_aggregate(sids, tprob)
# Subject labels: mode of image labels per subject
import pandas as pd
subj_df = pd.DataFrame({"sid": sids, "y": y})
subj_true = subj_df.groupby("sid")["y"].agg(lambda x: x.mode()[0]).reindex(subj_ids).values
subj_pred = subj_probs.argmax(1)
subj_mf1  = Met.macro_f1(subj_true, subj_pred)
subj_bacc = Met.bal_acc(subj_true, subj_pred)
log(f"  Subject macro-F1:  {subj_mf1:.4f}")
log(f"  Subject bal-acc:   {subj_bacc:.4f}")

# ── T1 LaTeX ──────────────────────────────────────────────────────────────────
log("\n% ── T1 LaTeX ──")
print(f"  TRIDENT (ours)  &  {mf1:.3f}  &  {subj_mf1:.3f}  &  {bacc:.3f}  &  \\textbf{{{subj_bacc:.3f}}}  &  {ece:.3f}  &  {brier:.3f}  \\\\")

# ── T5: impetiginization ──────────────────────────────────────────────────────
log("\n" + "="*70)
log("T5: Impetiginization detection")
n_pos   = int(imp.sum())
n_total = len(imp)
log(f"  Impetiginized: {n_pos}/{n_total} ({100*n_pos/n_total:.1f}%)")
imp_m = Met.impetig_metrics(p_imp, imp, thresh=0.5)
log(f"  Precision: {imp_m['precision']:.3f}  Recall: {imp_m['recall']:.3f}  "
    f"F1: {imp_m['f1']:.3f}  AUROC: {imp_m['auroc']:.3f}")
log("\n% ── T5 LaTeX ──")
print(f"  TRIDENT impetig.\\ head  &  \\textbf{{{imp_m['precision']:.3f}}}  &  "
      f"{imp_m['recall']:.3f}  &  \\textbf{{{imp_m['f1']:.3f}}}  &  "
      f"\\textbf{{{imp_m['auroc']:.3f}}}  \\\\")

# ── T2: per-QF degradation sweep ─────────────────────────────────────────────
log("\n" + "="*70)
log("T2: Per-QF degradation sweep (this takes a few minutes...)")
QF_SWEEP = [100, 90, 80, 70, 60, 50, 40, 30]
TAU_U, TAU_Q, TAU_IMP = 0.3, 0.5, 0.5

# Get val calibration scale for sweep
_, qf_scale, _ = calibrate_net(net_for_sweep)

qf_rows = []
for qf in QF_SWEEP:
    qf_tp = infer(net_for_sweep, test_f, fixed_qf=qf)
    qf_prob  = qf_scale(qf_tp["logits"])
    qf_pred  = qf_prob.argmax(1)
    qf_mf1   = Met.macro_f1(qf_tp["y"], qf_pred)
    qf_acts  = triage.cost_rule(qf_prob, qf_tp["q"], qf_tp["p_imp"], TAU_IMP, TAU_Q, TAU_U)
    retake_r = float((qf_acts == 0).mean())
    treat_r  = float((qf_acts == 1).mean())
    refer_r  = float((qf_acts == 2).mean())
    mean_q   = float(qf_tp["q"].mean())
    qf_rows.append({
        "qf": qf, "macro_f1": round(qf_mf1, 3),
        "retake_pct": round(retake_r*100, 1), "treat_pct": round(treat_r*100, 1),
        "refer_pct": round(refer_r*100, 1), "mean_q": round(mean_q, 3),
    })
    log(f"  QF={qf:3d}  F1={qf_mf1:.3f}  retake={retake_r*100:.1f}%  "
        f"treat={treat_r*100:.1f}%  refer={refer_r*100:.1f}%  mean_q={mean_q:.3f}")

log("\n% ── T2 LaTeX ──")
for r in qf_rows:
    print(f"  {r['qf']} & {r['macro_f1']:.3f} & {r['retake_pct']:.1f} & "
          f"{r['treat_pct']:.1f} & {r['refer_pct']:.1f} & {r['mean_q']:.3f} \\\\")

# ── T3: equity ────────────────────────────────────────────────────────────────
log("\n" + "="*70)
log("T3: Equity analysis")
acts_test = triage.cost_rule(tprob, q, p_imp, TAU_IMP, TAU_Q, TAU_U)

equity_results = {}
for col_try in ["fitzpatrick_type", "Fitzpatrick_type", "Fitzpatrick", "fitz", "skin_type"]:
    if col_try in test_f.columns:
        burdens = Met.equity_referral_burden(acts_test, test_f[col_try].values)
        equity_results["fitzpatrick"] = burdens
        log(f"  Fitzpatrick ({col_try}): disparity={burdens['disparity']:.3f}")
        for g, r in sorted(burdens["per_group"].items()):
            log(f"    Type {g}: {r:.3f}")
        break
else:
    log("  [Fitzpatrick column not found in test frame — skipping]")
    equity_results["fitzpatrick"] = None

for col_try in ["country", "Country"]:
    if col_try in test_f.columns:
        burdens = Met.equity_referral_burden(acts_test, test_f[col_try].values)
        equity_results["country"] = burdens
        log(f"  Country ({col_try}): disparity={burdens['disparity']:.3f}")
        for g, r in sorted(burdens["per_group"].items()):
            log(f"    {g}: {r:.3f}")
        break
else:
    log("  [Country column not found in test frame — skipping]")
    equity_results["country"] = None

# ── T4: ablation (on val set) ─────────────────────────────────────────────────
log("\n" + "="*70)
log("T4: Triage policy ablation (val set)")
val_pred_class = ens_val_prob.argmax(1)
val_y    = vp["y"]
val_imp  = vp["impetig"].astype(int)
val_q    = vp["q"]
val_pimp = vp["p_imp"]

# 1. Confidence-only baseline (single threshold, no retake, no safety gate)
best_conf = triage.select_tau_u_confidence(
    ens_val_prob, val_y, val_imp, val_pred_class,
    tau_u_grid=np.linspace(0.1, 0.6, 11), safety_floor=0.15,  # relaxed floor
)
if best_conf:
    conf_acts = triage.confidence_only_rule(ens_val_prob, best_conf["tau_u"])
    conf_cost = triage.total_cost(conf_acts, val_y, val_pred_class, val_imp)
else:
    conf_acts = triage.confidence_only_rule(ens_val_prob, 0.3)
    conf_cost = triage.total_cost(conf_acts, val_y, val_pred_class, val_imp)
log(f"  Confidence-only cost (val): {conf_cost:.4f}  (tau_u={best_conf['tau_u'] if best_conf else 0.3:.2f})")

# 2. Cost rule (source-aware)
rule_acts = triage.cost_rule(ens_val_prob, val_q, val_pimp, TAU_IMP, TAU_Q, TAU_U)
rule_cost = triage.total_cost(rule_acts, val_y, val_pred_class, val_imp)
log(f"  Cost rule (val):            {rule_cost:.4f}")

# 3. Tuned cost rule (threshold selection on val)
best_tau = triage.select_thresholds(
    ens_val_prob, val_q, val_pimp, val_y, val_imp, val_pred_class,
    tau_imp_grid=np.linspace(0.1, 0.7, 7),
    tau_q_grid=np.linspace(0.3, 0.7, 5),
    tau_u_grid=np.linspace(0.1, 0.5, 5),
    safety_floor=0.15,
)
if best_tau:
    tuned_acts = triage.cost_rule(ens_val_prob, val_q, val_pimp,
                                  best_tau["tau_imp"], best_tau["tau_q"], best_tau["tau_u"])
    tuned_cost = triage.total_cost(tuned_acts, val_y, val_pred_class, val_imp)
    log(f"  Tuned cost rule (val):      {tuned_cost:.4f}  thresholds={best_tau}")
else:
    tuned_cost = rule_cost
    log(f"  Tuned cost rule: no valid threshold found with safety_floor=0.15")

log("\n% ── T4 LaTeX ──")
print(f"  Confidence-only deferral (baseline) & {conf_cost:.4f} \\\\")
print(f"  Cost rule (default thresholds)      & {rule_cost:.4f} \\\\")
if best_tau:
    print(f"  Cost rule (tuned on val)            & \\textbf{{{tuned_cost:.4f}}} \\\\")

# ── T4 test-set cost (for reporting) ──────────────────────────────────────────
conf_acts_test = triage.confidence_only_rule(tprob, best_conf["tau_u"] if best_conf else 0.3)
conf_cost_test = triage.total_cost(conf_acts_test, y, pred, imp)
rule_cost_test = triage.total_cost(acts_test, y, pred, imp)
log(f"\n  [Test-set costs]  confidence-only={conf_cost_test:.4f}  cost-rule={rule_cost_test:.4f}")

# ── Risk-coverage ──────────────────────────────────────────────────────────────
log("\n" + "="*70)
log("Risk-coverage curve")
correct = (pred == y).astype(float)
conf    = tprob.max(axis=1)
covs, risks, aurc = Met.risk_coverage(conf, correct)
risk_at_80 = Met.selective_risk_at_coverage(conf, correct, 0.80)
cov_at_10  = Met.coverage_at_risk(conf, correct, 0.10)
log(f"  AURC = {aurc:.4f}")
log(f"  Risk at 80% coverage = {risk_at_80:.4f}")
log(f"  Coverage at <=10% risk = {cov_at_10:.4f} ({cov_at_10*100:.1f}%)")

# ── T6: clinical utility sweep ────────────────────────────────────────────────
log("\n" + "="*70)
log("T6: Clinical utility sweep (test set)")
TAU_IMP_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
log(f"  {'tau':>5}  {'Sens':>6}  {'Spec':>6}  {'Refer%':>7}  {'Savings%':>9}  {'Cost':>6}  {'Imp->treat':>10}")
log("  " + "-"*60)
cu_rows = []
for ti in TAU_IMP_GRID:
    pp    = (p_imp >= ti).astype(int)
    tp_c  = int(((imp == 1) & (pp == 1)).sum())
    tn_c  = int(((imp == 0) & (pp == 0)).sum())
    fp_c  = int(((imp == 0) & (pp == 1)).sum())
    sens  = tp_c / max(n_pos, 1)
    spec  = tn_c / max(n_total - n_pos, 1)
    prec  = tp_c / max(tp_c + fp_c, 1)
    f1_i  = 2 * prec * sens / max(prec + sens, 1e-9)
    ai    = triage.cost_rule(tprob, q, p_imp, tau_imp=ti, tau_q=TAU_Q, tau_u=TAU_U)
    rr    = float((ai == 2).mean())
    cost  = triage.total_cost(ai, y, pred, imp)
    sav   = (1 - rr) * 100
    itr   = int(((imp == 1) & (ai == 1)).sum())
    cu_rows.append({"tau_imp": ti, "sensitivity": round(sens,3), "specificity": round(spec,3),
                    "refer_rate": round(rr,3), "savings_pct": round(sav,1),
                    "mean_cost": round(cost,4), "imp_treated": itr})
    log(f"  {ti:.1f}   {sens:>6.3f}  {spec:>6.3f}  {rr*100:>6.1f}%  "
        f"{sav:>8.1f}%  {cost:>6.4f}  {itr:>4}/{n_pos}")

log("\n% ── T6 LaTeX ──")
for r in cu_rows:
    bold_s = "\\textbf{" + f"{r['sensitivity']:.3f}" + "}" if r["tau_imp"] == 0.1 else f"{r['sensitivity']:.3f}"
    print(f"  {r['tau_imp']:.1f} & {bold_s} & {r['refer_rate']*100:.1f}\\% & "
          f"{r['savings_pct']:.1f}\\% & {r['mean_cost']:.4f} & {r['imp_treated']}/{n_pos} \\\\")

# ── save everything ───────────────────────────────────────────────────────────
result = {
    "ensemble": args.ensemble, "seeds_used": seeds_found if args.ensemble else [args.best_seed],
    "temperature": round(T_report, 4),
    "img_macro_f1":  round(mf1, 4),  "img_bal_acc":   round(bacc, 4),
    "subj_macro_f1": round(subj_mf1,4),"subj_bal_acc": round(subj_bacc,4),
    "ece": round(ece,4), "brier": round(brier,4),
    "impetig_precision": round(imp_m["precision"],4),
    "impetig_recall":    round(imp_m["recall"],4),
    "impetig_f1":        round(imp_m["f1"],4),
    "impetig_auroc":     round(imp_m["auroc"],4),
    "n_test": n_total, "n_impetig": n_pos,
    "aurc": round(aurc,4), "risk_at_80cov": round(risk_at_80,4),
    "coverage_at_10pct_risk": round(cov_at_10,4),
    "ablation_conf_only_val":   round(conf_cost,4),
    "ablation_cost_rule_val":   round(rule_cost,4),
    "ablation_tuned_val":       round(tuned_cost,4),
    "ablation_conf_only_test":  round(conf_cost_test,4),
    "ablation_cost_rule_test":  round(rule_cost_test,4),
    "best_val_thresholds": best_tau,
    "qf_sweep": qf_rows,
    "equity": equity_results,
    "clinical_utility_rows": cu_rows,
}
out_path = REPO / args.out
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(result, f, indent=2)
log(f"\nSaved {out_path}")

# ── final summary ─────────────────────────────────────────────────────────────
log("\n" + "="*70)
log("PAPER NUMBERS SUMMARY")
log(f"  Img macro-F1:         {mf1:.3f}    Subj macro-F1:   {subj_mf1:.3f}")
log(f"  Img balanced-acc:     {bacc:.3f}    Subj bal-acc:    {subj_bacc:.3f}")
log(f"  ECE:                  {ece:.3f}    Brier:           {brier:.3f}")
log(f"  Temperature T:        {T_report:.3f}")
log(f"  Impetig AUROC:        {imp_m['auroc']:.3f}    F1:    {imp_m['f1']:.3f}")
log(f"  AURC:                 {aurc:.3f}")
log(f"  Ablation conf-only:   {conf_cost:.3f}  cost-rule: {rule_cost:.3f}")
log(f"  Best tau at clinical: tau_imp=0.1 -> {cu_rows[0]['savings_pct']:.1f}% savings, sens={cu_rows[0]['sensitivity']:.3f}")
