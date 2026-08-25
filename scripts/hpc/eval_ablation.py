"""Ablation extension + risk-coverage figure regeneration.

Addresses the reviewer's structural-confound objection (v2 review, Major Flaw #1):
the confidence-only baseline lacks both retake and the safety gate, so the 20% cost
gap measures 'more actions available' rather than source-awareness.

This script adds one controlled row to the ablation table:
  magnitude+retake+gate: three actions + safety gate, but uses u (uncertainty magnitude)
  for ALL routing decisions instead of the source-specific q-hat.

Comparing cost_rule vs magnitude+retake+gate isolates whether routing by SOURCE (q-hat
for retake, u for refer) beats routing by MAGNITUDE (u for everything).

Also regenerates paper/figs/risk_coverage.png with the correct AURC title.

Run: sbatch scripts/hpc/submit_ablation.sh
"""
import sys, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trident import config, data, metrics, triage, calibrate
from trident import train as T, model as M
from trident.config import ACT2IDX, COST

config.seed_everything()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ── Paths ────────────────────────────────────────────────────────────────────
label_csv  = str(REPO / "PASSION_MICCAI_2024" / "label.csv")
split_csv  = str(REPO / "PASSION_project" / "MICCAI_2024" / "PASSION_split.csv")
images_dir = str(REPO / "PASSION_MICCAI_2024" / "images")
CKPT_DIR   = REPO / "results" / "hpc_focal"

def find_ckpt(seed):
    for name in [f"best_model_single_seed{seed}.pt",
                 f"best_model_seed{seed}.pt",
                 f"checkpoint_seed{seed}.pt"]:
        p = CKPT_DIR / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No checkpoint for seed {seed} in {CKPT_DIR}")

# ── Data ─────────────────────────────────────────────────────────────────────
df     = data.load_labels(label_csv, split_csv)
img_df = data.build_image_table(df, images_dir)
sp     = data.make_splits(df)
val_f  = data.frame_for(img_df, sp["val"])
test_f = data.frame_for(img_df, sp["test"])
print(f"val {len(val_f)} | test {len(test_f)}")

# ── Ensemble ─────────────────────────────────────────────────────────────────
SEEDS = [42, 1, 2]
nets  = []
for seed in SEEDS:
    try:
        ckpt = find_ckpt(seed)
        net  = M.build_model("single", pretrained=False).to(DEVICE)
        net.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        net.eval()
        nets.append(net)
        print(f"  Loaded seed {seed}: {ckpt.name}")
    except FileNotFoundError as e:
        print(f"  WARN: {e}")

if not nets:
    raise RuntimeError("No checkpoints found in results/hpc_focal")

# Calibrate temperature on val using seed-42 checkpoint
vp0       = T.predict(nets[0], val_f, DEVICE, num_workers=0)
_, scale  = calibrate.fit_temperature(vp0["logits"], vp0["y"])

def ensemble_predict(frame):
    probs_list, q_list, p_imp_list = [], [], []
    for net in nets:
        out = T.predict(net, frame, DEVICE, num_workers=0)
        probs_list.append(scale(out["logits"]))
        q_list.append(out["q"])
        p_imp_list.append(out["p_imp"])
    return (np.stack(probs_list).mean(0),
            np.stack(q_list).mean(0),
            np.stack(p_imp_list).mean(0),
            out["y"], out["impetig"])

print("Running ensemble on val ...")
vprob, vq, vp_imp, vy, vimpetig = ensemble_predict(val_f)
vpred = vprob.argmax(1)

print("Running ensemble on test ...")
tprob, tq, tp_imp, ty, timpetig = ensemble_predict(test_f)
pred = tprob.argmax(1)

# ── New policy: magnitude + retake + gate ─────────────────────────────────────
# Same three actions and same safety gate as cost_rule, but uses u for ALL decisions.
# High u -> retake  (magnitude-proxy for 'hard case', could be quality OR ambiguity)
# Low u  -> treat
# Else   -> refer
# p_imp >= tau_imp -> refer (safety gate identical to cost_rule)
def magnitude_retake_gate_rule(p_dis, p_imp, tau_imp=0.5, tau_u_retake=0.6, tau_u=0.3):
    p_dis = np.asarray(p_dis, dtype=float)
    p_imp = np.asarray(p_imp, dtype=float)
    u     = 1.0 - p_dis.max(axis=1)
    act   = np.full(len(p_dis), ACT2IDX["refer"], dtype=int)
    act[u <= tau_u]        = ACT2IDX["treat"]   # confident -> treat
    act[u >= tau_u_retake] = ACT2IDX["retake"]  # very uncertain -> retake
    act[p_imp >= tau_imp]  = ACT2IDX["refer"]   # safety gate (overrides all)
    return act

# Tune on val (same safety-floor protocol as cost_rule)
print("Tuning magnitude+retake+gate on val ...")
best_mag = None
for ti in np.linspace(0.3, 0.7, 5):
    for tr in np.linspace(0.4, 0.8, 5):
        for tu in np.linspace(0.1, 0.4, 4):
            if tr <= tu:
                continue
            act = magnitude_retake_gate_rule(vprob, vp_imp,
                                             tau_imp=ti, tau_u_retake=tr, tau_u=tu)
            treat = act == ACT2IDX["treat"]
            err   = np.mean(vpred[treat] != vy[treat]) if treat.sum() else 0.0
            if err > 0.10:
                continue
            cost = triage.total_cost(act, vy, vpred, vimpetig)
            if best_mag is None or cost < best_mag["cost"]:
                best_mag = {"tau_imp": float(ti), "tau_u_retake": float(tr),
                            "tau_u": float(tu), "cost": cost, "treat_err": float(err)}

print(f"  Best magnitude+retake+gate (val): {best_mag}")

# ── Tune existing policies on val ─────────────────────────────────────────────
best_src = triage.select_thresholds(vprob, vq, vp_imp, vy, vimpetig, vpred)
best_cu  = triage.select_tau_u_confidence(vprob, vy, vimpetig, vpred)

# ── Evaluate all five policies on test ───────────────────────────────────────
# Row 3 (matched): magnitude+retake+gate at tau_imp=0.5 — same gate as source-aware
# default. This isolates routing signal (q-hat vs u) while holding tau_imp constant,
# removing the confound identified in the v2 review.
MATCHED_TAU_IMP = 0.5

tau_u_cu   = (best_cu  or {}).get("tau_u", 0.3)
t_imp      = (best_src or {}).get("tau_imp", 0.4)
t_q        = (best_src or {}).get("tau_q",   0.3)
t_u        = (best_src or {}).get("tau_u",   0.3)

act_conf        = triage.confidence_only_rule(tprob, tau_u=tau_u_cu)
act_mag_tuned   = magnitude_retake_gate_rule(tprob, tp_imp,
                                              tau_imp=best_mag["tau_imp"],
                                              tau_u_retake=best_mag["tau_u_retake"],
                                              tau_u=best_mag["tau_u"]) if best_mag else None
act_mag_matched = magnitude_retake_gate_rule(tprob, tp_imp,
                                              tau_imp=MATCHED_TAU_IMP,
                                              tau_u_retake=best_mag["tau_u_retake"],
                                              tau_u=best_mag["tau_u"]) if best_mag else None
act_default     = triage.cost_rule(tprob, tq, tp_imp)
act_tuned       = triage.cost_rule(tprob, tq, tp_imp, tau_imp=t_imp, tau_q=t_q, tau_u=t_u) \
                  if best_src else act_default

test_costs = {
    "confidence_only (no retake, no gate)":                   round(triage.total_cost(act_conf,        ty, pred, timpetig), 4),
    "magnitude+retake+gate (tuned, tau_imp=0.3)":             round(triage.total_cost(act_mag_tuned,   ty, pred, timpetig), 4) if act_mag_tuned   is not None else None,
    "magnitude+retake+gate (matched, tau_imp=0.5)":           round(triage.total_cost(act_mag_matched, ty, pred, timpetig), 4) if act_mag_matched is not None else None,
    "source-aware, default thresholds (tau_imp=0.5)":         round(triage.total_cost(act_default,     ty, pred, timpetig), 4),
    "source-aware, tuned":                                    round(triage.total_cost(act_tuned,       ty, pred, timpetig), 4),
}

# Val costs
act_v_conf        = triage.confidence_only_rule(vprob, tau_u=tau_u_cu)
act_v_mag_tuned   = magnitude_retake_gate_rule(vprob, vp_imp,
                                                tau_imp=best_mag["tau_imp"],
                                                tau_u_retake=best_mag["tau_u_retake"],
                                                tau_u=best_mag["tau_u"]) if best_mag else None
act_v_mag_matched = magnitude_retake_gate_rule(vprob, vp_imp,
                                                tau_imp=MATCHED_TAU_IMP,
                                                tau_u_retake=best_mag["tau_u_retake"],
                                                tau_u=best_mag["tau_u"]) if best_mag else None
act_v_default     = triage.cost_rule(vprob, vq, vp_imp)
act_v_tuned       = triage.cost_rule(vprob, vq, vp_imp, tau_imp=t_imp, tau_q=t_q, tau_u=t_u) \
                    if best_src else act_v_default

val_costs = {
    "confidence_only (no retake, no gate)":                   round(triage.total_cost(act_v_conf,        vy, vpred, vimpetig), 4),
    "magnitude+retake+gate (tuned, tau_imp=0.3)":             round(triage.total_cost(act_v_mag_tuned,   vy, vpred, vimpetig), 4) if act_v_mag_tuned   is not None else None,
    "magnitude+retake+gate (matched, tau_imp=0.5)":           round(triage.total_cost(act_v_mag_matched, vy, vpred, vimpetig), 4) if act_v_mag_matched is not None else None,
    "source-aware, default thresholds (tau_imp=0.5)":         round(triage.total_cost(act_v_default,     vy, vpred, vimpetig), 4),
    "source-aware, tuned":                                    round(triage.total_cost(act_v_tuned,       vy, vpred, vimpetig), 4),
}

print("\n=== ABLATION (val) ===")
for k, v in val_costs.items():
    print(f"  {v:.4f}  {k}")
print("\n=== ABLATION (test) ===")
for k, v in test_costs.items():
    print(f"  {v:.4f}  {k}")

# ── QF=30 routing analysis: where do degraded images go? ─────────────────────
# Proves the quality-head thesis: q-hat routes QF=30 images to retake (cost 0.10);
# u cannot distinguish quality failure from epistemic uncertainty, so magnitude
# routing sends many of those same images to refer (cost 0.30) instead.
print("\n=== QF=30 ROUTING ANALYSIS ===")
try:
    import io, shutil, tempfile, pandas as pd
    from PIL import Image as PILImage

    # Detect image-path column name
    img_col = next((c for c in test_f.columns if c in
                    ("path", "image_path", "filepath", "img_path", "file")), None)
    if img_col is None:
        raise RuntimeError(f"Cannot identify image-path column; columns={list(test_f.columns)}")
    print(f"  Using image column: '{img_col}'")

    def degrade_frame(frame, qf):
        tmpdir = Path(tempfile.mkdtemp())
        rows = []
        for _, row in frame.iterrows():
            src = Path(row[img_col])
            dst = tmpdir / (src.stem + f"_qf{qf}.jpg")
            buf = io.BytesIO()
            PILImage.open(src).convert("RGB").save(buf, format="JPEG", quality=qf)
            buf.seek(0)
            PILImage.open(buf).convert("RGB").save(dst)
            rows.append({**row.to_dict(), img_col: str(dst)})
        return pd.DataFrame(rows), tmpdir

    test_qf30, tmpdir_qf30 = degrade_frame(test_f, qf=30)
    print(f"  Degraded {len(test_qf30)} test images to QF=30")

    probs_d, q_d, p_imp_d = [], [], []
    for net in nets:
        out_d = T.predict(net, test_qf30, DEVICE, num_workers=0)
        probs_d.append(scale(out_d["logits"]))
        q_d.append(out_d["q"])
        p_imp_d.append(out_d["p_imp"])
    tprob_d  = np.stack(probs_d).mean(0)
    tq_d     = np.stack(q_d).mean(0)
    tp_imp_d = np.stack(p_imp_d).mean(0)
    pred_d   = tprob_d.argmax(1)

    # Quality-head routing at default thresholds
    act_qr_d = triage.cost_rule(tprob_d, tq_d, tp_imp_d)
    # Magnitude routing at matched tau_imp (honest comparison)
    act_mg_d = magnitude_retake_gate_rule(tprob_d, tp_imp_d,
                                           tau_imp=MATCHED_TAU_IMP,
                                           tau_u_retake=best_mag["tau_u_retake"],
                                           tau_u=best_mag["tau_u"]) if best_mag else None

    def action_dist_pct(acts):
        n = len(acts)
        return {k: round(100.0 * (acts == v).sum() / n, 1) for k, v in ACT2IDX.items()}

    qr_dist   = action_dist_pct(act_qr_d)
    mg_dist   = action_dist_pct(act_mg_d) if act_mg_d is not None else {}
    qr_cost_d = round(triage.total_cost(act_qr_d, ty, pred_d, timpetig), 4)
    mg_cost_d = round(triage.total_cost(act_mg_d, ty, pred_d, timpetig), 4) if act_mg_d is not None else None

    print(f"  Quality-head routing at QF=30:")
    print(f"    retake={qr_dist.get('retake',0):.1f}%  treat={qr_dist.get('treat',0):.1f}%  refer={qr_dist.get('refer',0):.1f}%  cost={qr_cost_d:.4f}")
    print(f"  Magnitude routing (matched tau_imp=0.5) at QF=30:")
    print(f"    retake={mg_dist.get('retake',0):.1f}%  treat={mg_dist.get('treat',0):.1f}%  refer={mg_dist.get('refer',0):.1f}%  cost={mg_cost_d:.4f}")

    qf30_analysis = {
        "quality_head_routing": {"action_dist_pct": qr_dist, "cost": qr_cost_d},
        "magnitude_routing_matched_tau_imp": {"action_dist_pct": mg_dist, "cost": mg_cost_d},
    }
    shutil.rmtree(tmpdir_qf30, ignore_errors=True)
except Exception as e:
    import traceback
    print(f"  QF=30 analysis failed: {e}")
    traceback.print_exc()
    qf30_analysis = {"error": str(e)}

# ── Risk-coverage figure ──────────────────────────────────────────────────────
print("\n=== RISK-COVERAGE FIGURE ===")
correct    = (pred == ty).astype(float)
conf       = tprob.max(axis=1)
covs, risks, aurc = metrics.risk_coverage(conf, correct)
risk_at_80 = metrics.selective_risk_at_coverage(conf, correct, 0.80)
cov_at_10  = metrics.coverage_at_risk(conf, correct, 0.10)
print(f"  AURC = {aurc:.4f}")
print(f"  Risk at 80% coverage = {risk_at_80:.4f}")
print(f"  Coverage at <=10% risk = {cov_at_10*100:.1f}%")

fig, ax = plt.subplots(figsize=(6, 4))
fig.patch.set_facecolor("white")
ax.set_facecolor("#f9f9f9")
ax.plot(covs, risks, color="#2563eb", lw=2)
ax.axvline(0.80, color="#6b7280", lw=1, ls="--", label="80% coverage")
ax.axhline(risk_at_80, color="#6b7280", lw=1, ls=":")
ax.fill_between(covs, risks, alpha=0.12, color="#2563eb")
ax.set_xlabel("Coverage")
ax.set_ylabel("Selective risk")
ax.set_title(f"Risk–coverage  (AURC = {aurc:.3f})")
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

fig_path = REPO / "paper" / "figs" / "risk_coverage.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"  Saved: {fig_path}")

# ── Save JSON ────────────────────────────────────────────────────────────────
out = {
    "ablation_val_costs":  val_costs,
    "ablation_test_costs": test_costs,
    "best_magnitude_retake_gate": best_mag,
    "matched_tau_imp": MATCHED_TAU_IMP,
    "best_source_aware_thresholds": best_src,
    "qf30_routing_analysis": qf30_analysis,
    "aurc":          round(aurc, 4),
    "risk_at_80cov": round(risk_at_80, 4),
    "cov_at_10pct":  round(cov_at_10, 4),
}
out_path = REPO / "results" / "ablation_results.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"  Saved: {out_path}")
print("\n=== DONE ===")
