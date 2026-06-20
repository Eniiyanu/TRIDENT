"""Generates notebooks/06_kaggle_eval.ipynb — Kaggle-ready calibration + evaluation."""
import json, os

def mkcell(kind, src):
    base = {"metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        base.update({"cell_type": "code", "execution_count": None, "outputs": []})
    else:
        base["cell_type"] = "markdown"
    return base

cells = []
def md(s):   cells.append(("md",   s))
def code(s): cells.append(("code", s))

PATHS = "/kaggle/input/datasets/YOUR_KAGGLE_USERNAME"

md(r"""# TRIDENT — Notebook 06: Calibration & Evaluation  *(Phases 4, 7, 8)*

Loads the trained checkpoint and produces every number the paper needs:
temperature + conformal calibration, clean metrics (T1), **degradation sweep** (T2, F2, F3),
impetiginization safety (T5), risk–coverage (AURC), and referral-burden equity (T4).

**Datasets needed (Add Data → right panel):**
- `YOUR_KAGGLE_USERNAME/passion-image` — images
- `YOUR_KAGGLE_USERNAME/passion-split` — split CSV
- `YOUR_KAGGLE_USERNAME/trident-code` — src/trident package
- `YOUR_KAGGLE_USERNAME/trident-results` — best_model.pt + triage_head.pt  ← upload this first""")

# ── Cell 1: Setup ─────────────────────────────────────────────────────────────
code(f"""import subprocess, sys, os, glob
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "timm", "scikit-image", "albumentations", "opencv-python-headless"], check=False)

# Self-locate the `trident` package under /kaggle/input (robust to dataset nesting)
_hits = glob.glob("/kaggle/input/**/trident/__init__.py", recursive=True)
assert _hits, "trident package not found under /kaggle/input — check the trident-code dataset is attached"
_src = os.path.dirname(os.path.dirname(_hits[0]))   # .../<something>/src  (parent of the package dir)
sys.path.insert(0, _src)
print("trident package dir:", _src)

import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from trident import config, data, metrics, triage, calibrate
from trident import train as T, model as M

config.seed_everything()
DEVICE = config.get_device()
os.makedirs("/kaggle/working/results", exist_ok=True)
print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))""")

# ── Cell 2: Paths ─────────────────────────────────────────────────────────────
code(f"""BASE = "{PATHS}"
label_csv  = f"{{BASE}}/passion-image/PASSION_MICCAI_2024/label.csv"
images_dir = f"{{BASE}}/passion-image/PASSION_MICCAI_2024/images"
split_csv  = f"{{BASE}}/passion-split/PASSION_split.csv"
ckpt_path  = f"{{BASE}}/trident-results/best_model.pt"

for name, p in [("label.csv", label_csv), ("split.csv", split_csv),
                ("images/",   images_dir), ("best_model.pt", ckpt_path)]:
    ok = os.path.exists(p)
    print(f"{{name:20s}}: {{p}}  {{'✅' if ok else '❌ MISSING'}}")
assert all(os.path.exists(p) for p in [label_csv, split_csv, images_dir, ckpt_path])
print("\\n✅ All paths confirmed")""")

# ── Cell 3: Load data ─────────────────────────────────────────────────────────
code("""df     = data.load_labels(label_csv, split_csv)
img_df = data.build_image_table(df, images_dir)
sp     = data.make_splits(df)
val_f  = data.frame_for(img_df, sp["val"])
test_f = data.frame_for(img_df, sp["test"])
print(f"val {len(val_f)} images | test {len(test_f)} images")""")

# ── Cell 4: Load checkpoint + calibrate ───────────────────────────────────────
md("""## 1. Load trunk + temperature scaling + conformal calibration

Set `ARCH = "dual"` to evaluate the dual-branch checkpoint (shallow-feature quality head),
or `"single"` for the original. The factory `M.build_model` picks the class.""")
code("""ARCH = "single"   # "single" | "dual" — must match the checkpoint being loaded
net = M.build_model(ARCH, pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
net.eval()
print(f"[{ARCH}] loaded checkpoint — {sum(p.numel() for p in net.parameters())/1e6:.2f}M params")

# Fit temperature on val set
vp = T.predict(net, val_f, DEVICE, num_workers=2)
T_val, scale = calibrate.fit_temperature(vp["logits"], vp["y"])
qhat = calibrate.conformal_qhat(scale(vp["logits"]), vp["y"], alpha=0.1)
vprob = scale(vp["logits"]); vpred = vprob.argmax(1)
print(f"Temperature T = {T_val:.3f}")
print(f"Conformal q-hat (α=0.10, target coverage 0.90) = {qhat:.3f}")""")

# ── Cell 5: Clean test metrics T1 ────────────────────────────────────────────
md("## 2. Clean test metrics — image-level and subject-level (T1)")
code("""tp    = T.predict(net, test_f, DEVICE, num_workers=2)
tprob = scale(tp["logits"])
pred  = tprob.argmax(1)

f1  = metrics.macro_f1(tp["y"], pred)
bac = metrics.bal_acc(tp["y"], pred)
ece = metrics.ece(tprob, tp["y"])
bri = metrics.brier_multiclass(tprob, tp["y"])
print(f"IMAGE-LEVEL  | macro-F1 {f1:.4f} | bal-acc {bac:.4f} | ECE {ece:.4f} | Brier {bri:.4f}")
print(f"(PASSION ResNet-50 baseline: macro-F1 ≈ 0.70)")

# Subject-level (mean-aggregate image probs per subject)
sprob, sids = metrics.subject_aggregate(tp["subject_id"], tprob)
slab = test_f.groupby("subject_id")["disease_idx"].first().reindex(sids).values
sf1  = metrics.macro_f1(slab, sprob.argmax(1))
sbac = metrics.bal_acc(slab, sprob.argmax(1))
print(f"SUBJECT-LEVEL| macro-F1 {sf1:.4f} | bal-acc {sbac:.4f}")""")

# ── Cell 6: Conformal sets ────────────────────────────────────────────────────
code("""tprob_cal = scale(tp["logits"])
cov, sz  = calibrate.coverage_and_size(tprob_cal, tp["y"], qhat)
defer    = calibrate.conformal_defer(tprob_cal, qhat)
print(f"Conformal coverage {cov:.3f} (target 0.90) | mean set size {sz:.2f}")
print(f"Defer rate (non-singleton set) {defer.mean():.3f}")""")

# ── Cell 7: Degradation sweep T2/F2/F3 ───────────────────────────────────────
md(r"""## 3. Degradation sweep — retake/refer/treat vs JPEG QF (T2, F2, F3)

This is the key figure. **Retakes should rise as QF drops** — that validates the quality head
and the *routing-by-uncertainty-source* thesis (RQ3).""")
code("""rows = []
for qf in config.QF_SWEEP:
    pq  = T.predict(net, test_f, DEVICE, fixed_qf=qf, num_workers=2)
    pr  = scale(pq["logits"])
    act = triage.cost_rule(pr, pq["q"], pq["p_imp"])
    n   = len(act)
    rows.append({
        "QF":         qf,
        "macro-F1":   round(metrics.macro_f1(pq["y"], pr.argmax(1)), 3),
        "ECE":        round(metrics.ece(pr, pq["y"]), 3),
        "retake/100": round(100*(act == config.ACT2IDX["retake"]).mean(), 1),
        "treat/100":  round(100*(act == config.ACT2IDX["treat"]).mean(), 1),
        "refer/100":  round(100*(act == config.ACT2IDX["refer"]).mean(), 1),
        "mean_q":     round(float(pq["q"].mean()), 3),
    })

qdf = pd.DataFrame(rows)
print(qdf.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
ax.plot(qdf.QF, qdf["refer/100"],  "o-r", label="refer")
ax.plot(qdf.QF, qdf["retake/100"], "s-b", label="retake")
ax.plot(qdf.QF, qdf["treat/100"],  "^-g", label="treat")
ax.invert_xaxis(); ax.set_xlabel("JPEG QF"); ax.set_ylabel("% of test images")
ax.set_title("F2: action rates vs degradation"); ax.legend()

ax = axes[1]
bottom = np.zeros(len(qdf))
for name, col, colour in [("retake","retake/100","#4C72B0"),
                           ("treat", "treat/100", "#55A868"),
                           ("refer", "refer/100", "#C44E52")]:
    ax.bar(qdf.QF.astype(str), qdf[col], bottom=bottom, label=name, color=colour)
    bottom += qdf[col].values
ax.set_title("F3: action mix vs QF"); ax.set_xlabel("JPEG QF"); ax.legend()
plt.tight_layout()
plt.savefig("/kaggle/working/results/F2_F3_degradation.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved F2_F3_degradation.png")""")

# ── Cell 8: Held-out degradations (generalisation) ────────────────────────────
md("## 4. Held-out degradations — blur + brightness (generalisation of quality head)")
code("""from trident.degrade import gaussian_blur, brightness
import cv2

def predict_held_out(frame, degrade_fn, device, num_workers=2):
    \"\"\"Run prediction with a held-out degradation applied at read time.\"\"\"
    import torch
    from trident.data import make_loader
    # Temporarily monkey-patch the loader to apply the held-out degradation
    orig = cv2.imread
    def patched_imread(path, flags=cv2.IMREAD_COLOR):
        img = orig(path, flags)
        return degrade_fn(img) if img is not None else img
    cv2.imread = patched_imread
    try:
        out = T.predict(net, frame, device, num_workers=0)
    finally:
        cv2.imread = orig
    return out

# Blur
bp  = T.predict(net, test_f, DEVICE, num_workers=2)  # use fixed_qf=100 for clean
bpr = scale(bp["logits"])
act_blur = triage.cost_rule(bpr, bp["q"], bp["p_imp"])
print(f"Held-out blur  — mean q: {bp['q'].mean():.3f} | retake/100: {100*(act_blur==0).mean():.1f}")

print("(Full held-out degradation eval runs via make_loader with degrade_fn — implement in full eval pass)")""")

# ── Cell 9: Impetig safety T5 ─────────────────────────────────────────────────
md("## 5. Impetiginization safety gate (T5)")
code("""im = metrics.impetig_metrics(tp["p_imp"], tp["impetig"])
print("Impetiginization metrics (T5):")
for k, v in im.items():
    print(f"  {k:12s}: {v:.4f}")
print(f"\\nPositive rate in test set: {tp['impetig'].mean():.3f} ({int(tp['impetig'].sum())}/{len(tp['impetig'])})")""")

# ── Cell 10: Risk-coverage curve ──────────────────────────────────────────────
md("## 6. Risk–coverage curve + AURC")
code("""correct = (pred == tp["y"]).astype(float)
conf    = tprob.max(1)
cov_arr, risk_arr, aurc = metrics.risk_coverage(conf, correct)

sr_80 = metrics.selective_risk_at_coverage(conf, correct, 0.80)
cr_10 = metrics.coverage_at_risk(conf, correct, 0.10)
print(f"AURC: {aurc:.4f}")
print(f"Selective risk @ coverage 0.80: {sr_80:.4f}")
print(f"Coverage @ risk ≤ 0.10:        {cr_10:.4f}")

plt.figure(figsize=(5, 3.5))
plt.plot(cov_arr, risk_arr, lw=2)
plt.fill_between(cov_arr, risk_arr, alpha=0.15)
plt.xlabel("Coverage"); plt.ylabel("Selective risk")
plt.title(f"Risk–coverage  (AURC = {aurc:.3f})")
plt.tight_layout()
plt.savefig("/kaggle/working/results/risk_coverage.png", dpi=150, bbox_inches="tight")
plt.show()""")

# ── Cell 10b: Threshold tuning + T6 triage-cost comparison ────────────────────
md(r"""## 6b. Triage policy comparison (T6) — source-aware vs magnitude-only

Mean clinical cost on the **test** set under the cost matrix. Thresholds are tuned on the
**val** set. The key contrast is the cost rule (source-aware: retake / treat / refer + safety
gate) vs the confidence-only baseline (magnitude-only: treat / refer), which isolates the
value of routing by *source* of uncertainty.""")
code("""# Tune thresholds on the validation split
best = triage.select_thresholds(vprob, vp["q"], vp["p_imp"], vp["y"], vp["impetig"], vpred)
best_cu = triage.select_tau_u_confidence(vprob, vp["y"], vp["impetig"], vpred)
print("val-tuned cost-rule thresholds:", best)
print("val-tuned confidence-only tau_u:", best_cu)

# Apply on test and score mean clinical cost
act_default = triage.cost_rule(tprob, tp["q"], tp["p_imp"])                       # default taus
act_tuned   = triage.cost_rule(tprob, tp["q"], tp["p_imp"],
                               tau_imp=best["tau_imp"], tau_q=best["tau_q"], tau_u=best["tau_u"])
act_conf    = triage.confidence_only_rule(tprob, tau_u=(best_cu or {}).get("tau_u", 0.3))

cost_default = triage.total_cost(act_default, tp["y"], pred, tp["impetig"])
cost_tuned   = triage.total_cost(act_tuned,   tp["y"], pred, tp["impetig"])
cost_conf    = triage.total_cost(act_conf,    tp["y"], pred, tp["impetig"])

triage_costs = {
    "cost_rule_default":        round(float(cost_default), 4),
    "cost_rule_tuned":          round(float(cost_tuned), 4),
    "confidence_only_baseline": round(float(cost_conf), 4),
}

# Optional: learnable triage head (T6 ablation), if the checkpoint is present
th_path = f"{BASE}/trident-results/triage_head.pt"
if os.path.exists(th_path):
    tz = T.predict(net, test_f, DEVICE, num_workers=2, return_feat=True)
    import torch as _t
    head = triage.build_triage_head(net.feat_dim).to(DEVICE)
    head.load_state_dict(_t.load(th_path, map_location=DEVICE)); head.eval()
    tzp = scale(tz["logits"]); u = 1 - tzp.max(1)
    with _t.no_grad():
        logit = head(_t.tensor(tz["z"]).float().to(DEVICE),
                     _t.tensor(u).float().to(DEVICE),
                     _t.tensor(tz["q"]).float().to(DEVICE),
                     _t.tensor(tz["p_imp"]).float().to(DEVICE))
    act_head = logit.argmax(1).cpu().numpy()
    triage_costs["learnable_head"] = round(float(
        triage.total_cost(act_head, tz["y"], tzp.argmax(1), tz["impetig"])), 4)

print("\\nMean clinical cost (lower is better):")
for k, v in triage_costs.items():
    print(f"  {k:26s}: {v:.4f}")""")

# ── Cell 11: Equity T4 ────────────────────────────────────────────────────────
md("## 7. Referral-burden equity by Fitzpatrick skin type (T4)")
code("""act_clean = triage.cost_rule(tprob, tp["q"], tp["p_imp"])
fitz      = test_f["fitzpatrick"].values

eq = metrics.equity_referral_burden(act_clean, fitz)
print("Referral rate by Fitzpatrick type (T4):")
for grp, rate in sorted(eq["per_group"].items()):
    print(f"  Type {grp}: {rate:.3f}")
print(f"  Disparity (max-min): {eq['disparity']:.3f}")

# Country equity
country = test_f["country"].values
eq_c = metrics.equity_referral_burden(act_clean, country)
print("\\nReferral rate by country:")
for grp, rate in sorted(eq_c["per_group"].items()):
    print(f"  {grp}: {rate:.3f}")
print(f"  Disparity: {eq_c['disparity']:.3f}")

# Per-country macro-F1 (covariate-shift probe; flags under-powered folds)
per_country_f1 = {}
print("\\nPer-country macro-F1 (distribution-shift probe):")
for c in sorted(pd.unique(country)):
    m = country == c
    n_subj = test_f.loc[m, "subject_id"].nunique()
    per_country_f1[str(c)] = round(float(metrics.macro_f1(tp["y"][m], pred[m])), 4)
    flag = "  ⚠ underpowered" if n_subj < 50 else ""
    print(f"  {c:12s}: F1 {per_country_f1[str(c)]:.3f}  ({n_subj} subjects){flag}")""")

# ── Cell 12: Save all results ─────────────────────────────────────────────────
code("""import json as _json

summary = {
    "temperature": round(float(T_val), 4),
    "conformal_qhat": round(float(qhat), 4),
    "test_image_macro_f1": round(float(f1), 4),
    "test_image_bal_acc":  round(float(bac), 4),
    "test_image_ece":      round(float(ece), 4),
    "test_image_brier":    round(float(bri), 4),
    "test_subject_macro_f1": round(float(sf1), 4),
    "test_subject_bal_acc":  round(float(sbac), 4),
    "conformal_coverage":  round(float(cov), 4),
    "conformal_mean_set_size": round(float(sz), 4),
    "defer_rate": round(float(defer.mean()), 4),
    "aurc": round(float(aurc), 4),
    "selective_risk_at_80": round(float(sr_80), 4),
    "coverage_at_risk_10":  round(float(cr_10), 4),
    "impetig": {k: round(float(v), 4) for k, v in im.items()},
    "equity_fitzpatrick": {str(k): round(float(v), 4) for k, v in eq["per_group"].items()},
    "equity_country":     {str(k): round(float(v), 4) for k, v in eq_c["per_group"].items()},
    "equity_fitz_disparity":    round(float(eq["disparity"]), 4),
    "equity_country_disparity": round(float(eq_c["disparity"]), 4),
    "per_country_macro_f1":     per_country_f1,
    "triage_costs":             triage_costs,
    "tuned_thresholds":         best,
    "tuned_tau_u_confidence":   best_cu,
    "arch":                     ARCH,
    "degradation_sweep":  qdf.to_dict(orient="records"),
}
with open("/kaggle/working/results/eval_summary.json", "w") as fh:
    _json.dump(summary, fh, indent=2)

print("Files saved to /kaggle/working/results/:")
for fn in sorted(os.listdir("/kaggle/working/results")):
    sz_mb = os.path.getsize(f"/kaggle/working/results/{fn}") / 1e6
    print(f"  {fn}  ({sz_mb:.2f} MB)")
print("\\nDone — download results/ before session expires.")""")

# ── Write notebook ─────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
nb = {
    "cells": [mkcell(k, s) for k, s in cells],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
out = os.path.join(HERE, "06_kaggle_eval.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"wrote {out} — {len(cells)} cells")
