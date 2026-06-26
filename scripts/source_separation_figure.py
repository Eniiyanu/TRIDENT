"""Source-separation figure for TRIDENT paper (Figure 4).

Two-panel figure proving the 'source-aware' claim empirically:
  Left  (A): q-hat vs applied QF — quality head tracks degradation
  Right (B): u vs prediction correctness — epistemic signal tracks hard cases

Run:
    python scripts/source_separation_figure.py

Outputs:
    paper/figs/source_separation.png   (300 dpi, ready for paper)
    results/source_separation_data.json
"""
import sys, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

from trident import config, data, calibrate
from trident import train as T, model as M

config.seed_everything()
DEVICE = "cpu"

# ── paths ────────────────────────────────────────────────────────────────────
label_csv  = str(REPO / "PASSION_MICCAI_2024" / "label.csv")
split_csv  = str(REPO / "PASSION_project"     / "MICCAI_2024" / "PASSION_split.csv")
images_dir = str(REPO / "PASSION_MICCAI_2024" / "images")
ckpt       = str(REPO / "results"             / "best_model.pt")

# ── load data ─────────────────────────────────────────────────────────────────
df     = data.load_labels(label_csv, split_csv)
img_df = data.build_image_table(df, images_dir)
sp     = data.make_splits(df)
val_f  = data.frame_for(img_df, sp["val"])
test_f = data.frame_for(img_df, sp["test"])
print(f"val {len(val_f)} | test {len(test_f)} images")

# ── load & calibrate model ────────────────────────────────────────────────────
net = M.build_model("single", pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(ckpt, map_location=DEVICE))
net.eval()

vp = T.predict(net, val_f, DEVICE, num_workers=0)
_, scale = calibrate.fit_temperature(vp["logits"], vp["y"])
print("Model loaded and calibrated.")

# ── Panel A: q-hat vs applied QF ─────────────────────────────────────────────
QF_LEVELS = [30, 40, 50, 60, 70, 80, 90, 100]
qhat_per_qf = {}

for qf in QF_LEVELS:
    print(f"  inference at QF={qf} ...", end="", flush=True)
    preds = T.predict(net, test_f, DEVICE, num_workers=0, fixed_qf=qf)
    qhat_per_qf[qf] = preds["q"].copy()
    print(f" mean q-hat={preds['q'].mean():.4f}")

# ── Panel B: u vs correctness (clean images) ──────────────────────────────────
print("  clean inference for epistemic panel ...")
tp    = T.predict(net, test_f, DEVICE, num_workers=0, fixed_qf=100)
tprob = scale(tp["logits"])
pred  = tprob.argmax(1)
u     = 1.0 - tprob.max(1)
correct_mask = (pred == tp["y"])
u_correct = u[correct_mask]
u_wrong   = u[~correct_mask]
print(f"  correct n={correct_mask.sum()}  wrong n={(~correct_mask).sum()}")
print(f"  u median correct={np.median(u_correct):.3f}  wrong={np.median(u_wrong):.3f}")

mw = stats.mannwhitneyu(u_correct, u_wrong, alternative="less")
print(f"  Mann-Whitney p={mw.pvalue:.4e} (correct < wrong)")

# ── save data ─────────────────────────────────────────────────────────────────
summary = {
    "qf_levels": QF_LEVELS,
    "qhat_mean_per_qf": {str(qf): float(np.mean(v)) for qf, v in qhat_per_qf.items()},
    "qhat_std_per_qf":  {str(qf): float(np.std(v))  for qf, v in qhat_per_qf.items()},
    "u_median_correct": float(np.median(u_correct)),
    "u_median_wrong":   float(np.median(u_wrong)),
    "mannwhitney_p":    float(mw.pvalue),
    "n_correct": int(correct_mask.sum()),
    "n_wrong":   int((~correct_mask).sum()),
}
out_path = REPO / "results" / "source_separation_data.json"
with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"Saved {out_path}")

# ── plot ──────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
fig.patch.set_facecolor("white")

# colour ramp: dark (high degradation) to light (low degradation)
cmap = plt.cm.Blues
colours = [cmap(0.35 + 0.55 * i / (len(QF_LEVELS) - 1)) for i in range(len(QF_LEVELS))]
colours_rev = list(reversed(colours))   # QF 30 (most degraded) gets darkest blue

# -- Panel A --
positions = list(range(len(QF_LEVELS)))
vp_data   = [qhat_per_qf[qf] for qf in QF_LEVELS]

vp_plot = ax1.violinplot(vp_data, positions=positions, widths=0.7,
                          showmedians=True, showextrema=False)
for body, col in zip(vp_plot["bodies"], colours_rev):
    body.set_facecolor(col)
    body.set_alpha(0.75)
vp_plot["cmedians"].set_color("#333333")
vp_plot["cmedians"].set_linewidth(2)

# overlay means
means = [np.mean(qhat_per_qf[qf]) for qf in QF_LEVELS]
ax1.plot(positions, means, "o-", color="#1f4e79", ms=6, lw=2, label="mean $\\hat{q}$", zorder=5)

ax1.set_xticks(positions)
ax1.set_xticklabels([str(qf) for qf in QF_LEVELS], fontsize=9)
ax1.set_xlabel("Applied JPEG quality factor (QF)", fontsize=11)
ax1.set_ylabel("Predicted image quality $\\hat{q}$\n(higher = more degraded)", fontsize=11)
ax1.set_title("(A)  Quality head tracks degradation", fontsize=12, fontweight="bold")
ax1.legend(fontsize=9)
ax1.set_facecolor("#f9f9f9")
ax1.spines[["top", "right"]].set_visible(False)

# annotate Pearson r
r, p = stats.pearsonr(QF_LEVELS, means)
ax1.annotate(f"Pearson $r$ = {r:.3f}", xy=(0.97, 0.06), xycoords="axes fraction",
             ha="right", fontsize=9, color="#1f4e79")

# -- Panel B --
parts = ax2.violinplot([u_correct, u_wrong], positions=[0, 1], widths=0.6,
                        showmedians=True, showextrema=False)
colours_b = ["#2196F3", "#F44336"]
for body, col in zip(parts["bodies"], colours_b):
    body.set_facecolor(col)
    body.set_alpha(0.65)
parts["cmedians"].set_color("#333333")
parts["cmedians"].set_linewidth(2)

# overlay individual points (jittered)
rng = np.random.default_rng(0)
for i, (arr, col) in enumerate(zip([u_correct, u_wrong], colours_b)):
    jitter = rng.uniform(-0.12, 0.12, size=len(arr))
    ax2.scatter(i + jitter, arr, s=4, alpha=0.25, color=col, zorder=3)

ax2.set_xticks([0, 1])
ax2.set_xticklabels(["Correct\nprediction", "Wrong\nprediction"], fontsize=10)
ax2.set_ylabel("Diagnostic uncertainty $u = 1 - \\max_c \\tilde{p}(c|x)$", fontsize=11)
ax2.set_title("(B)  Epistemic signal tracks hard cases", fontsize=12, fontweight="bold")
ax2.set_facecolor("#f9f9f9")
ax2.spines[["top", "right"]].set_visible(False)

star = "***" if mw.pvalue < 0.001 else "**" if mw.pvalue < 0.01 else "*" if mw.pvalue < 0.05 else "ns"
y_max = max(u_correct.max(), u_wrong.max())
ax2.annotate("", xy=(1, y_max * 0.98), xytext=(0, y_max * 0.98),
             arrowprops=dict(arrowstyle="-", color="black", lw=1.2))
ax2.text(0.5, y_max * 1.01, star, ha="center", va="bottom", fontsize=13)
ax2.annotate(f"MW p={mw.pvalue:.1e}", xy=(0.97, 0.04), xycoords="axes fraction",
             ha="right", fontsize=9, color="#333333")

fig.tight_layout(pad=1.5)

out_fig = REPO / "paper" / "figs" / "source_separation.png"
out_fig.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_fig, dpi=300, bbox_inches="tight")
print(f"\nFigure saved: {out_fig}")
print(json.dumps(summary, indent=2))
