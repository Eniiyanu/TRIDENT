"""Does q-hat generalize to a corruption type it was never trained on?

Reviewer Qcyi's central critique: the quality head is trained and evaluated
exclusively on synthetic JPEG recompression, so its "monotone q-hat" result
(Table 2) is close to tautological -- it recovers the exact parameter it was
supervised on. A CHW cannot fix compression by retaking a photo (WhatsApp
recompresses the retake identically); the failures a retake DOES fix -- motion
blur, poor focus, bad lighting -- are never modelled or evaluated.

This script substitutes Gaussian blur for JPEG compression as an unseen,
out-of-training-distribution corruption, and re-runs the same two diagnostics
used for the JPEG sweep (eval_disentangle.py, eval_qf_accuracy.py):
  1. Does mean q-hat rise monotonically with blur severity, despite never
     having seen blur during training?
  2. Does classification accuracy actually degrade under blur, and does u
     still spike specifically on the images blur pushes from correct to
     incorrect (as it did for JPEG), or does this pattern fail to transfer?

Uses the SAME 300-image test subset (RandomState seed=42) as the JPEG-based
diagnostics, so all three corruption analyses are directly comparable
per-image.

Run: sbatch scripts/hpc/submit_blur_diagnostic.sh
"""
import sys, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trident import config, data, calibrate
from trident import train as T, model as M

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
    ckpt = find_ckpt(seed)
    net  = M.build_model("single", pretrained=False).to(DEVICE)
    net.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    net.eval()
    nets.append(net)
    print(f"  Loaded seed {seed}: {ckpt.name}")

vp0      = T.predict(nets[0], val_f, DEVICE, num_workers=0)
_, scale = calibrate.fit_temperature(vp0["logits"], vp0["y"])

def ensemble_predict(frame):
    probs_list, q_list, p_imp_list = [], [], []
    y = None
    for net in nets:
        out = T.predict(net, frame, DEVICE, num_workers=0)
        probs_list.append(scale(out["logits"]))
        q_list.append(out["q"])
        p_imp_list.append(out["p_imp"])
        y = out["y"]
    return (np.stack(probs_list).mean(0),
            np.stack(q_list).mean(0),
            np.stack(p_imp_list).mean(0),
            y)

def corr(a, b):
    pear  = stats.pearsonr(a, b)
    spear = stats.spearmanr(a, b)
    return {"pearson_r": float(pear[0]), "pearson_p": float(pear[1]),
            "spearman_r": float(spear[0]), "spearman_p": float(spear[1])}

# ── Same 300-image subset as the JPEG diagnostics ──────────────────────────────
import shutil, tempfile
import pandas as pd
from PIL import Image as PILImage, ImageFilter

img_col = next((c for c in test_f.columns if c in
                ("path", "image_path", "filepath", "img_path", "file")), None)
if img_col is None:
    raise RuntimeError(f"Cannot identify image-path column; columns={list(test_f.columns)}")

def blur_frame(frame, radius):
    tmpdir = Path(tempfile.mkdtemp())
    rows = []
    for _, row in frame.iterrows():
        src = Path(row[img_col])
        dst = tmpdir / (src.stem + f"_blur{radius}.jpg")
        img = PILImage.open(src).convert("RGB")
        if radius > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        img.save(dst, format="JPEG", quality=95)  # near-lossless re-save, isolates blur from compression
        rows.append({**row.to_dict(), img_col: str(dst)})
    return pd.DataFrame(rows), tmpdir

BLUR_LEVELS = [1, 2, 4, 6, 8, 12]
N_SUBSET    = min(300, len(test_f))
rng         = np.random.RandomState(42)
subset_idx  = rng.choice(len(test_f), size=N_SUBSET, replace=False)
subset_f    = test_f.iloc[subset_idx].reset_index(drop=True)

print("\n=== Baseline (radius=0, near-lossless re-save) ===")
prob0, q0, p_imp0, y_true = ensemble_predict(subset_f)
u0       = 1.0 - prob0.max(axis=1)
pred0    = prob0.argmax(axis=1)
correct0 = (pred0 == y_true)
acc0     = float(correct0.mean())
print(f"  accuracy = {acc0:.4f}  mean q = {q0.mean():.3f}  mean u = {u0.mean():.3f}")

all_q, all_u, all_radius = [q0], [u0], [np.zeros(N_SUBSET)]
results_by_radius = {
    "radius0": {"accuracy": acc0, "mean_q": float(q0.mean()), "mean_u": float(u0.mean()),
                "n_flipped_to_wrong": 0, "n_flipped_to_right": 0},
}

for radius in BLUR_LEVELS:
    print(f"\n=== Gaussian blur radius={radius} ===")
    blur_f, tmpdir = blur_frame(subset_f, radius)
    prob_d, q_d, p_imp_d, y_d = ensemble_predict(blur_f)
    u_d       = 1.0 - prob_d.max(axis=1)
    pred_d    = prob_d.argmax(axis=1)
    correct_d = (pred_d == y_d)
    acc_d     = float(correct_d.mean())

    all_q.append(q_d); all_u.append(u_d); all_radius.append(np.full(N_SUBSET, radius))

    flipped_to_wrong = correct0 & (~correct_d)
    flipped_to_right = (~correct0) & correct_d
    n_fw, n_fr = int(flipped_to_wrong.sum()), int(flipped_to_right.sum())

    entry = {
        "accuracy": acc_d, "mean_q": float(q_d.mean()), "mean_u": float(u_d.mean()),
        "n_flipped_to_wrong": n_fw, "n_flipped_to_right": n_fr,
    }
    print(f"  accuracy = {acc_d:.4f}  (delta = {acc_d-acc0:+.4f})   mean q = {q_d.mean():.3f}  mean u = {u_d.mean():.3f}")
    print(f"  flipped correct->wrong: {n_fw}/{N_SUBSET} ({100*n_fw/N_SUBSET:.1f}%)   flipped wrong->correct: {n_fr}")

    if n_fw >= 2 and (N_SUBSET - n_fw) >= 2:
        q_flipped, q_not = q_d[flipped_to_wrong], q_d[~flipped_to_wrong]
        u_flipped, u_not = u_d[flipped_to_wrong], u_d[~flipped_to_wrong]
        mw_q = stats.mannwhitneyu(q_flipped, q_not, alternative="greater")
        mw_u = stats.mannwhitneyu(u_flipped, u_not, alternative="greater")
        entry.update({
            "mean_q_flipped": float(q_flipped.mean()), "mean_q_not_flipped": float(q_not.mean()),
            "mean_u_flipped": float(u_flipped.mean()), "mean_u_not_flipped": float(u_not.mean()),
            "mannwhitney_q_p": float(mw_q.pvalue), "mannwhitney_u_p": float(mw_u.pvalue),
        })
        print(f"  mean q  | flipped={q_flipped.mean():.3f}  not-flipped={q_not.mean():.3f}  (Mann-Whitney p={mw_q.pvalue:.4f})")
        print(f"  mean u  | flipped={u_flipped.mean():.3f}  not-flipped={u_not.mean():.3f}  (Mann-Whitney p={mw_u.pvalue:.4f})")
    else:
        print(f"  too few flipped images for group comparison")

    results_by_radius[f"radius{radius}"] = entry
    shutil.rmtree(tmpdir, ignore_errors=True)

# ── Pooled correlations: does q or u track blur severity at all? ──────────────
pooled_q      = np.concatenate(all_q)
pooled_u      = np.concatenate(all_u)
pooled_radius = np.concatenate(all_radius)

sweep_corr = {
    "q_vs_blur_radius": corr(pooled_q, pooled_radius),
    "u_vs_blur_radius": corr(pooled_u, pooled_radius),
    "q_vs_u_pooled":    corr(pooled_q, pooled_u),
}
print(f"\n=== Pooled across blur sweep (n={len(pooled_radius)}) ===")
print(f"  q vs blur radius:  pearson r={sweep_corr['q_vs_blur_radius']['pearson_r']:.3f}  spearman r={sweep_corr['q_vs_blur_radius']['spearman_r']:.3f}")
print(f"  u vs blur radius:  pearson r={sweep_corr['u_vs_blur_radius']['pearson_r']:.3f}  spearman r={sweep_corr['u_vs_blur_radius']['spearman_r']:.3f}")
print(f"  q vs u:            pearson r={sweep_corr['q_vs_u_pooled']['pearson_r']:.3f}  spearman r={sweep_corr['q_vs_u_pooled']['spearman_r']:.3f}")

# ── Figures ──────────────────────────────────────────────────────────────────
xs      = [0] + BLUR_LEVELS
q_means = [results_by_radius["radius0"]["mean_q"]] + [results_by_radius[f"radius{r}"]["mean_q"] for r in BLUR_LEVELS]
u_means = [results_by_radius["radius0"]["mean_u"]] + [results_by_radius[f"radius{r}"]["mean_u"] for r in BLUR_LEVELS]
accs    = [results_by_radius["radius0"]["accuracy"]] + [results_by_radius[f"radius{r}"]["accuracy"] for r in BLUR_LEVELS]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(xs, q_means, marker="o", label=r"mean $\hat{q}$ (quality head)", color="#2563eb")
axes[0].plot(xs, u_means, marker="s", label=r"mean $u$ (1 - max softmax)", color="#dc2626")
axes[0].set_xlabel("Gaussian blur radius (px)")
axes[0].set_ylabel("Mean signal value")
axes[0].legend(fontsize=9)
axes[0].spines[["top", "right"]].set_visible(False)

axes[1].plot(xs, accs, marker="o", color="#16a34a")
axes[1].axhline(acc0, color="#6b7280", lw=1, ls="--", label="radius=0 baseline")
axes[1].set_xlabel("Gaussian blur radius (px)")
axes[1].set_ylabel("Disease-classification accuracy")
axes[1].legend(fontsize=9)
axes[1].spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig_path = REPO / "paper" / "figs" / "blur_diagnostic.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"\n  Saved: {fig_path}")

# ── Save JSON ──────────────────────────────────────────────────────────────────
out = {
    "n_subset": N_SUBSET,
    "sweep_correlations": sweep_corr,
    "results_by_radius": results_by_radius,
}
out_path = REPO / "results" / "blur_diagnostic_results.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"  Saved: {out_path}")
print("\n=== DONE ===")
