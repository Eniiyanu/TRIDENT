"""Does the degradation q-hat detects actually cost classification accuracy?

Follow-up to eval_disentangle.py: q-hat tracks QF near-perfectly (pearson r=-0.74)
while u is blind to it (r=-0.04), yet magnitude-only routing (blind to quality)
still matched or beat source-aware routing's aggregate cost in eval_ablation.py,
even at QF=30. This script checks whether disease-classification accuracy
actually degrades at each QF level. If accuracy holds up despite compression,
there's little for the retake action to rescue at that severity, regardless of
whether q-hat correctly flags it -- which would explain the cost tie independent
of signal quality.

Uses the SAME 300-image test subset (RandomState seed=42) as eval_disentangle.py
so results are directly comparable per-image.

For each QF level, reports:
  - accuracy relative to the QF=100 (undegraded) baseline
  - how many predictions FLIP from correct to incorrect due to degradation
    (the actual quantity retake would need to rescue)
  - mean q-hat and mean u for flipped vs. non-flipped images at that level,
    to check whether q-hat is specifically elevated on the images degradation
    actually damages, not just correlated with QF in aggregate

Run: sbatch scripts/hpc/submit_qf_accuracy.sh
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

# ── Same 300-image subset as eval_disentangle.py ──────────────────────────────
import io, shutil, tempfile
import pandas as pd
from PIL import Image as PILImage

img_col = next((c for c in test_f.columns if c in
                ("path", "image_path", "filepath", "img_path", "file")), None)
if img_col is None:
    raise RuntimeError(f"Cannot identify image-path column; columns={list(test_f.columns)}")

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

QF_LEVELS  = [10, 20, 30, 50, 70, 90]
N_SUBSET   = min(300, len(test_f))
rng        = np.random.RandomState(42)
subset_idx = rng.choice(len(test_f), size=N_SUBSET, replace=False)
subset_f   = test_f.iloc[subset_idx].reset_index(drop=True)

print(f"\n=== Baseline (QF=100, original) accuracy ===")
prob0, q0, p_imp0, y_true = ensemble_predict(subset_f)
u0    = 1.0 - prob0.max(axis=1)
pred0 = prob0.argmax(axis=1)
acc0  = float((pred0 == y_true).mean())
correct0 = (pred0 == y_true)
print(f"  accuracy = {acc0:.4f}  (n={N_SUBSET})")

results_by_qf = {
    "qf100_original": {
        "accuracy": acc0, "mean_q": float(q0.mean()), "mean_u": float(u0.mean()),
        "n_flipped_to_wrong": 0, "n_flipped_to_right": 0,
    }
}

for qf in QF_LEVELS:
    print(f"\n=== QF={qf} ===")
    deg_f, tmpdir = degrade_frame(subset_f, qf)
    prob_d, q_d, p_imp_d, y_d = ensemble_predict(deg_f)
    u_d    = 1.0 - prob_d.max(axis=1)
    pred_d = prob_d.argmax(axis=1)
    correct_d = (pred_d == y_d)
    acc_d  = float(correct_d.mean())

    flipped_to_wrong = correct0 & (~correct_d)   # was right, now wrong
    flipped_to_right = (~correct0) & correct_d   # was wrong, now right (rare)
    n_fw = int(flipped_to_wrong.sum())
    n_fr = int(flipped_to_right.sum())

    entry = {
        "accuracy": acc_d, "mean_q": float(q_d.mean()), "mean_u": float(u_d.mean()),
        "n_flipped_to_wrong": n_fw, "n_flipped_to_right": n_fr,
    }

    if n_fw >= 2 and (N_SUBSET - n_fw) >= 2:
        q_flipped     = q_d[flipped_to_wrong]
        q_not_flipped = q_d[~flipped_to_wrong]
        u_flipped     = u_d[flipped_to_wrong]
        u_not_flipped = u_d[~flipped_to_wrong]
        mw_q = stats.mannwhitneyu(q_flipped, q_not_flipped, alternative="greater")
        mw_u = stats.mannwhitneyu(u_flipped, u_not_flipped, alternative="greater")
        entry.update({
            "mean_q_flipped": float(q_flipped.mean()), "mean_q_not_flipped": float(q_not_flipped.mean()),
            "mean_u_flipped": float(u_flipped.mean()), "mean_u_not_flipped": float(u_not_flipped.mean()),
            "mannwhitney_q_p": float(mw_q.pvalue), "mannwhitney_u_p": float(mw_u.pvalue),
        })
        print(f"  accuracy = {acc_d:.4f}  (delta = {acc_d-acc0:+.4f})")
        print(f"  flipped correct->wrong: {n_fw}/{N_SUBSET} ({100*n_fw/N_SUBSET:.1f}%)   flipped wrong->correct: {n_fr}")
        print(f"  mean q  | flipped={q_flipped.mean():.3f}  not-flipped={q_not_flipped.mean():.3f}  (Mann-Whitney p={mw_q.pvalue:.4f})")
        print(f"  mean u  | flipped={u_flipped.mean():.3f}  not-flipped={u_not_flipped.mean():.3f}  (Mann-Whitney p={mw_u.pvalue:.4f})")
    else:
        print(f"  accuracy = {acc_d:.4f}  (delta = {acc_d-acc0:+.4f})")
        print(f"  flipped correct->wrong: {n_fw}/{N_SUBSET}  (too few for group comparison)")

    results_by_qf[f"qf{qf}"] = entry
    shutil.rmtree(tmpdir, ignore_errors=True)

# ── Figure: accuracy vs QF ─────────────────────────────────────────────────────
xs  = [100] + QF_LEVELS
accs = [results_by_qf["qf100_original"]["accuracy"]] + [results_by_qf[f"qf{qf}"]["accuracy"] for qf in QF_LEVELS]

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(xs, accs, marker="o", color="#16a34a")
ax.axhline(acc0, color="#6b7280", lw=1, ls="--", label="QF=100 baseline")
ax.set_xlabel("JPEG quality factor (higher = less degraded)")
ax.set_ylabel("Disease-classification accuracy")
ax.invert_xaxis()
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig_path = REPO / "paper" / "figs" / "accuracy_vs_qf.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"\n  Saved: {fig_path}")

# ── Save JSON ──────────────────────────────────────────────────────────────────
out = {"n_subset": N_SUBSET, "results_by_qf": results_by_qf}
out_path = REPO / "results" / "qf_accuracy_results.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"  Saved: {out_path}")
print("\n=== DONE ===")
