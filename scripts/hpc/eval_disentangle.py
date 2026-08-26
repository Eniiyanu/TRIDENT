"""Disentanglement diagnostic: does q (quality head) carry information beyond u
(1 - max softmax probability, the confidence-derived uncertainty magnitude)?

Motivation: eval_ablation.py showed magnitude-only routing (uses u for every
decision) matches or beats source-aware routing (q for retake, u for refer) on
both val and test, including at QF=30 where q was expected to win decisively.
If q and u are highly correlated, that directly explains the result: there is
no independent "quality" axis for the source-aware policy to exploit that
magnitude routing doesn't already capture through u.

Two checks:
  1. Global correlation between q and u on natural (undegraded) val/test images.
  2. Controlled sweep: degrade a test subset across QF in {10,20,30,50,70,90}
     plus the untouched original (QF=100 anchor), then correlate q and u
     against the known ground-truth QF at each level. If u tracks QF nearly as
     well as q does, the quality head is redundant with confidence-derived
     uncertainty for this purpose.

Run: sbatch scripts/hpc/submit_disentangle.sh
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
    for net in nets:
        out = T.predict(net, frame, DEVICE, num_workers=0)
        probs_list.append(scale(out["logits"]))
        q_list.append(out["q"])
        p_imp_list.append(out["p_imp"])
    return (np.stack(probs_list).mean(0),
            np.stack(q_list).mean(0),
            np.stack(p_imp_list).mean(0))

def corr(a, b):
    pear  = stats.pearsonr(a, b)
    spear = stats.spearmanr(a, b)
    return {"pearson_r": float(pear[0]), "pearson_p": float(pear[1]),
            "spearman_r": float(spear[0]), "spearman_p": float(spear[1])}

# ── Check 1: natural (undegraded) images ──────────────────────────────────────
print("\n=== CHECK 1: natural val/test images ===")
vprob, vq, vp_imp = ensemble_predict(val_f)
vu = 1.0 - vprob.max(axis=1)
tprob, tq, tp_imp = ensemble_predict(test_f)
tu = 1.0 - tprob.max(axis=1)

natural_corr = {
    "val_q_vs_u":  corr(vq, vu),
    "test_q_vs_u": corr(tq, tu),
}
print(f"  val  q vs u:  pearson r={natural_corr['val_q_vs_u']['pearson_r']:.3f}  spearman r={natural_corr['val_q_vs_u']['spearman_r']:.3f}")
print(f"  test q vs u:  pearson r={natural_corr['test_q_vs_u']['pearson_r']:.3f}  spearman r={natural_corr['test_q_vs_u']['spearman_r']:.3f}")

# ── Check 2: controlled QF degradation sweep ──────────────────────────────────
print("\n=== CHECK 2: controlled QF degradation sweep ===")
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

sub_prob0, sub_q0, _ = ensemble_predict(subset_f)
sub_u0 = 1.0 - sub_prob0.max(axis=1)

all_q  = [sub_q0]
all_u  = [sub_u0]
all_qf = [np.full(N_SUBSET, 100)]
sweep_summary = {"qf100_original": {"mean_q": float(sub_q0.mean()), "mean_u": float(sub_u0.mean())}}

for qf in QF_LEVELS:
    print(f"  Degrading subset (n={N_SUBSET}) to QF={qf} ...")
    deg_f, tmpdir = degrade_frame(subset_f, qf)
    prob_d, q_d, _ = ensemble_predict(deg_f)
    u_d = 1.0 - prob_d.max(axis=1)
    all_q.append(q_d); all_u.append(u_d); all_qf.append(np.full(N_SUBSET, qf))
    sweep_summary[f"qf{qf}"] = {"mean_q": float(q_d.mean()), "mean_u": float(u_d.mean())}
    shutil.rmtree(tmpdir, ignore_errors=True)

pooled_q  = np.concatenate(all_q)
pooled_u  = np.concatenate(all_u)
pooled_qf = np.concatenate(all_qf)

sweep_corr = {
    "q_vs_qf":       corr(pooled_q, pooled_qf),
    "u_vs_qf":       corr(pooled_u, pooled_qf),
    "q_vs_u_pooled": corr(pooled_q, pooled_u),
}
print(f"\n  Pooled across QF sweep (n={len(pooled_qf)}):")
print(f"    q vs QF:  pearson r={sweep_corr['q_vs_qf']['pearson_r']:.3f}  spearman r={sweep_corr['q_vs_qf']['spearman_r']:.3f}")
print(f"    u vs QF:  pearson r={sweep_corr['u_vs_qf']['pearson_r']:.3f}  spearman r={sweep_corr['u_vs_qf']['spearman_r']:.3f}")
print(f"    q vs u:   pearson r={sweep_corr['q_vs_u_pooled']['pearson_r']:.3f}  spearman r={sweep_corr['q_vs_u_pooled']['spearman_r']:.3f}")

# ── Figure: mean q and u vs QF level ──────────────────────────────────────────
xs      = [100] + QF_LEVELS
q_means = [sweep_summary["qf100_original"]["mean_q"]] + [sweep_summary[f"qf{qf}"]["mean_q"] for qf in QF_LEVELS]
u_means = [sweep_summary["qf100_original"]["mean_u"]] + [sweep_summary[f"qf{qf}"]["mean_u"] for qf in QF_LEVELS]

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(xs, q_means, marker="o", label=r"mean $\hat{q}$ (quality head)", color="#2563eb")
ax.plot(xs, u_means, marker="s", label=r"mean $u$ (1 - max softmax)", color="#dc2626")
ax.set_xlabel("JPEG quality factor (higher = less degraded)")
ax.set_ylabel("Mean signal value")
ax.invert_xaxis()
ax.legend(fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig_path = REPO / "paper" / "figs" / "disentangle_qf_sweep.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"\n  Saved: {fig_path}")

# ── Save JSON ──────────────────────────────────────────────────────────────────
out = {
    "natural_correlations":  natural_corr,
    "qf_sweep_correlations": sweep_corr,
    "qf_sweep_means":        sweep_summary,
    "n_subset":              N_SUBSET,
}
out_path = REPO / "results" / "disentangle_results.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"  Saved: {out_path}")
print("\n=== DONE ===")
