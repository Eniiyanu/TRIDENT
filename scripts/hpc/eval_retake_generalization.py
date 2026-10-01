"""Does retraining q-hat on retake-correctable corruptions fix its blur blindness --
and does it generalize to exposure too? What does it cost on JPEG?

Camera-ready response to Reviewer FYCA (GlobalSouthAI): the JPEG-trained quality head
(results/hpc_focal) does not track blur severity (r=0.11) even though blur -- unlike
JPEG recompression -- is a failure an actual CHW retake can fix. FYCA asked how the
retake policy would change if q-hat were instead trained on retake-correctable failures.
scripts/hpc/train_hpc.py --quality_corruption retake (submit_retake_quality.sh) trains
that variant into results/hpc_retake_quality. This script loads BOTH 3-seed ensembles
and re-runs the same diagnostic (mean q vs. severity, and Mann-Whitney q/u on
flipped-vs-not images) across THREE corruption families on the identical 300-image
test subset, so the two models are directly comparable:

  - JPEG          (QF sweep, PIL-based)     -- in-distribution for hpc_focal, OOD for hpc_retake_quality
  - Gaussian blur (severity sweep)          -- OOD for hpc_focal, in-distribution for hpc_retake_quality
  - Exposure, dark and bright (severity)    -- OOD for hpc_focal, in-distribution for hpc_retake_quality

Severity levels for blur/exposure are config.RETAKE_SEVERITIES -- the exact grid
hpc_retake_quality trained on -- so its numbers are a clean in-distribution check,
while hpc_focal's numbers on that same grid show what (if anything) JPEG-only
training transfers.

Run: sbatch scripts/hpc/submit_eval_retake_generalization.sh
"""
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image as PILImage
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trident import config, data, calibrate
from trident import train as T, model as M
from trident.degrade import blur_severity, exposure_severity

config.seed_everything()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ── Paths ────────────────────────────────────────────────────────────────────
label_csv  = str(REPO / "PASSION_MICCAI_2024" / "label.csv")
split_csv  = str(REPO / "PASSION_project" / "MICCAI_2024" / "PASSION_split.csv")
images_dir = str(REPO / "PASSION_MICCAI_2024" / "images")

ENSEMBLES = {
    "jpeg_trained":   Path(os.environ.get("JPEG_CKPT_DIR",   str(REPO / "results" / "hpc_focal"))),
    "retake_trained": Path(os.environ.get("RETAKE_CKPT_DIR", str(REPO / "results" / "hpc_retake_quality"))),
}
SEEDS = [42, 1, 2]


def find_ckpt(ckpt_dir, seed):
    for name in [f"best_model_single_seed{seed}.pt",
                 f"best_model_seed{seed}.pt",
                 f"checkpoint_seed{seed}.pt"]:
        p = ckpt_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No checkpoint for seed {seed} in {ckpt_dir}")


def load_ensemble(ckpt_dir):
    nets = []
    for seed in SEEDS:
        ckpt = find_ckpt(ckpt_dir, seed)
        net = M.build_model("single", pretrained=False).to(DEVICE)
        net.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        net.eval()
        nets.append(net)
        print(f"    loaded seed {seed}: {ckpt.name}")
    return nets


def corr(a, b):
    pear = stats.pearsonr(a, b)
    spear = stats.spearmanr(a, b)
    return {"pearson_r": float(pear[0]), "pearson_p": float(pear[1]),
            "spearman_r": float(spear[0]), "spearman_p": float(spear[1])}


# ── Data ─────────────────────────────────────────────────────────────────────
df = data.load_labels(label_csv, split_csv)
img_df = data.build_image_table(df, images_dir)
sp = data.make_splits(df)
val_f = data.frame_for(img_df, sp["val"])
test_f = data.frame_for(img_df, sp["test"])
print(f"val {len(val_f)} | test {len(test_f)}")

img_col = next((c for c in test_f.columns if c in
                ("path", "image_path", "filepath", "img_path", "file")), None)
if img_col is None:
    raise RuntimeError(f"Cannot identify image-path column; columns={list(test_f.columns)}")

# Same 300-image subset (seed=42) as eval_disentangle.py / eval_qf_accuracy.py /
# eval_blur_diagnostic.py, so all corruption-family diagnostics stay comparable.
N_SUBSET = min(int(os.environ.get("EVAL_N_SUBSET", 300)), len(test_f))
rng = np.random.RandomState(42)
subset_idx = rng.choice(len(test_f), size=N_SUBSET, replace=False)
subset_f = test_f.iloc[subset_idx].reset_index(drop=True)

QF_LEVELS = [10, 20, 30, 50, 70, 90]           # matches eval_disentangle.py / eval_qf_accuracy.py
SEVERITY_LEVELS = config.RETAKE_SEVERITIES     # exact grid hpc_retake_quality trained on


# ── Degradation generators (write to a tmpdir, near-lossless JPEG re-save) ────
def jpeg_frame(frame, qf):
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


def cv2_corruption_frame(frame, fn, tag):
    """fn(bgr_ndarray) -> bgr_ndarray. Saved at quality=95 (near-lossless) so JPEG
    recompression itself isn't a confound for the blur/exposure sweeps."""
    tmpdir = Path(tempfile.mkdtemp())
    rows = []
    for _, row in frame.iterrows():
        src = Path(row[img_col])
        dst = tmpdir / (src.stem + f"_{tag}.jpg")
        bgr = cv2.imread(str(src))
        # Match training: PassionDataset applies corruptions AFTER capping to IMG_SIZE*2
        # (448px) max side. Blurring the full-resolution photo instead and letting the
        # loader downscale it afterwards shrinks the blur by the same factor, making the
        # eval blur far weaker than the blur q-hat was trained on.
        cap = config.IMG_SIZE * 2
        h, w = bgr.shape[:2]
        if max(h, w) > cap:
            s = cap / max(h, w)
            bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))),
                             interpolation=cv2.INTER_AREA)
        deg = fn(bgr)
        cv2.imwrite(str(dst), deg, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        rows.append({**row.to_dict(), img_col: str(dst)})
    return pd.DataFrame(rows), tmpdir


# ── Core per-ensemble sweep runner ────────────────────────────────────────────
def run_sweep(nets, scale, levels, severity_metric, make_frame, sweep_name):
    """levels: list of sweep values (QF or severity). make_frame(level) -> (frame, tmpdir).
    severity_metric(level) -> float used for the pooled correlation x-axis (so QF, which
    DEcreases with worsening quality, and severity, which INcreases, both plot sensibly)."""
    def ensemble_predict(frame):
        probs_list, q_list = [], []
        y = None
        for net in nets:
            out = T.predict(net, frame, DEVICE, num_workers=0)
            probs_list.append(scale(out["logits"]))
            q_list.append(out["q"])
            y = out["y"]
        return np.stack(probs_list).mean(0), np.stack(q_list).mean(0), y

    print(f"\n  --- sweep: {sweep_name} (baseline) ---")
    prob0, q0, y_true = ensemble_predict(subset_f)
    u0 = 1.0 - prob0.max(axis=1)
    pred0 = prob0.argmax(axis=1)
    correct0 = (pred0 == y_true)
    acc0 = float(correct0.mean())
    print(f"    baseline accuracy={acc0:.4f}  mean_q={q0.mean():.3f}  mean_u={u0.mean():.3f}")

    all_q, all_u, all_metric = [q0], [u0], [severity_metric(None)]
    by_level = {
        "baseline": {"accuracy": acc0, "mean_q": float(q0.mean()), "mean_u": float(u0.mean()),
                     "n_flipped_to_wrong": 0, "n_flipped_to_right": 0},
    }

    for level in levels:
        frame_d, tmpdir = make_frame(level)
        prob_d, q_d, y_d = ensemble_predict(frame_d)
        shutil.rmtree(tmpdir, ignore_errors=True)
        u_d = 1.0 - prob_d.max(axis=1)
        pred_d = prob_d.argmax(axis=1)
        correct_d = (pred_d == y_d)
        acc_d = float(correct_d.mean())

        all_q.append(q_d); all_u.append(u_d); all_metric.append(severity_metric(level))

        flipped_to_wrong = correct0 & (~correct_d)
        flipped_to_right = (~correct0) & correct_d
        n_fw, n_fr = int(flipped_to_wrong.sum()), int(flipped_to_right.sum())

        entry = {"accuracy": acc_d, "mean_q": float(q_d.mean()), "mean_u": float(u_d.mean()),
                 "n_flipped_to_wrong": n_fw, "n_flipped_to_right": n_fr}

        if n_fw >= 2 and (N_SUBSET - n_fw) >= 2:
            q_f, q_n = q_d[flipped_to_wrong], q_d[~flipped_to_wrong]
            u_f, u_n = u_d[flipped_to_wrong], u_d[~flipped_to_wrong]
            mw_q = stats.mannwhitneyu(q_f, q_n, alternative="greater")
            mw_u = stats.mannwhitneyu(u_f, u_n, alternative="greater")
            entry.update({
                "mean_q_flipped": float(q_f.mean()), "mean_q_not_flipped": float(q_n.mean()),
                "mean_u_flipped": float(u_f.mean()), "mean_u_not_flipped": float(u_n.mean()),
                "mannwhitney_q_p": float(mw_q.pvalue), "mannwhitney_u_p": float(mw_u.pvalue),
            })
        print(f"    level={level}  acc={acc_d:.4f} (d={acc_d-acc0:+.4f})  "
              f"flipped={n_fw}/{N_SUBSET}  mean_q={q_d.mean():.3f}  mean_u={u_d.mean():.3f}")
        by_level[str(level)] = entry

    pooled_q = np.concatenate(all_q)
    pooled_u = np.concatenate(all_u)
    pooled_m = np.concatenate([np.full(N_SUBSET, m) for m in all_metric])
    sweep_corr = {
        "q_vs_severity": corr(pooled_q, pooled_m),
        "u_vs_severity": corr(pooled_u, pooled_m),
        "q_vs_u_pooled": corr(pooled_q, pooled_u),
    }
    print(f"    pooled: q vs severity r={sweep_corr['q_vs_severity']['pearson_r']:.3f}  "
          f"u vs severity r={sweep_corr['u_vs_severity']['pearson_r']:.3f}")
    return {"by_level": by_level, "correlations": sweep_corr}


# ── Run both ensembles across all corruption families ─────────────────────────
results = {}
for ens_name, ckpt_dir in ENSEMBLES.items():
    print(f"\n{'='*70}\nEnsemble: {ens_name}  ({ckpt_dir})\n{'='*70}")
    if not ckpt_dir.exists():
        print(f"  SKIPPED: {ckpt_dir} not found")
        continue
    nets = load_ensemble(ckpt_dir)
    vp0 = T.predict(nets[0], val_f, DEVICE, num_workers=0)
    _, scale = calibrate.fit_temperature(vp0["logits"], vp0["y"])

    ens_results = {}
    ens_results["jpeg"] = run_sweep(
        nets, scale, QF_LEVELS,
        severity_metric=lambda lvl: 100 if lvl is None else lvl,   # QF itself (higher = cleaner)
        make_frame=lambda qf: jpeg_frame(subset_f, qf),
        sweep_name="jpeg",
    )
    ens_results["blur"] = run_sweep(
        nets, scale, SEVERITY_LEVELS,
        severity_metric=lambda lvl: 0.0 if lvl is None else lvl,
        make_frame=lambda s: cv2_corruption_frame(subset_f, lambda bgr: blur_severity(bgr, s), f"blur{s}"),
        sweep_name="blur",
    )
    ens_results["exposure_dark"] = run_sweep(
        nets, scale, SEVERITY_LEVELS,
        severity_metric=lambda lvl: 0.0 if lvl is None else lvl,
        make_frame=lambda s: cv2_corruption_frame(
            subset_f, lambda bgr: exposure_severity(bgr, s, direction="dark"), f"dark{s}"),
        sweep_name="exposure_dark",
    )
    ens_results["exposure_bright"] = run_sweep(
        nets, scale, SEVERITY_LEVELS,
        severity_metric=lambda lvl: 0.0 if lvl is None else lvl,
        make_frame=lambda s: cv2_corruption_frame(
            subset_f, lambda bgr: exposure_severity(bgr, s, direction="bright"), f"bright{s}"),
        sweep_name="exposure_bright",
    )
    results[ens_name] = ens_results
    del nets
    torch.cuda.empty_cache() if DEVICE == "cuda" else None

# ── Comparison figure: mean q-hat vs. severity, both ensembles overlaid ───────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
panels = [("jpeg", "JPEG quality factor (higher = cleaner)", QF_LEVELS, [100] + QF_LEVELS, True),
          ("blur", "Blur severity", SEVERITY_LEVELS, [0.0] + SEVERITY_LEVELS, False),
          ("exposure_dark", "Underexposure severity", SEVERITY_LEVELS, [0.0] + SEVERITY_LEVELS, False)]

for ax, (key, xlabel, levels, xs, invert) in zip(axes, panels):
    for ens_name, style in [("jpeg_trained", "--"), ("retake_trained", "-")]:
        if ens_name not in results:
            continue
        by_level = results[ens_name][key]["by_level"]
        ys = [by_level["baseline"]["mean_q"]] + [by_level[str(l)]["mean_q"] for l in levels]
        color = "#2563eb" if ens_name == "jpeg_trained" else "#16a34a"
        ax.plot(xs, ys, style, marker="o", color=color, label=f"q-hat ({ens_name})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"mean $\hat{q}$")
    if invert:
        ax.invert_xaxis()
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig_path = Path(os.environ.get("RETAKE_GEN_FIG", str(REPO / "paper" / "figs" / "retake_generalization.png")))
fig_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"\nSaved figure: {fig_path}")

# ── Save JSON ──────────────────────────────────────────────────────────────────
out = {"n_subset": N_SUBSET, "qf_levels": QF_LEVELS, "severity_levels": SEVERITY_LEVELS,
       "results": results}
out_path = Path(os.environ.get("RETAKE_GEN_JSON",
                str(REPO / "results" / "retake_generalization_results.json")))
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"Saved: {out_path}")
print("\n=== DONE ===")
