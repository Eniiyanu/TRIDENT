"""Bootstrap 95% CIs for the paper's headline numbers.

Addresses reviewer requests for confidence intervals on:
  1. Impetiginization AUROC and F1@0.5  (Table 5)            -- image-level bootstrap
  2. Subject-level balanced accuracy    (Table 1, the "tie")  -- subject-level bootstrap
  3. Cost reduction over confidence-only (abstract / Table 6) -- image-level bootstrap

Loads the 3-seed ensemble, runs inference on val (to tune triage thresholds and fit
temperature) and test, then bootstraps N=2000 resamples for each quantity. Resampling
is done at the level the metric is reported at: subjects for BA, images otherwise.

Run: sbatch scripts/hpc/submit_bootstrap.sh
"""
import sys, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, f1_score

from trident import config, data, metrics, triage, calibrate
from trident import train as T, model as M

config.seed_everything()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
RNG = np.random.default_rng(42)
N_BOOT = 2000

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

def ci95(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)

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
vp0      = T.predict(nets[0], val_f, DEVICE, num_workers=0)
_, scale = calibrate.fit_temperature(vp0["logits"], vp0["y"])

def ensemble_predict(frame):
    probs_list, q_list, p_imp_list = [], [], []
    out = None
    for net in nets:
        out = T.predict(net, frame, DEVICE, num_workers=0)
        probs_list.append(scale(out["logits"]))
        q_list.append(out["q"])
        p_imp_list.append(out["p_imp"])
    return (np.stack(probs_list).mean(0),
            np.stack(q_list).mean(0),
            np.stack(p_imp_list).mean(0),
            out["y"], out["impetig"], np.asarray(out["subject_id"]))

print("Running ensemble on val ...")
vprob, vq, vp_imp, vy, vimpetig, _ = ensemble_predict(val_f)
vpred = vprob.argmax(1)

print("Running ensemble on test ...")
tprob, tq, tp_imp, ty, timpetig, tsubj = ensemble_predict(test_f)
pred = tprob.argmax(1)
n    = len(ty)
print(f"Test: {n} images, {int(timpetig.sum())} impetiginized ({timpetig.mean()*100:.1f}%)")

out = {"n_test": int(n), "n_positives": int(timpetig.sum()), "n_bootstrap": N_BOOT}

# ── 1. Impetiginization AUROC + F1 (image-level) ──────────────────────────────
print("\n=== 1. Impetiginization AUROC / F1 ===")
auroc_pt = roc_auc_score(timpetig, tp_imp)
f1_pt    = f1_score(timpetig, (tp_imp >= 0.5).astype(int), zero_division=0)
auroc_boot = np.zeros(N_BOOT)
f1_boot    = np.zeros(N_BOOT)
for i in range(N_BOOT):
    idx = RNG.integers(0, n, size=n)
    y_b, p_b = timpetig[idx], tp_imp[idx]
    auroc_boot[i] = auroc_pt if (y_b.sum() == 0 or y_b.sum() == n) else roc_auc_score(y_b, p_b)
    f1_boot[i]    = f1_score(y_b, (p_b >= 0.5).astype(int), zero_division=0)
auroc_lo, auroc_hi = ci95(auroc_boot)
f1_lo, f1_hi       = ci95(f1_boot)
print(f"  AUROC : {auroc_pt:.3f}  95% CI [{auroc_lo:.3f}, {auroc_hi:.3f}]")
print(f"  F1@0.5: {f1_pt:.3f}  95% CI [{f1_lo:.3f}, {f1_hi:.3f}]")
out["auroc"]     = {"point": round(float(auroc_pt), 4), "ci95_lo": auroc_lo, "ci95_hi": auroc_hi}
out["f1_at_0p5"] = {"point": round(float(f1_pt), 4),    "ci95_lo": f1_lo,    "ci95_hi": f1_hi}

# ── 2. Subject-level balanced accuracy (subject-level) ────────────────────────
print("\n=== 2. Subject-level balanced accuracy ===")
subj_probs, subj_ids = metrics.subject_aggregate(tsubj, tprob)
subj_y_map = pd.DataFrame({"subject_id": tsubj, "y": ty}).groupby("subject_id")["y"].first()
subj_y     = subj_y_map.loc[subj_ids].to_numpy()
subj_pred  = subj_probs.argmax(1)
S          = len(subj_y)
ba_pt      = metrics.bal_acc(subj_y, subj_pred)
ba_boot    = np.zeros(N_BOOT)
for i in range(N_BOOT):
    idx = RNG.integers(0, S, size=S)
    ba_boot[i] = metrics.bal_acc(subj_y[idx], subj_pred[idx])
ba_lo, ba_hi = ci95(ba_boot)
print(f"  Subjects: {S}")
print(f"  Subject BA: {ba_pt:.3f}  95% CI [{ba_lo:.3f}, {ba_hi:.3f}]  (baseline 0.70)")
out["n_subjects"] = int(S)
out["subject_ba"] = {"point": round(float(ba_pt), 4), "ci95_lo": ba_lo, "ci95_hi": ba_hi}

# ── 3. Cost reduction over confidence-only (image-level) ──────────────────────
print("\n=== 3. Cost reduction: source-aware tuned vs confidence-only ===")
best_src = triage.select_thresholds(vprob, vq, vp_imp, vy, vimpetig, vpred)
best_cu  = triage.select_tau_u_confidence(vprob, vy, vimpetig, vpred)
t_imp = (best_src or {}).get("tau_imp", 0.4)
t_q   = (best_src or {}).get("tau_q",   0.3)
t_u   = (best_src or {}).get("tau_u",   0.3)
tau_u_cu = (best_cu or {}).get("tau_u", 0.3)

act_conf  = triage.confidence_only_rule(tprob, tau_u=tau_u_cu)
act_tuned = triage.cost_rule(tprob, tq, tp_imp, tau_imp=t_imp, tau_q=t_q, tau_u=t_u) \
            if best_src else triage.cost_rule(tprob, tq, tp_imp)

cost_conf_pt  = triage.total_cost(act_conf,  ty, pred, timpetig)
cost_tuned_pt = triage.total_cost(act_tuned, ty, pred, timpetig)
red_pt        = 100.0 * (cost_conf_pt - cost_tuned_pt) / cost_conf_pt
red_boot      = np.zeros(N_BOOT)
for i in range(N_BOOT):
    idx = RNG.integers(0, n, size=n)
    c_conf  = triage.total_cost(act_conf[idx],  ty[idx], pred[idx], timpetig[idx])
    c_tuned = triage.total_cost(act_tuned[idx], ty[idx], pred[idx], timpetig[idx])
    red_boot[i] = 100.0 * (c_conf - c_tuned) / c_conf if c_conf > 0 else 0.0
red_lo, red_hi = ci95(red_boot)
print(f"  Confidence-only cost: {cost_conf_pt:.4f} | source-aware tuned: {cost_tuned_pt:.4f}")
print(f"  Cost reduction: {red_pt:.1f}%  95% CI [{red_lo:.1f}%, {red_hi:.1f}%]")
out["cost_confidence_only"]   = round(float(cost_conf_pt), 4)
out["cost_source_aware_tuned"] = round(float(cost_tuned_pt), 4)
out["cost_reduction_pct"]     = {"point": round(float(red_pt), 2), "ci95_lo": red_lo, "ci95_hi": red_hi}

# ── Save JSON ────────────────────────────────────────────────────────────────
out_path = REPO / "results" / "bootstrap_ci.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved: {out_path}")
print("=== DONE ===")
