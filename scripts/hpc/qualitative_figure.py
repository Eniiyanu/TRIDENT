"""Generate qualitative triage figure (4 scenarios) for the TRIDENT paper.

Finds one representative example for each routing scenario:
  (a) Quality failure  → Retake   (image at QF=30, q̂ fires)
  (b) Confident + safe → Treat    (clean, low u, low p̂_imp)
  (c) Epistemic doubt  → Refer    (clean, high u, low p̂_imp, no safety gate)
  (d) Safety gate      → Refer    (clean, high p̂_imp, impetiginized ground truth)

Output: paper/figs/qualitative_triage.png

Usage on Narval:
    module load python/3.11 cuda/12.2 cudnn/8.9.5.29 opencv/4.13.0
    source $SCRATCH/trident_venv/bin/activate
    cd $SCRATCH/MICCAI
    python scripts/hpc/qualitative_figure.py --ckpt_dir results/hpc_single
"""
import argparse, os, sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HUGGINGFACE_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import cv2
cv2.setNumThreads(0)

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torch.utils.data import DataLoader

from trident import config, data as D, calibrate, model as M
from trident.degrade import simulate_whatsapp

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt_dir", default="results/hpc_single")
parser.add_argument("--arch",     default="single")
parser.add_argument("--out",      default="paper/figs/qualitative_triage.png")
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
config.seed_everything(42)
print(f"Device: {DEVICE}", flush=True)

CLASS_NAMES = ["Eczema", "Fungal", "Scabies", "Others"]
TAU_U   = 0.3
TAU_Q   = 0.5
TAU_IMP = 0.3

# ── data ──────────────────────────────────────────────────────────────────────
label_csv  = os.environ.get("PASSION_LABEL_CSV",
             str(REPO / "PASSION_MICCAI_2024" / "label.csv"))
split_csv  = os.environ.get("PASSION_SPLIT_CSV",
             str(REPO / "PASSION_project" / "MICCAI_2024" / "PASSION_split.csv"))
images_dir = os.environ.get("PASSION_IMAGES_DIR",
             str(REPO / "PASSION_MICCAI_2024" / "images_448"))

df     = D.load_labels(label_csv, split_csv)
img_df = D.build_image_table(df, images_dir)
sp     = D.make_splits(df)
val_f  = D.frame_for(img_df, sp["val"])
test_f = D.frame_for(img_df, sp["test"])
print(f"val {len(val_f)} | test {len(test_f)}", flush=True)

# ── load ensemble ─────────────────────────────────────────────────────────────
ckpt_dir = REPO / args.ckpt_dir
ckpts = sorted(ckpt_dir.glob(f"best_model_{args.arch}_seed*.pt"))
print(f"Checkpoints: {[c.name for c in ckpts]}", flush=True)

nets = []
for ck in ckpts:
    net = M.build_model(args.arch, pretrained=False).to(DEVICE)
    net.load_state_dict(torch.load(ck, map_location=DEVICE))
    net.eval()
    nets.append(net)


def _softmax_T(logits, T):
    l = logits / T - logits.max(1, keepdims=True) / T
    e = np.exp(l)
    return e / e.sum(1, keepdims=True)


def run_inference(frame, fixed_qf=None):
    ds = D.PassionDataset(frame, train=False, fixed_qf=fixed_qf)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0,
                    pin_memory=(DEVICE == "cuda"))
    LG, QP, IL, Y = [], [], [], []
    with torch.no_grad():
        for xb, yb, ib, qb in dl:
            lg, qp, il = nets[0](xb.to(DEVICE))  # single model first
            LG.append(lg.float().cpu().numpy())
            QP.append(torch.sigmoid(qp).float().cpu().numpy())
            IL.append(torch.sigmoid(il).float().cpu().numpy())
            Y.append(yb.numpy())
    return (np.concatenate(LG), np.concatenate(QP),
            np.concatenate(IL), np.concatenate(Y))


# Calibrate on val (use seed-42 model = first checkpoint)
print("Calibrating on val set...", flush=True)
LG_v, _, _, Y_v = run_inference(val_f)
T_val, _ = calibrate.fit_temperature(LG_v, Y_v)
print(f"  T = {T_val:.4f}", flush=True)

# Full ensemble inference
def ensemble_infer(frame, fixed_qf=None):
    all_probs, all_q, all_imp = [], [], []
    Y_out = None
    for i, net in enumerate(nets):
        ds = D.PassionDataset(frame, train=False, fixed_qf=fixed_qf)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0,
                        pin_memory=(DEVICE == "cuda"))
        LG, QP, IL, Y = [], [], [], []
        with torch.no_grad():
            for xb, yb, ib, qb in dl:
                lg, qp, il = net(xb.to(DEVICE))
                LG.append(lg.float().cpu().numpy())
                QP.append(torch.sigmoid(qp).float().cpu().numpy())
                IL.append(torch.sigmoid(il).float().cpu().numpy())
                Y.append(yb.numpy())
        LG = np.concatenate(LG)
        all_probs.append(_softmax_T(LG, T_val))
        all_q.append(np.concatenate(QP))
        all_imp.append(np.concatenate(IL))
        if Y_out is None:
            Y_out = np.concatenate(Y)
    return (np.mean(all_probs, 0), np.mean(all_q, 0),
            np.mean(all_imp, 0), Y_out)


print("Inference: clean images...", flush=True)
probs_c, q_c, imp_c, Y_test = ensemble_infer(test_f)
u_c    = 1 - probs_c.max(1)
pred_c = probs_c.argmax(1)

print("Inference: QF=30 images...", flush=True)
probs_30, q_30, imp_30, _ = ensemble_infer(test_f, fixed_qf=30)
u_30 = 1 - probs_30.max(1)

# ── triage rule ───────────────────────────────────────────────────────────────
def triage(u, q, p_imp):
    if p_imp >= TAU_IMP:
        return "refer", "safety gate"
    if u <= TAU_U:
        return "treat", "confident"
    if q >= TAU_Q:
        return "retake", "quality"
    return "refer", "epistemic"

# ── find representative examples ──────────────────────────────────────────────
candidates = {"retake": [], "treat": [], "refer_ep": [], "refer_sg": []}

for i in range(len(test_f)):
    row = test_f.iloc[i]
    gt_imp = int(row["impetig_int"])
    u, q, p = float(u_c[i]), float(q_c[i]), float(imp_c[i])
    u3, q3, p3 = float(u_30[i]), float(q_30[i]), float(imp_30[i])

    act30, why30 = triage(u3, q3, p3)
    act_c, why_c = triage(u, q, p)

    # (a) retake: QF=30 crosses quality threshold
    if act30 == "retake" and q3 > TAU_Q:
        candidates["retake"].append((q3, i, probs_30[i], q3, p3, u3, 30))

    # (b) treat: clean, correct, very confident, not impetiginized
    if (act_c == "treat" and pred_c[i] == Y_test[i]
            and u < 0.20 and p < 0.15 and gt_imp == 0):
        candidates["treat"].append((1 - u, i, probs_c[i], q, p, u, 100))

    # (c) refer epistemic: clean, NOT safety-gate, high u, low q
    if (act_c == "refer" and why_c == "epistemic"
            and u > 0.40 and q < 0.25 and p < TAU_IMP):
        candidates["refer_ep"].append((u, i, probs_c[i], q, p, u, 100))

    # (d) safety gate: clean, high p_imp, ground-truth positive
    if (act_c == "refer" and why_c == "safety gate"
            and p > 0.50 and gt_imp == 1):
        candidates["refer_sg"].append((p, i, probs_c[i], q, p, u, 100))

# Sort by clearest signal and take best
def best(lst, fallback_key, n=3):
    lst.sort(key=lambda x: -x[0])
    return [x[1:] for x in lst[:n]] if lst else None

best_retake   = best(candidates["retake"],   "retake")
best_treat    = best(candidates["treat"],    "treat")
best_refer_ep = best(candidates["refer_ep"], "refer_ep")
best_refer_sg = best(candidates["refer_sg"], "refer_sg")

# Fallbacks for edge cases
if not best_retake:
    i = int(np.argmax(q_30))
    best_retake = [(i, probs_30[i], float(q_30[i]), float(imp_30[i]), float(u_30[i]), 30)]

if not best_treat:
    mask = (u_c < 0.25) & (pred_c == Y_test) & (imp_c < 0.3)
    idx = np.where(mask)[0]
    i = int(idx[np.argmin(u_c[idx])]) if len(idx) else int(np.argmin(u_c))
    best_treat = [(i, probs_c[i], float(q_c[i]), float(imp_c[i]), float(u_c[i]), 100)]

if not best_refer_ep:
    mask = (imp_c < TAU_IMP) & (q_c < TAU_Q)
    idx = np.where(mask)[0]
    i = int(idx[np.argmax(u_c[idx])]) if len(idx) else int(np.argmax(u_c))
    best_refer_ep = [(i, probs_c[i], float(q_c[i]), float(imp_c[i]), float(u_c[i]), 100)]

if not best_refer_sg:
    i = int(np.argmax(imp_c))
    best_refer_sg = [(i, probs_c[i], float(q_c[i]), float(imp_c[i]), float(u_c[i]), 100)]

chosen = {
    "retake":   best_retake[0],
    "treat":    best_treat[0],
    "refer_ep": best_refer_ep[0],
    "refer_sg": best_refer_sg[0],
}
for k, v in chosen.items():
    print(f"  {k}: img_idx={v[0]}  q={v[2]:.3f}  p_imp={v[3]:.3f}  u={v[4]:.3f}  qf={v[5]}", flush=True)


# ── image loader ──────────────────────────────────────────────────────────────
def load_img(idx, qf=100, size=280):
    row = test_f.iloc[idx]
    bgr = cv2.imread(row["path"])
    if bgr is None:
        return np.zeros((size, size, 3), np.uint8)
    if qf < 100:
        bgr = simulate_whatsapp(bgr, qf, 1.0)
    h, w = bgr.shape[:2]
    s = size / max(h, w)
    bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))))
    # Pad to square
    pad_h = size - bgr.shape[0]
    pad_w = size - bgr.shape[1]
    bgr = cv2.copyMakeBorder(bgr, pad_h // 2, pad_h - pad_h // 2,
                             pad_w // 2, pad_w - pad_w // 2,
                             cv2.BORDER_CONSTANT, value=(240, 240, 240))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ── figure ────────────────────────────────────────────────────────────────────
ACTION_COLOR = {"retake": "#E07B00", "treat": "#2A8A2A", "refer": "#CC2222"}
ROW_META = [
    ("retake",   "(a)", "retake",  "Quality failure — ask for retake"),
    ("treat",    "(b)", "treat",   "Confident & safe — treat locally"),
    ("refer_ep", "(c)", "refer",   "Epistemic uncertainty — refer"),
    ("refer_sg", "(d)", "refer",   "Safety gate fires — refer"),
]

fig = plt.figure(figsize=(11, 14), facecolor="white")
# 4 rows × 3 cols: image | score bars | decision badge
gs = fig.add_gridspec(4, 3, width_ratios=[1.6, 2.2, 1.2],
                      hspace=0.45, wspace=0.25,
                      left=0.08, right=0.97, top=0.95, bottom=0.03)

col_titles = ["Input image", "Model outputs", "Triage decision"]
for ci, title in enumerate(col_titles):
    ax = fig.add_subplot(gs[0, ci])
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

for ri, (key, row_lbl, action, subtitle) in enumerate(ROW_META):
    idx, probs, q_hat, p_imp, u, qf = chosen[key]
    color = ACTION_COLOR[action]

    # ── image panel ───────────────────────────────────────────────────────────
    ax_img = fig.add_subplot(gs[ri, 0])
    img = load_img(idx, qf=qf)
    ax_img.imshow(img)
    ax_img.set_xticks([]); ax_img.set_yticks([])
    qf_str = f"QF = {qf}" if qf < 100 else "Clean"
    ax_img.set_xlabel(qf_str, fontsize=9.5, labelpad=2)
    ax_img.text(-0.18, 0.5, row_lbl, transform=ax_img.transAxes,
                fontsize=13, fontweight="bold", va="center", ha="center")
    for sp_name in ax_img.spines.values():
        sp_name.set_edgecolor(color)
        sp_name.set_linewidth(3)

    # ── score bars ────────────────────────────────────────────────────────────
    ax_bar = fig.add_subplot(gs[ri, 1])
    bar_vals    = [u,     q_hat,  p_imp]
    bar_taus    = [TAU_U, TAU_Q,  TAU_IMP]
    bar_labels  = [f"Uncertainty $u$",
                   f"Quality $\\hat{{q}}$",
                   f"Impetig $\\hat{{p}}_{{\\mathrm{{imp}}}}$"]
    bar_colors  = [ACTION_COLOR["refer"] if v >= t else "#5B8DB8"
                   for v, t in zip(bar_vals, bar_taus)]

    y_pos = [2, 1, 0]
    ax_bar.barh(y_pos, bar_vals, color=bar_colors,
                edgecolor="black", linewidth=0.7, height=0.5)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(bar_labels, fontsize=9.5)
    ax_bar.set_xlim(0, 1)
    ax_bar.set_xlabel("Score (0–1)", fontsize=9)
    ax_bar.tick_params(axis="x", labelsize=8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Threshold dashed lines
    for yp, tau in zip(y_pos, bar_taus):
        ax_bar.plot([tau, tau], [yp - 0.3, yp + 0.3],
                    color="black", ls="--", lw=1.2, alpha=0.6)
        ax_bar.text(tau + 0.01, yp + 0.32, f"τ={tau}",
                    fontsize=7, color="gray", va="bottom")

    # Value annotations
    for yp, v in zip(y_pos, bar_vals):
        ax_bar.text(min(v + 0.03, 0.93), yp, f"{v:.2f}",
                    va="center", ha="left", fontsize=9, fontweight="bold")

    # Disease prediction title
    pred_cls = int(probs.argmax())
    conf     = float(probs.max())
    gt_cls   = int(Y_test[idx])
    correct  = "✓" if pred_cls == gt_cls else "✗"
    ax_bar.set_title(
        f"Disease: {CLASS_NAMES[pred_cls]} ({conf:.0%}) {correct}",
        fontsize=9.5, pad=5,
        color="#2A8A2A" if pred_cls == gt_cls else "#CC2222"
    )

    # ── decision badge ────────────────────────────────────────────────────────
    ax_dec = fig.add_subplot(gs[ri, 2])
    ax_dec.set_xlim(0, 1); ax_dec.set_ylim(0, 1)
    ax_dec.set_xticks([]); ax_dec.set_yticks([])
    for sp_name in ax_dec.spines.values():
        sp_name.set_visible(False)

    rect = mpatches.FancyBboxPatch(
        (0.08, 0.35), 0.84, 0.30,
        boxstyle="round,pad=0.04",
        linewidth=2.5,
        edgecolor=color,
        facecolor=color + "25"
    )
    ax_dec.add_patch(rect)
    ax_dec.text(0.5, 0.50, action.upper(),
                ha="center", va="center",
                fontsize=15, fontweight="bold", color=color)
    ax_dec.text(0.5, 0.20, subtitle,
                ha="center", va="center",
                fontsize=7.5, color="#444444",
                linespacing=1.5, wrap=True)

out_path = REPO / args.out
out_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
print(f"\nSaved → {out_path}", flush=True)
