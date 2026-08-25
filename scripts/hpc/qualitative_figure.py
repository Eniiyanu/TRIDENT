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
def load_img(idx, qf=100, size=220):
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


# ── figure (4-column horizontal: image + metrics card) ───────────────────────
ACTION_COLOR = {"retake": "#D4740A", "treat": "#1A7A1A", "refer": "#C01515"}
SCENARIOS = [
    ("retake",   "(a)", "retake",  "Quality failure"),
    ("treat",    "(b)", "treat",   "Confident & safe"),
    ("refer_ep", "(c)", "refer",   "Epistemic doubt"),
    ("refer_sg", "(d)", "refer",   "Safety gate"),
]
# Which metric determines each routing outcome
DECISIVE = {"retake": "q", "treat": "u", "refer_ep": "u", "refer_sg": "p"}

fig = plt.figure(figsize=(10, 5.5), facecolor="white")
gs = fig.add_gridspec(2, 4,
                      height_ratios=[1.0, 0.52],
                      hspace=0.07, wspace=0.09,
                      left=0.01, right=0.99, top=0.97, bottom=0.02)

for ci, (key, lbl, action, reason) in enumerate(SCENARIOS):
    idx, probs, q_hat, p_imp, u, qf = chosen[key]
    color = ACTION_COLOR[action]
    pred_cls = int(probs.argmax())
    conf = float(probs.max())
    gt_cls = int(Y_test[idx])
    correct = "✓" if pred_cls == gt_cls else "✗"
    dcol = "#1A7A1A" if pred_cls == gt_cls else "#C01515"
    decisive = DECISIVE[key]

    # ── row 0: image with colored border ────────────────────────────────────
    ax_img = fig.add_subplot(gs[0, ci])
    img = load_img(idx, qf=qf, size=260)
    ax_img.imshow(img)
    ax_img.set_xticks([]); ax_img.set_yticks([])
    ax_img.text(0.04, 0.96, lbl, transform=ax_img.transAxes,
                fontsize=12, fontweight="bold", va="top", ha="left", color="white",
                bbox=dict(facecolor=color, edgecolor="none", pad=2,
                          boxstyle="round,pad=0.25"))
    qf_str = f"QF={qf}" if qf < 100 else "clean"
    ax_img.text(0.97, 0.03, qf_str, transform=ax_img.transAxes,
                fontsize=8, va="bottom", ha="right", color="white",
                bbox=dict(facecolor="#000000", alpha=0.55, edgecolor="none", pad=1,
                          boxstyle="round,pad=0.2"))
    for sp in ax_img.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(3.5)

    # ── row 1: metrics card ──────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, ci])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("#F6F6F6")
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(2)
    ax.add_patch(mpatches.Rectangle((0, 0), 0.04, 1.0,
                                    facecolor=color, edgecolor="none"))

    # Action header
    ax.text(0.09, 0.85, action.upper(), ha="left", va="center",
            fontsize=12, fontweight="bold", color=color)
    ax.text(0.09, 0.69, reason, ha="left", va="center",
            fontsize=7.5, color="#666666")
    ax.plot([0.07, 1.0], [0.59, 0.59], color="#CCCCCC", lw=0.8)

    # Three metrics — decisive one highlighted in action color
    for (mkey, mname, mval, mtau), y in zip(
        [("u", r"$u$",                    u,     TAU_U),
         ("q", r"$\hat{q}$",              q_hat, TAU_Q),
         ("p", r"$\hat{p}_\mathrm{imp}$", p_imp, TAU_IMP)],
        [0.46, 0.31, 0.16]
    ):
        is_dec = (mkey == decisive)
        mc = ("#1A7A1A" if action == "treat" else color) if is_dec else "#555555"
        fw = "bold" if is_dec else "normal"
        ax.text(0.09, y, mname, ha="left", va="center",
                fontsize=9, color=mc, fontweight=fw)
        ax.text(0.50, y, f"{mval:.2f}", ha="center", va="center",
                fontsize=9, color=mc, fontweight=fw)
        ax.text(0.98, y, f"τ={mtau}", ha="right", va="center",
                fontsize=7, color=(mc if is_dec else "#BBBBBB"), style="italic")

    ax.plot([0.07, 1.0], [0.07, 0.07], color="#CCCCCC", lw=0.8)
    ax.text(0.53, 0.03, f"{CLASS_NAMES[pred_cls]} · {conf:.0%} · {correct}",
            ha="center", va="bottom", fontsize=8, color=dcol, fontweight="bold")

out_path = REPO / args.out
out_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
print(f"\nSaved → {out_path}", flush=True)
