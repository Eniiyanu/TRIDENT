"""TRIDENT HPC training — robust, fast, multi-worker, with live per-batch progress.

Robustness improvements over v1:
  - Label smoothing ε=0.1 on the disease CE head — reduces overconfidence and
    the val→test generalisation gap.
  - 1.5× impetig pos_weight boost — pushes the safety head toward higher recall
    on the minority positive class (20% prevalence).
  - RandomErasing p=0.25 in augmentation — forces the backbone to use global
    context rather than local texture shortcuts; empirically reduces val/test gap
    on medical benchmarks.
  - Stronger ColorJitter (0.3 vs 0.2) — more photometric diversity.
  - epochs=80, patience=20 — lets the model properly converge.

Speed (same as v2):
  - cv2.setNumThreads(0) + worker_init_fn  -> OpenCV fork-deadlock fix, enables num_workers>0
  - AMP + cudnn.benchmark                   -> ~2× throughput on the A100
  - per-batch heartbeat logging             -> never guess "hung" vs "slow"

Usage (called by submit_train.sh):
    python scripts/hpc/train_hpc.py --arch single --seeds 42 1 2 --out_dir results/hpc_single
"""
import argparse, json, os, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HUGGINGFACE_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import cv2
cv2.setNumThreads(0)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from trident import config, data as D, metrics, model as M, calibrate
from trident.model import TridentLoss

# ── args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--arch",             default="single", choices=["single", "dual"])
parser.add_argument("--seeds",            nargs="+", type=int, default=[42, 1, 2])
parser.add_argument("--epochs",           type=int,   default=80)
parser.add_argument("--patience",         type=int,   default=20)
parser.add_argument("--label_smoothing",  type=float, default=0.1)
parser.add_argument("--imp_pw_boost",     type=float, default=1.5,
                    help="Multiply data-derived impetig pos_weight by this factor")
parser.add_argument("--focal_gamma",      type=float, default=0.0,
                    help=">0 uses binary focal loss for the impetig head (e.g. 2.0)")
parser.add_argument("--focal_alpha",      type=float, default=0.75,
                    help="Focal loss alpha (positive-class weight, default 0.75)")
parser.add_argument("--w_imp",            type=float, default=1.0,
                    help="Loss weight for the impetig head; 0.0 disables its gradient (single-task baseline)")
parser.add_argument("--w_q",              type=float, default=1.0,
                    help="Loss weight for the quality head; 0.0 disables its gradient (single-task baseline)")
parser.add_argument("--quality_corruption", default="jpeg", choices=["jpeg", "retake", "mixed"],
                    help="Corruption family supervising the quality head: 'jpeg' (original, "
                         "WhatsApp recompression), 'retake' (blur/exposure -- failures an actual "
                         "retake can fix), or 'mixed' (both, drawn per-sample)")
parser.add_argument("--workers",          type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", 6)))
parser.add_argument("--out_dir",          default="results/hpc_out")
args = parser.parse_args()

def log(msg): print(msg, flush=True)

DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = REPO / args.out_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)
(REPO / "logs").mkdir(exist_ok=True)

torch.backends.cudnn.benchmark = True
USE_AMP = (DEVICE == "cuda")

log(f"Device: {DEVICE}  arch={args.arch}  seeds={args.seeds}  workers={args.workers}  amp={USE_AMP}")
log(f"label_smoothing={args.label_smoothing}  imp_pw_boost={args.imp_pw_boost}  "
    f"focal_gamma={args.focal_gamma}  focal_alpha={args.focal_alpha}  "
    f"epochs={args.epochs}  patience={args.patience}  "
    f"quality_corruption={args.quality_corruption}")
if DEVICE == "cuda":
    log(f"GPU: {torch.cuda.get_device_name(0)}  "
        f"mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

# ── data paths ────────────────────────────────────────────────────────────────
label_csv  = os.environ.get("PASSION_LABEL_CSV",
             str(REPO / "PASSION_MICCAI_2024" / "label.csv"))
split_csv  = os.environ.get("PASSION_SPLIT_CSV",
             str(REPO / "PASSION_project" / "MICCAI_2024" / "PASSION_split.csv"))
images_dir = os.environ.get("PASSION_IMAGES_DIR",
             str(REPO / "PASSION_MICCAI_2024" / "images"))

log(f"label: {label_csv}  exists={Path(label_csv).exists()}")
log(f"split: {split_csv}  exists={Path(split_csv).exists()}")
log(f"imgs:  {images_dir} exists={Path(images_dir).exists()}")

df      = D.load_labels(label_csv, split_csv)
img_df  = D.build_image_table(df, images_dir)
sp      = D.make_splits(df)
train_f = D.frame_for(img_df, sp["train"])
val_f   = D.frame_for(img_df, sp["val"])
test_f  = D.frame_for(img_df, sp["test"])
log(f"train {len(train_f)} | val {len(val_f)} | test {len(test_f)} images")


def _worker_init(_):
    cv2.setNumThreads(0)


def make_dl(frame, train):
    ds = D.PassionDataset(frame, train=train, quality_corruption=args.quality_corruption)
    nw = args.workers
    return DataLoader(
        ds, batch_size=32, shuffle=train, num_workers=nw,
        drop_last=train, pin_memory=(DEVICE == "cuda"),
        persistent_workers=(nw > 0), prefetch_factor=(4 if nw > 0 else None),
        worker_init_fn=_worker_init,
    )


def build_net():
    bw = os.environ.get("BACKBONE_WEIGHTS", "")
    if bw and Path(bw).exists():
        net = M.build_model(args.arch, pretrained=False).to(DEVICE)
        net.backbone.load_state_dict(torch.load(bw, map_location=DEVICE))
        log(f"Backbone loaded (offline) from {bw}")
    else:
        net = M.build_model(args.arch, pretrained=True).to(DEVICE)
        log("Backbone loaded (timm pretrained=True)")
    return net


# ── training loop ─────────────────────────────────────────────────────────────
per_seed = {}

for seed in args.seeds:
    log(f"\n{'='*60}\nSeed {seed}\n{'='*60}")
    config.seed_everything(seed)

    net = build_net()
    log(f"Model: {sum(p.numel() for p in net.parameters())/1e6:.2f}M params")

    cw  = torch.tensor(D.class_weights(train_f), dtype=torch.float32, device=DEVICE)
    pw  = torch.tensor([D.impetig_pos_weight(train_f) * args.imp_pw_boost],
                       dtype=torch.float32, device=DEVICE)
    crit = TridentLoss(cw, pw, label_smoothing=args.label_smoothing,
                       focal_gamma=args.focal_gamma, focal_alpha=args.focal_alpha,
                       w_imp=args.w_imp, w_q=args.w_q)
    log(f"impetig pos_weight = {pw.item():.2f}  label_smoothing = {args.label_smoothing}  "
        f"focal_gamma = {args.focal_gamma}  w_imp = {args.w_imp}  w_q = {args.w_q}")

    opt   = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    train_dl = make_dl(train_f, train=True)
    val_dl   = make_dl(val_f,   train=False)
    n_batches = len(train_dl)
    log(f"train batches/epoch = {n_batches}")

    ckpt = str(OUT_DIR / f"best_model_{args.arch}_seed{seed}.pt")
    best, bad, t0 = -1.0, 0, time.time()

    for ep in range(args.epochs):
        net.train()
        ep_t = time.time()
        for bi, (xb, yb, ib, qb) in enumerate(train_dl):
            xb, yb, ib, qb = (xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True),
                              ib.to(DEVICE, non_blocking=True), qb.to(DEVICE, non_blocking=True))
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                loss = crit(net(xb), yb, ib, qb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if bi == 0 or (bi + 1) % 20 == 0:
                rate = (bi + 1) / (time.time() - ep_t)
                log(f"  ep {ep+1:3d} batch {bi+1:3d}/{n_batches}  "
                    f"loss={loss.item():.3f}  {rate:.1f} batch/s")
        sched.step()

        net.eval()
        preds, gts = [], []
        with torch.no_grad():
            for xb, yb, ib, qb in val_dl:
                with torch.cuda.amp.autocast(enabled=USE_AMP):
                    dl_out, _, _ = net(xb.to(DEVICE, non_blocking=True))
                preds.append(dl_out.argmax(1).cpu().numpy())
                gts.append(yb.numpy())
        f1 = metrics.macro_f1(np.concatenate(gts), np.concatenate(preds))
        elapsed = (time.time() - t0) / 60
        log(f"  ep {ep+1:3d}/{args.epochs}  val_macroF1={f1:.4f}  "
            f"ep_time={(time.time()-ep_t):.0f}s  total={elapsed:.1f}min")

        if f1 > best:
            best, bad = f1, 0
            torch.save(net.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                log(f"  early stop @ epoch {ep+1}")
                break

    # ── calibrate ──
    net.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    net.eval()
    LG, Y = [], []
    with torch.no_grad():
        for xb, yb, ib, qb in val_dl:
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                lg, _, _ = net(xb.to(DEVICE, non_blocking=True))
            LG.append(lg.float().cpu().numpy())
            Y.append(yb.numpy())
    T_temp, scale = calibrate.fit_temperature(np.concatenate(LG), np.concatenate(Y))
    vprob = scale(np.concatenate(LG))
    vpred = vprob.argmax(1)

    per_seed[str(seed)] = {
        "ckpt":         ckpt,
        "val_macro_f1": round(best, 4),
        "val_bal_acc":  round(metrics.bal_acc(np.concatenate(Y), vpred), 4),
        "temperature":  round(float(T_temp), 4),
        "elapsed_min":  round((time.time() - t0) / 60, 1),
    }
    log(f"Seed {seed} done: macro-F1={best:.4f}  T={T_temp:.3f}")

# ── summary ───────────────────────────────────────────────────────────────────
f1s    = [per_seed[str(s)]["val_macro_f1"] for s in args.seeds]
best_s = args.seeds[int(np.argmax(f1s))]
summary = {
    "arch":              args.arch,
    "seeds":             args.seeds,
    "label_smoothing":   args.label_smoothing,
    "imp_pw_boost":      args.imp_pw_boost,
    "focal_gamma":       args.focal_gamma,
    "focal_alpha":       args.focal_alpha,
    "w_imp":             args.w_imp,
    "w_q":               args.w_q,
    "quality_corruption": args.quality_corruption,
    "per_seed":          per_seed,
    "val_macro_f1_mean": round(float(np.mean(f1s)), 4),
    "val_macro_f1_std":  round(float(np.std(f1s)),  4),
    "best_seed":         best_s,
    "best_val_macro_f1": per_seed[str(best_s)]["val_macro_f1"],
}
summary_path = OUT_DIR / "train_summary.json"
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
log(f"\nSaved {summary_path}")
log(json.dumps(summary, indent=2))
