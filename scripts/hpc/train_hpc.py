"""TRIDENT HPC training — self-contained, no DataLoader multiprocessing.

Architecture: EfficientNet-B0 -> 3 heads (disease, quality, impetiginization)
              Multi-task loss: CE(disease) + BCE(impetig) + MSE(quality)
              Early stopping on val macro-F1; cosine LR annealing.

Usage (called by submit_train.sh):
    python scripts/hpc/train_hpc.py --arch single --seeds 42 1 2 --out_dir results/hpc_single
    python scripts/hpc/train_hpc.py --arch dual   --seeds 42     --out_dir results/hpc_dual
"""
import argparse, json, os, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from trident import config, data as D, metrics, model as M, calibrate
from trident.model import TridentLoss

# ── args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--arch",     default="single", choices=["single", "dual"])
parser.add_argument("--seeds",    nargs="+", type=int, default=[42])
parser.add_argument("--epochs",   type=int, default=60)
parser.add_argument("--patience", type=int, default=15)
parser.add_argument("--out_dir",  default="results/hpc_out")
args = parser.parse_args()

def log(msg):
    print(msg, flush=True)

DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = REPO / args.out_dir
OUT_DIR.mkdir(parents=True, exist_ok=True)
(REPO / "logs").mkdir(exist_ok=True)

log(f"Device: {DEVICE}  arch={args.arch}  seeds={args.seeds}")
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

# num_workers=0: runs data loading in the main process.
# Avoids the shared-memory deadlock that silently hangs SLURM jobs.
NW = 0


def make_dl(frame, train):
    ds = D.PassionDataset(frame, train=train)
    return DataLoader(ds, batch_size=32, shuffle=train, num_workers=NW,
                      drop_last=train, pin_memory=(DEVICE == "cuda"))


# ── training loop ─────────────────────────────────────────────────────────────
per_seed = {}

for seed in args.seeds:
    log(f"\n{'='*60}\nSeed {seed}\n{'='*60}")
    config.seed_everything(seed)

    net = M.build_model(args.arch, pretrained=True).to(DEVICE)
    log(f"Model: {sum(p.numel() for p in net.parameters())/1e6:.2f}M params")

    cw   = torch.tensor(D.class_weights(train_f),       dtype=torch.float32, device=DEVICE)
    pw   = torch.tensor([D.impetig_pos_weight(train_f)], dtype=torch.float32, device=DEVICE)
    crit = TridentLoss(cw, pw)
    opt  = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    train_dl = make_dl(train_f, train=True)
    val_dl   = make_dl(val_f,   train=False)

    ckpt = str(OUT_DIR / f"best_model_{args.arch}_seed{seed}.pt")
    best, bad, t0 = -1.0, 0, time.time()

    for ep in range(args.epochs):
        # ── train ──
        net.train()
        for xb, yb, ib, qb in train_dl:
            xb, yb, ib, qb = xb.to(DEVICE), yb.to(DEVICE), ib.to(DEVICE), qb.to(DEVICE)
            opt.zero_grad()
            crit(net(xb), yb, ib, qb).backward()
            opt.step()
        sched.step()

        # ── validate ──
        net.eval()
        preds, gts = [], []
        with torch.no_grad():
            for xb, yb, ib, qb in val_dl:
                dl_out, _, _ = net(xb.to(DEVICE))
                preds.append(dl_out.argmax(1).cpu().numpy())
                gts.append(yb.numpy())
        f1 = metrics.macro_f1(np.concatenate(gts), np.concatenate(preds))
        elapsed = (time.time() - t0) / 60
        log(f"  ep {ep+1:3d}/{args.epochs}  val_macroF1={f1:.4f}  t={elapsed:.1f}min")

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
            lg, _, _ = net(xb.to(DEVICE))
            LG.append(lg.cpu().numpy())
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
