"""Generates notebooks/05_kaggle_train.ipynb — drop-in for Kaggle GPU runs.
Run:  python notebooks/build_kaggle_notebook.py
"""
import json, os

def mkcell(kind, src):
    base = {"metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        base.update({"cell_type": "code", "execution_count": None, "outputs": []})
    else:
        base["cell_type"] = "markdown"
    return base

cells = []
def md(s):   cells.append(("md",   s))
def code(s): cells.append(("code", s))

# ── Title ────────────────────────────────────────────────────────────────────
md(r"""# TRIDENT — Kaggle Training Notebook (Phases 5–6)

*Uncertainty-source-aware selective triage for pigmented paediatric teledermatology (MIRASOL 2026)*

**Before running:**
1. This notebook needs **two datasets attached** (right panel → Add Data):
   - `YOUR_KAGGLE_USERNAME/passion` — the PASSION images & labels (private)
   - `YOUR_KAGGLE_USERNAME/trident-code` — the `src/trident` package (upload `trident_code.zip`)
2. Set **Accelerator → GPU T4 x2** (right panel).
3. Run all cells top-to-bottom. Full training takes ~3–5 hours on T4.

> ⚠️ This dataset contains sensitive paediatric medical images. Keep both datasets **private**.
> Delete from Kaggle once training is complete and results are downloaded.""")

# ── Cell 1: Install deps + path setup ────────────────────────────────────────
code(r"""# ── 1. Install dependencies & wire up the trident package ───────────────────
import subprocess, sys, os, glob
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "timm", "scikit-image", "albumentations", "opencv-python-headless"], check=False)

# Self-locate the `trident` package under /kaggle/input (robust to dataset nesting)
_hits = glob.glob("/kaggle/input/**/trident/__init__.py", recursive=True)
assert _hits, "trident package not found under /kaggle/input — check the trident-code dataset is attached"
_src = os.path.dirname(os.path.dirname(_hits[0]))   # parent of the package dir
sys.path.insert(0, _src)
print("trident package dir:", _src)

import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from trident import config, data, metrics, triage, calibrate
from trident import train as T, model as M

config.seed_everything()
DEVICE = config.get_device()
os.makedirs("/kaggle/working/results", exist_ok=True)
print("Device:", DEVICE)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))""")

# ── Cell 2: Verify data paths ─────────────────────────────────────────────────
code(r"""# ── 2. Locate PASSION data (auto-detected from /kaggle/input/) ──────────────
label_csv, split_csv, images_dir = config.resolve_paths()

# Fallback: scan manually if auto-detect misses
import glob
if label_csv is None:
    hits = glob.glob("/kaggle/input/**/label.csv", recursive=True)
    label_csv = hits[0] if hits else None
    images_dir = os.path.join(os.path.dirname(label_csv), "images") if label_csv else None
if split_csv is None:
    hits = glob.glob("/kaggle/input/**/PASSION_split.csv", recursive=True)
    split_csv = hits[0] if hits else None

print("label.csv  :", label_csv)
print("split.csv  :", split_csv)
print("images/    :", images_dir)
assert label_csv and split_csv and images_dir, "Data not found — check dataset is attached"
assert os.path.isdir(images_dir), f"images/ dir missing at {images_dir}" """)

# ── Cell 3: Load data + splits ────────────────────────────────────────────────
code(r"""# ── 3. Load labels, build image table, leakage-free splits ──────────────────
df     = data.load_labels(label_csv, split_csv)
img_df = data.build_image_table(df, images_dir)
sp     = data.make_splits(df)

train_f = data.frame_for(img_df, sp["train"])
val_f   = data.frame_for(img_df, sp["val"])
test_f  = data.frame_for(img_df, sp["test"])

print(f"Subjects  — train {len(sp['train'])} | val {len(sp['val'])} | test {len(sp['test'])}")
print(f"Images    — train {len(train_f)} | val {len(val_f)} | test {len(test_f)}")
print(f"Class weights: {[round(x,3) for x in data.class_weights(train_f)]}")
print(f"Impetig pos_weight: {data.impetig_pos_weight(train_f):.1f}")""")

# ── Cell 4: Train trunk (multi-seed, arch-selectable) ─────────────────────────
md(r"""## Phase 6 — Train the shared trunk (EfficientNet-B0 + 3 heads)

AdamW, cosine LR, early-stop on val macro-F1. **Multi-seed** for variance estimates, and
**arch-selectable**: `ARCH="single"` (all heads on deep feature) or `ARCH="dual"` (quality
head taps shallow features — the source-aware fix).

Run `ARCH="single"` with `SEEDS=[42,1,2]` in one session, then `ARCH="dual"` in another
(3 seeds × 50 epochs ≈ 6 h on T4, within the 12 h limit). The best-seed checkpoint is also
copied to `best_model.pt` for the eval notebook.""")

code(r"""# ── 4. Train trunk — multi-seed ──────────────────────────────────────────────
import shutil
ARCH  = "single"          # "single" | "dual"
SEEDS = [42, 1, 2]        # ≥3 seeds for mean ± std

runs = {}
for s in SEEDS:
    config.seed_everything(s)
    net = M.build_model(ARCH, pretrained=True).to(DEVICE)
    ckpt = f"/kaggle/working/results/best_model_{ARCH}_seed{s}.pt"
    net, best_f1 = T.train_model(
        net, train_f, val_f, DEVICE,
        epochs=50, bs=32, lr=1e-4, wd=1e-4,
        patience=10, num_workers=2, ckpt=ckpt, verbose=False,
    )
    vp    = T.predict(net, val_f, DEVICE, num_workers=2)
    vprob = calibrate.softmax_np(vp["logits"]); vpred = vprob.argmax(1)
    runs[s] = {"ckpt": ckpt, "best_val_f1": round(float(best_f1), 4),
               "val_macro_f1": round(float(metrics.macro_f1(vp["y"], vpred)), 4),
               "val_bal_acc":  round(float(metrics.bal_acc(vp["y"], vpred)), 4)}
    print(f"[{ARCH} seed {s}] best val macro-F1 {best_f1:.4f} | bal-acc {runs[s]['val_bal_acc']:.4f}")

f1s = np.array([r["val_macro_f1"] for r in runs.values()])
bas = np.array([r["val_bal_acc"]  for r in runs.values()])
print(f"\n[{ARCH}] val macro-F1: {f1s.mean():.4f} ± {f1s.std():.4f} | "
      f"bal-acc: {bas.mean():.4f} ± {bas.std():.4f}  (n={len(SEEDS)} seeds)")

# Keep best-seed model for downstream; mirror to canonical name for the eval notebook
best_seed = max(runs, key=lambda s: runs[s]["best_val_f1"])
CKPT = runs[best_seed]["ckpt"]
net = M.build_model(ARCH, pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(CKPT, map_location=DEVICE)); net.eval()
best_f1 = runs[best_seed]["best_val_f1"]
shutil.copy(CKPT, "/kaggle/working/results/best_model.pt")
print(f"Best seed {best_seed} → mirrored to best_model.pt")""")

# ── Cell 5: Triage head ────────────────────────────────────────────────────────
md(r"""## Phase 5 — Learnable triage head on oracle actions

Oracle labels are derived programmatically from ground truth + applied degradation severity
(QF-based target q = 1 - QF/100). The head is a small MLP over [z; u; q; p_imp] → {retake, treat, refer}.""")

code(r"""# ── 5. Oracle actions + triage head ──────────────────────────────────────────
HEAD_CKPT = "/kaggle/working/results/triage_head.pt"

# Teacher pass on train set (extract features + predictions)
tr = T.predict(net, train_f, DEVICE, num_workers=2, return_feat=True)
probs = calibrate.softmax_np(tr["logits"])

# Derive cost-optimal oracle action per image
oracle = triage.oracle_action(
    tr["y"], tr["impetig"], tr["q_true"],
    probs.argmax(1), probs.max(1)
)
print("Oracle action mix:", {config.ACTIONS[i]: int((oracle == i).sum()) for i in range(3)})

# Train the triage head
head = triage.build_triage_head(net.feat_dim).to(DEVICE)
tens = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
u = 1 - probs.max(1)

ds = torch.utils.data.TensorDataset(
    tens(tr["z"]), tens(u), tens(tr["q"]), tens(tr["p_imp"]), tens(oracle, torch.long)
)
dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
ce  = torch.nn.CrossEntropyLoss()

for ep in range(20):
    for z, u_, q_, pi_, y_ in dl:
        z, u_, q_, pi_, y_ = [t.to(DEVICE) for t in (z, u_, q_, pi_, y_)]
        opt.zero_grad()
        loss = ce(head(z, u_, q_, pi_), y_)
        loss.backward(); opt.step()
    if (ep + 1) % 5 == 0:
        print(f"  epoch {ep+1}/20  loss {loss.item():.4f}")

torch.save(head.state_dict(), HEAD_CKPT)
print(f"Triage head saved → {HEAD_CKPT}")""")

# ── Cell 6: T6 preview ────────────────────────────────────────────────────────
md(r"""## T6 preview — cost rule vs learned head

Lower mean clinical cost = winner. If the learned head does not beat the rule,
**the cost rule is the reported method** (paper still stands).""")

code(r"""# ── 6. T6: cost rule vs learned triage head on val set ───────────────────────
vp     = T.predict(net, val_f, DEVICE, num_workers=2, return_feat=True)
vprobs = calibrate.softmax_np(vp["logits"])
pred   = vprobs.argmax(1)

rule_act = triage.cost_rule(vprobs, vp["q"], vp["p_imp"])
with torch.no_grad():
    head_act = head(
        tens(vp["z"]).to(DEVICE),
        tens(1 - vprobs.max(1)).to(DEVICE),
        tens(vp["q"]).to(DEVICE),
        tens(vp["p_imp"]).to(DEVICE),
    ).argmax(1).cpu().numpy()

c_rule = triage.total_cost(rule_act, vp["y"], pred, vp["impetig"])
c_head = triage.total_cost(head_act, vp["y"], pred, vp["impetig"])
winner = "learned head ✅" if c_head < c_rule else "cost rule ✅"

print(f"Mean clinical cost — cost rule: {c_rule:.4f} | learned head: {c_head:.4f}")
print(f"T6 winner: {winner}")

# Action distribution comparison
for label, acts in [("cost rule", rule_act), ("learned head", head_act)]:
    mix = {config.ACTIONS[i]: int((acts == i).sum()) for i in range(3)}
    print(f"  {label}: {mix}")""")

# ── Cell 7: Quick disease metrics ─────────────────────────────────────────────
code(r"""# ── 7. Quick val disease metrics (sanity check vs PASSION baseline ~0.70) ───
val_preds = vprobs.argmax(1)
f1  = metrics.macro_f1(vp["y"], val_preds)
bac = metrics.bal_acc(vp["y"], val_preds)
print(f"Val macro-F1: {f1:.4f}  |  balanced acc: {bac:.4f}")
print("(PASSION ResNet-50 baseline: macro-F1 ≈ 0.70 — aim to match or beat)")""")

# ── Cell 8: Save all outputs ───────────────────────────────────────────────────
code(r"""# ── 8. Save summary JSON (download from /kaggle/working/results/) ────────────
import json as _json
summary = {
    "arch": ARCH,
    "seeds": SEEDS,
    "per_seed": runs,
    "val_macro_f1_mean": round(float(f1s.mean()), 4),
    "val_macro_f1_std":  round(float(f1s.std()), 4),
    "val_bal_acc_mean":  round(float(bas.mean()), 4),
    "val_bal_acc_std":   round(float(bas.std()), 4),
    "best_seed": int(best_seed),
    "best_val_macro_f1": round(best_f1, 4),
    "t6_cost_rule": round(float(c_rule), 4),
    "t6_learned_head": round(float(c_head), 4),
    "t6_winner": "learned_head" if c_head < c_rule else "cost_rule",
    "val_macro_f1": round(float(f1), 4),
    "val_balanced_acc": round(float(bac), 4),
}
with open("/kaggle/working/results/train_summary.json", "w") as fh:
    _json.dump(summary, fh, indent=2)

print("All outputs in /kaggle/working/results/:")
for fn in os.listdir("/kaggle/working/results"):
    path = f"/kaggle/working/results/{fn}"
    print(f"  {fn}  ({os.path.getsize(path)/1e6:.1f} MB)")
print("\nDone! Download the results/ folder before the session ends.")""")

md(r"""## Next steps

1. **Download** `/kaggle/working/results/` (top-right → Output → Download).
   Copy `best_model.pt`, `triage_head.pt`, and `train_summary.json` into your local `results/` folder.
2. Run **`03_calibrate_eval.ipynb`** locally (or in a second Kaggle notebook) for full metric tables.
3. Run **`04_export_tflite.ipynb`** for the INT8 on-device model.""")

# ── Write notebook ────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
nb = {
    "cells": [mkcell(k, s) for k, s in cells],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
out = os.path.join(HERE, "05_kaggle_train.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"wrote {out} — {len(cells)} cells")
