"""Fitzpatrick17k quality-head generalization probe.

Downloads the CSV, downloads a random sample of images (~500), applies WhatsApp
degradation at QF in {30,50,70,100}, runs the TRIDENT quality head, and shows
that q-hat tracks QF on a completely out-of-distribution dataset.

This proves the quality head learned 'unreadability', not PASSION-specific artefacts.

Run AFTER downloading (see instructions below):
    python scripts/fitzpatrick17k_quality_probe.py

=============================================================================
 DOWNLOAD INSTRUCTIONS (do this first, one-time)
=============================================================================
 1. Open: https://github.com/mattgroh/fitzpatrick17k
    (no login required — it is a public dataset for research)

 2. Download the image label CSV directly:
    https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k/data/fitzpatrick17k.csv
    Save it to:  MICCAI/fitzpatrick17k/fitzpatrick17k.csv

 3. The CSV contains an 'url' column with direct image links.
    Run this one-liner to download the first 600 images (takes ~5 min on broadband):

    python -c "
    import os, urllib.request, pandas as pd
    from pathlib import Path
    csv = Path('fitzpatrick17k/fitzpatrick17k.csv')
    df  = pd.read_csv(csv).dropna(subset=['url']).head(600)
    out = Path('fitzpatrick17k/images'); out.mkdir(parents=True, exist_ok=True)
    for i, (_, r) in enumerate(df.iterrows()):
        fn = out / (r['md5hash'] + '.jpg')
        if fn.exists(): continue
        try:
            urllib.request.urlretrieve(r['url'], fn)
        except Exception as e:
            print(f'  skip {r[\"url\"]}: {e}')
        if i % 50 == 0: print(f'  {i}/{len(df)}')
    print('done')
    "

 Note: only ~400-500 images may succeed (some URLs have since 404'd). That is fine.
=============================================================================
"""
import sys, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

F17K_DIR    = REPO / "fitzpatrick17k"
F17K_CSV    = F17K_DIR / "fitzpatrick17k.csv"
F17K_IMAGES = F17K_DIR / "images"

if not F17K_CSV.exists():
    raise FileNotFoundError(
        f"\nCSV not found at {F17K_CSV}\n"
        "Follow the DOWNLOAD INSTRUCTIONS at the top of this file first."
    )

import numpy as np
import pandas as pd
import torch
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trident import config, calibrate, degrade
from trident import train as T, model as M

config.seed_everything()
DEVICE = "cpu"

ckpt = REPO / "results" / "best_model.pt"

# ── load model & calibration scale ───────────────────────────────────────────
from trident import data as D

label_csv  = str(REPO / "PASSION_MICCAI_2024" / "label.csv")
split_csv  = str(REPO / "PASSION_project"     / "MICCAI_2024" / "PASSION_split.csv")
images_dir = str(REPO / "PASSION_MICCAI_2024" / "images")

df_p   = D.load_labels(label_csv, split_csv)
img_df = D.build_image_table(df_p, images_dir)
sp     = D.make_splits(df_p)
val_f  = D.frame_for(img_df, sp["val"])

net = M.build_model("single", pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(ckpt, map_location=DEVICE))
net.eval()

vp     = T.predict(net, val_f, DEVICE, num_workers=0)
_, scale = calibrate.fit_temperature(vp["logits"], vp["y"])
print("TRIDENT model loaded and calibrated.")

# ── load Fitzpatrick17k images ────────────────────────────────────────────────
df17 = pd.read_csv(F17K_CSV)
img_paths = sorted(F17K_IMAGES.glob("*.jpg"))
print(f"Found {len(img_paths)} Fitzpatrick17k images.")
if len(img_paths) < 10:
    raise RuntimeError("Too few images found — run the download step first.")

import torchvision.transforms as Tv
from PIL import Image

IMG_SIZE = config.IMG_SIZE
norm = Tv.Compose([
    Tv.Resize(int(IMG_SIZE * 1.14)),
    Tv.CenterCrop(IMG_SIZE),
    Tv.ToTensor(),
    Tv.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
])

QF_PROBE = [30, 50, 70, 100]
results = {qf: [] for qf in QF_PROBE}

net.eval()
for path in img_paths:
    bgr = cv2.imread(str(path))
    if bgr is None:
        continue
    for qf in QF_PROBE:
        if qf < 100:
            deg = degrade.simulate_whatsapp(bgr, qf, 1.0)
        else:
            deg = bgr
        rgb  = cv2.cvtColor(cv2.resize(deg, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
        img  = Image.fromarray(rgb)
        x    = norm(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            _, qp, _ = net(x)
        q_hat = float(torch.sigmoid(qp).item())
        results[qf].append(q_hat)

print("\nQF  |  mean q-hat  |  std")
print("-" * 30)
for qf in QF_PROBE:
    arr = np.array(results[qf])
    print(f" {qf:3d} |   {arr.mean():.4f}    |  {arr.std():.4f}   (n={len(arr)})")

# ── plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
fig.patch.set_facecolor("white")

positions = list(range(len(QF_PROBE)))
vp_data   = [np.array(results[qf]) for qf in QF_PROBE]

vp_plot = ax.violinplot(vp_data, positions=positions, widths=0.6,
                         showmedians=True, showextrema=False)
for body in vp_plot["bodies"]:
    body.set_facecolor("#2196F3")
    body.set_alpha(0.6)
vp_plot["cmedians"].set_color("#0d47a1")
vp_plot["cmedians"].set_linewidth(2)

means = [np.mean(np.array(results[qf])) for qf in QF_PROBE]
ax.plot(positions, means, "o-", color="#0d47a1", ms=7, lw=2, label="mean $\\hat{q}$")

ax.set_xticks(positions)
ax.set_xticklabels([str(qf) for qf in QF_PROBE])
ax.set_xlabel("Applied QF (WhatsApp simulation)")
ax.set_ylabel("Quality head output $\\hat{q}$ (higher = worse)")
ax.set_title("Quality head generalization: Fitzpatrick17k (out-of-distribution)")
ax.legend()
ax.set_facecolor("#f9f9f9")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()

out_fig = REPO / "paper" / "figs" / "f17k_quality_probe.png"
out_fig.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_fig, dpi=300, bbox_inches="tight")
print(f"\nFigure saved: {out_fig}")

out = {qf: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
       for qf, v in results.items()}
json_path = REPO / "results" / "f17k_quality_probe.json"
with open(json_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"Data saved: {json_path}")
