"""Generates 01_data_degradation_pipeline.ipynb from cell sources.
Run:  python notebooks/build_notebook.py
Keeping the sources in a .py builder avoids hand-escaping notebook JSON."""
import json, os

cells = []  # list of (kind, source) tuples; kind in {"md","code"}
def md(s):   cells.append(("md", s))
def code(s): cells.append(("code", s))

# ----------------------------------------------------------------------------- M1
md(r'''# TRIDENT — Notebook 01: Data, Acquisition Audit & Degradation Pipeline

*Uncertainty-source-aware selective triage for pigmented paediatric teledermatology (MIRASOL 2026).*
Pairs with [`docs/project_plan.md`](../docs/project_plan.md) (Phases 0–3) and [`docs/methodology.md`](../docs/methodology.md).

**What this notebook delivers (all CPU-friendly — no GPU needed):**
1. Loads PASSION with the **official `PASSION_split.csv`** and correct label encoding (Phase 0/1).
2. Verifies dataset integrity and reproduces the survey (Phase 1).
3. **Audits real acquisition** — resolution / file-size / JPEG-quant distribution, and confirms EXIF is stripped (Phase 1, the grounding for degradation).
4. Builds the **WhatsApp degradation suite** + `1−SSIM` quality target + retake + held-out degradations (Phase 2).
5. Builds **leakage-free splits** (official TRAIN/TEST + val slice + leave-one-country-out) (Phase 1).
6. A PyTorch `Dataset`/`DataLoader`, the **EfficientNet-B0 + 3-head model**, and a **CPU smoke-train** to prove the pipeline end-to-end (Phase 3).

> ### ⚖️ Data governance — read before running anywhere
> PASSION is **access-controlled paediatric** data under a licence that **prohibits re-identification** and says **only the project website link may be shared, not the data**. Practical rules:
> - **Do not upload the images/`label.csv` to Kaggle, Colab, Google Drive, or any public cloud.** That is redistribution of sensitive children's medical data and conflicts with the licence.
> - Train **locally** (if you get a GPU) or on the **MIRASOL / Digital Research Alliance of Canada** compute grant (a sanctioned, access-controlled HPC environment — the intended path for exactly this situation). Apply early; it is deadline-sensitive.
> - We release **code + the degradation suite + configs**, never images.

**How to run:** the next cell auto-detects whether you are local, on Kaggle, or elsewhere, installs only missing packages, and picks the device.''')

# ----------------------------------------------------------------------------- C1
code(r'''# --- Setup: install only what's missing, import, seed, pick device -----------
import sys, subprocess, importlib.util as iu

def _ensure(pkgs):
    missing = [pip for pip, mod in pkgs if iu.find_spec(mod) is None]
    if missing:
        print("installing:", missing)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)

_ensure([("torch","torch"), ("torchvision","torchvision"), ("timm","timm"),
         ("opencv-python-headless","cv2"), ("scikit-image","skimage"),
         ("pillow","PIL"), ("matplotlib","matplotlib")])

import os, re, glob, random, warnings, math
import numpy as np, pandas as pd
import torch, torch.nn as nn
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| device:", DEVICE,
      "| cuda:", torch.cuda.get_device_name(0) if DEVICE=="cuda" else "—")''')

# ----------------------------------------------------------------------------- C2
code(r'''# --- Resolve data paths (local / Kaggle / generic) --------------------------
from pathlib import Path

def find_first(patterns):
    for p in patterns:
        hits = sorted(glob.glob(p, recursive=True))
        if hits:
            return hits[0]
    return None

LABEL_CSV = find_first([
    "./PASSION_MICCAI_2024/label.csv",   # local
    "/kaggle/input/**/label.csv",                                   # kaggle
    "./**/label.csv",                                               # cwd
])
SPLIT_CSV = find_first([
    "./PASSION_project/MICCAI_2024/PASSION_split.csv",
    "/kaggle/input/**/PASSION_split.csv",
    "./**/PASSION_split.csv",
])
assert LABEL_CSV, "Could not find label.csv — set LABEL_CSV manually."
assert SPLIT_CSV, "Could not find PASSION_split.csv (ships in PASSION_project/MICCAI_2024)."
IMAGES_DIR = Path(LABEL_CSV).parent / "images"
assert IMAGES_DIR.exists(), f"images/ not found next to {LABEL_CSV}"

CLASS_NAMES = ["Eczema", "Fungal", "Scabies", "Others"]   # 4 classes (no 'background')
CLS2IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
QF_SWEEP = [100, 90, 80, 70, 60, 50, 40, 30]              # JPEG quality factors
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406); IMAGENET_STD = (0.229, 0.224, 0.225)

print("label.csv :", LABEL_CSV)
print("split.csv :", SPLIT_CSV)
print("images dir:", IMAGES_DIR)''')

# ----------------------------------------------------------------------------- M2
md(r'''## 1. Labels + official split + encoding  *(Phase 0/1)*

`label.csv` is **per-subject**: `subject_id, country, age, sex, fitzpatrick, body_loc, impetig, conditions_PASSION`.
`PASSION_split.csv` is the **official patient-level** `subject_id → {TRAIN, TEST}`. We merge on `subject_id`, encode the 4 classes, and cast the impetiginization flag to int.''')

# ----------------------------------------------------------------------------- C3
code(r'''labels = pd.read_csv(LABEL_CSV)
split  = pd.read_csv(SPLIT_CSV)                       # columns: subject_id, Split
df = labels.merge(split, on="subject_id", how="left")

df["disease_idx"] = df["conditions_PASSION"].map(CLS2IDX)
df["impetig_int"] = df["impetig"].fillna(0).astype(int)

# --- sanity: every condition mapped, every subject has a split --------------
unmapped = df["disease_idx"].isna().sum()
nosplit  = df["Split"].isna().sum()
print(f"subjects: {len(df)} | unmapped conditions: {unmapped} | missing split: {nosplit}")
assert unmapped == 0, f"Unmapped conditions: {df.loc[df.disease_idx.isna(),'conditions_PASSION'].unique()}"
print("split counts:\n", df["Split"].value_counts())
df.head()''')

# ----------------------------------------------------------------------------- M3
md(r'''## 2. Integrity — image ↔ label join  *(Phase 1)*

Filenames are `SUBJECTID_N.jpg`; strip `_N.jpg` to recover `subject_id`. We confirm **0 orphan images** and **0 subjects without images**, and record images-per-subject (so we can report image- **and** subject-level metrics later).''')

# ----------------------------------------------------------------------------- C4
code(r'''paths = sorted(glob.glob(str(IMAGES_DIR / "*.jpg")))
def sid_from_path(p):
    m = re.match(r"(.+)_\d+\.jpg$", os.path.basename(p))
    return m.group(1) if m else None

img_df = pd.DataFrame({"path": paths})
img_df["subject_id"] = img_df["path"].map(sid_from_path)
img_df = img_df.merge(df, on="subject_id", how="left")

orphans = img_df["disease_idx"].isna().sum()
subj_with_img = img_df["subject_id"].nunique()
subj_no_img = set(df["subject_id"]) - set(img_df["subject_id"])
print(f"images: {len(img_df)} | subjects w/ images: {subj_with_img} | "
      f"orphan images: {orphans} | subjects w/o images: {len(subj_no_img)}")
assert orphans == 0 and len(subj_no_img) == 0, "Join is not clean — investigate."

per_subj = img_df.groupby("subject_id").size()
print(f"images/subject — min {per_subj.min()}, median {per_subj.median():.0f}, max {per_subj.max()}")''')

# ----------------------------------------------------------------------------- M4
md(r'''## 3. EDA — distributions + the two caveats  *(Phase 1)*

Watch for the two design-affecting facts from the survey:
- **Tanzania ≈ 23 subjects** → a LOCO *test* fold on Tanzania is too small (handled in §6).
- **One subject is Fitzpatrick I** (rest III–VI) → don't let it form a lone equity bin.''')

# ----------------------------------------------------------------------------- C5
code(r'''fig, ax = plt.subplots(2, 2, figsize=(11, 7))
df["conditions_PASSION"].value_counts().reindex(CLASS_NAMES).plot.bar(ax=ax[0,0], title="Disease class (subjects)", color="#4C72B0")
df["impetig_int"].value_counts().sort_index().plot.bar(ax=ax[0,1], title="Impetiginization (0=no,1=yes)", color="#C44E52")
df["country"].value_counts().plot.bar(ax=ax[1,0], title="Country (subjects)", color="#55A868")
df["fitzpatrick"].value_counts().sort_index().plot.bar(ax=ax[1,1], title="Fitzpatrick type (subjects)", color="#8172B3")
for a in ax.ravel(): a.set_xlabel(""); a.tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.show()

print("impetig positive rate: {:.1%}".format(df["impetig_int"].mean()))
print("country counts:\n", df["country"].value_counts())
small = df["country"].value_counts()
print("\n⚠ small LOCO folds (<50 subjects):", list(small[small < 50].index))
print("⚠ Fitzpatrick I subjects:", int((df["fitzpatrick"] == 1).sum()))''')

# ----------------------------------------------------------------------------- M5
md(r'''## 4. Acquisition audit — grounding degradation in reality  *(Phase 1, replaces EXIF-grounding)*

The rebuttal said EXIF was present for 72.6% of the *internal* images. The **released** set has EXIF **stripped** for anonymisation — we confirm that here. What *does* survive is the **resolution distribution** (and JPEG quantisation tables), which we use to:
- justify our `resize_factor` choices from the **real** size range, and
- show the dataset already contains **genuinely low-resolution images** (real low-quality cases that motivate the *retake* action — not only simulated ones).''')

# ----------------------------------------------------------------------------- C6
code(r'''from PIL import Image
SCAN_N = 800   # set to len(paths) for a full audit (PIL .size/.quantization are lazy → cheap)
scan = random.sample(paths, min(SCAN_N, len(paths)))

exif_present = 0; widths=[]; heights=[]; mps=[]; kb=[]; qmeans=[]
for p in scan:
    try:
        im = Image.open(p)
        w, h = im.size; widths.append(w); heights.append(h); mps.append(w*h/1e6)
        kb.append(os.path.getsize(p)/1024.0)
        if im._getexif(): exif_present += 1
        qt = getattr(im, "quantization", None)
        if qt and 0 in qt: qmeans.append(np.mean(qt[0]))   # lower mean ⇒ higher quality
    except Exception:
        pass

n = len(scan); mps = np.array(mps)
print(f"scanned {n} images")
print(f"EXIF present: {exif_present} ({exif_present/n:.0%})  ← expect ~0% (anonymised)")
print(f"width(px) : min {min(widths)}  median {int(np.median(widths))}  max {max(widths)}")
print(f"megapixels: min {mps.min():.2f}  median {np.median(mps):.2f}  max {mps.max():.2f}")
print(f"tiny images <0.1 MP: {(mps < 0.1).sum()} ({(mps<0.1).mean():.1%})  ← real low-quality cases")
print(f"filesize(KB): min {min(kb):.0f}  median {np.median(kb):.0f}  max {max(kb):.0f}")
if qmeans: print(f"luma-quant mean: median {np.median(qmeans):.1f} (lower ⇒ higher stored quality)")

plt.figure(figsize=(6,3))
plt.hist(np.clip(mps, 0, 20), bins=40, color="#4C72B0"); plt.axvline(np.median(mps), color="k", ls="--")
plt.title("Real resolution (megapixels, clipped@20)"); plt.xlabel("MP"); plt.ylabel("images"); plt.tight_layout(); plt.show()''')

# ----------------------------------------------------------------------------- M6
md(r'''## 5. Degradation suite + free quality target + retake  *(Phase 2 — RQ3)*

`simulate_whatsapp` re-encodes via JPEG (optionally downscaling first). The **quality-head target** is `d = 1 − SSIM(clean, degraded) ∈ [0,1]` (higher ⇒ more information lost) — *free* supervision because we apply the degradation. We use `1−SSIM` (not raw QF) so the head learns **unreadability** (it also responds to blur/lighting), and we add **held-out** blur/brightness degradations to test that generalisation later.''')

# ----------------------------------------------------------------------------- C7
code(r'''import cv2
from skimage.metrics import structural_similarity as ssim

def simulate_whatsapp(img_bgr, quality_factor, resize_factor=1.0):
    """JPEG-recompress (optionally downscale first) to mimic messaging-app handling."""
    img = img_bgr
    if resize_factor < 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (max(1,int(w*resize_factor)), max(1,int(h*resize_factor))), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality_factor)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)

def quality_target(clean_bgr, degraded_bgr, at=IMG_SIZE):
    """d = 1 - SSIM at the model input size (fast, consistent). Range [0,1], higher = worse."""
    a = cv2.resize(clean_bgr,   (at, at))
    b = cv2.resize(degraded_bgr,(at, at))
    return 1.0 - float(ssim(a, b, channel_axis=2))

def gaussian_blur(img_bgr, k=7):           # held-out degradation (not used in training)
    return cv2.GaussianBlur(img_bgr, (k|1, k|1), 0)
def brightness(img_bgr, factor=0.5):       # held-out degradation
    return np.clip(img_bgr.astype(np.float32)*factor, 0, 255).astype(np.uint8)

# --- visualise one image across the QF sweep + its SSIM curve ---------------
demo = cv2.imread(scan[0])
fig, ax = plt.subplots(1, len(QF_SWEEP), figsize=(16, 2.6))
ds = []
for i, qf in enumerate(QF_SWEEP):
    g = simulate_whatsapp(demo, qf); d = quality_target(demo, g); ds.append(d)
    ax[i].imshow(cv2.cvtColor(cv2.resize(g,(IMG_SIZE,IMG_SIZE)), cv2.COLOR_BGR2RGB)); ax[i].axis("off")
    ax[i].set_title(f"QF{qf}\n1-SSIM={d:.2f}", fontsize=8)
plt.suptitle("WhatsApp degradation sweep (one image)"); plt.tight_layout(); plt.show()

plt.figure(figsize=(5,3)); plt.plot(QF_SWEEP, ds, "o-"); plt.gca().invert_xaxis()
plt.xlabel("JPEG quality factor"); plt.ylabel("1 - SSIM (quality target)")
plt.title("Degradation ⇒ quality target"); plt.tight_layout(); plt.show()''')

# ----------------------------------------------------------------------------- M7
md(r'''## 6. Leakage-free splits — official TRAIN/TEST + val slice + LOCO  *(Phase 1 — RQ4)*

- **Primary:** official patient-level TRAIN/TEST (from `PASSION_split.csv`) + a **15% patient-level val slice** carved from TRAIN (for calibration / thresholds / triage-head training), stratified by disease.
- **LOCO:** one fold per country. Because **Tanzania ≈ 23 subjects**, `MIN_FOLD` flags folds too small to trust — for the headline we recommend LOCO over the 3 larger countries and report Tanzania with wide CIs.
- Every split asserts **no `subject_id` appears in two partitions**.''')

# ----------------------------------------------------------------------------- C8
code(r'''from sklearn.model_selection import train_test_split

train_df = df[df.Split == "TRAIN"].copy()
test_df  = df[df.Split == "TEST"].copy()

tr_ids, val_ids = train_test_split(
    train_df["subject_id"], test_size=0.15, random_state=SEED,
    stratify=train_df["disease_idx"])
tr_ids, val_ids = set(tr_ids), set(val_ids)
test_ids = set(test_df["subject_id"])

# --- leakage assertion ------------------------------------------------------
assert tr_ids.isdisjoint(val_ids) and tr_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids), "SPLIT LEAKAGE!"
print(f"subjects — train {len(tr_ids)} | val {len(val_ids)} | test {len(test_ids)}")

# --- LOCO folds -------------------------------------------------------------
MIN_FOLD = 50
loco = {}
for c in df["country"].unique():
    test_c  = set(df[df.country == c]["subject_id"])
    train_c = set(df[df.country != c]["subject_id"])
    assert test_c.isdisjoint(train_c)
    loco[c] = {"train": train_c, "test": test_c}
    flag = "  ⚠ too small" if len(test_c) < MIN_FOLD else ""
    print(f"LOCO hold-out {c:11s}: test {len(test_c):4d} | train {len(train_c):4d}{flag}")''')

# ----------------------------------------------------------------------------- M8
md(r'''## 7. PyTorch `Dataset` — on-the-fly degradation + 3 targets  *(Phase 3)*

Each item returns `(image_tensor, disease_idx, impetig, quality_target)`. During training we degrade **on the fly** (random QF per image) so the model sees the deployment channel; `quality_target` is the `1−SSIM` of that degradation. **Skin-tone-preserving** augmentation only (no hue/strong-saturation shifts — they corrupt the fairness analysis).''')

# ----------------------------------------------------------------------------- C9
code(r'''import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image as PILImage

_norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
train_tf = T.Compose([T.RandomResizedCrop(IMG_SIZE, scale=(0.8,1.0)),
                      T.RandomHorizontalFlip(), T.RandomRotation(15),
                      T.ColorJitter(brightness=0.2, contrast=0.2),  # NO hue/saturation
                      T.ToTensor(), _norm])
eval_tf  = T.Compose([T.Resize(int(IMG_SIZE*1.14)), T.CenterCrop(IMG_SIZE), T.ToTensor(), _norm])

class PassionDataset(Dataset):
    def __init__(self, frame, train=True, degrade_p=0.7):
        self.f = frame.reset_index(drop=True); self.train = train; self.degrade_p = degrade_p
        self.tf = train_tf if train else eval_tf
    def __len__(self): return len(self.f)
    def __getitem__(self, i):
        r = self.f.iloc[i]
        bgr = cv2.imread(r["path"])
        if bgr is None: bgr = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
        if self.train and random.random() < self.degrade_p:
            qf = random.choice(QF_SWEEP); rf = random.choice([1.0, 1.0, 0.75, 0.5])
            deg = simulate_whatsapp(bgr, qf, rf)
        else:
            deg = bgr
        q = quality_target(bgr, deg)
        img = PILImage.fromarray(cv2.cvtColor(cv2.resize(deg,(IMG_SIZE,IMG_SIZE)), cv2.COLOR_BGR2RGB))
        x = self.tf(img)
        return x, int(r["disease_idx"]), int(r["impetig_int"]), torch.tensor(q, dtype=torch.float32)

# image-level frames keyed by split membership
img_train = img_df[img_df.subject_id.isin(tr_ids)]
img_val   = img_df[img_df.subject_id.isin(val_ids)]
img_test  = img_df[img_df.subject_id.isin(test_ids)]
print(f"images — train {len(img_train)} | val {len(img_val)} | test {len(img_test)}")

# sanity: one batch
dl = DataLoader(PassionDataset(img_train, train=True), batch_size=8, shuffle=True)
xb, yb, ib, qb = next(iter(dl))
print("batch:", xb.shape, "| disease", yb.tolist(), "| impetig", ib.tolist(), "| q", [round(v,2) for v in qb.tolist()])''')

# ----------------------------------------------------------------------------- M9
md(r'''## 8. Model — EfficientNet-B0 backbone + 3 heads + multi-task loss  *(Phase 3)*

`z = backbone(x) ∈ ℝ¹²⁸⁰` → **disease** logits (4), **quality** scalar (sigmoid → predicts `1−SSIM`), **impetiginization** logit. Loss = class-weighted CE + (up-weighted) BCE + MSE on the quality target. The **learnable triage head** and the **cost rule** come in Notebook 02; this is the shared trunk they sit on.''')

# ----------------------------------------------------------------------------- C10
code(r'''import timm

class TridentNet(nn.Module):
    def __init__(self, n_cls=len(CLASS_NAMES)):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0, global_pool="avg")
        d = self.backbone.num_features
        self.drop = nn.Dropout(0.3)
        self.disease = nn.Linear(d, n_cls)
        self.quality = nn.Linear(d, 1)     # → sigmoid → [0,1] predicts 1-SSIM
        self.impetig = nn.Linear(d, 1)
    def forward(self, x):
        z = self.drop(self.backbone(x))
        return self.disease(z), self.quality(z).squeeze(1), self.impetig(z).squeeze(1)

# class weights (inverse frequency) + impetig pos_weight from TRAIN
cnt = img_train["disease_idx"].value_counts().reindex(range(len(CLASS_NAMES))).fillna(0).values
cw = torch.tensor((cnt.sum()/(len(cnt)*np.maximum(cnt,1))), dtype=torch.float32)
pos = img_train["impetig_int"].mean(); pos_weight = torch.tensor([(1-pos)/max(pos,1e-6)], dtype=torch.float32)
print("class weights:", [round(float(w),2) for w in cw], "| impetig pos_weight:", round(float(pos_weight),1))

class TridentLoss(nn.Module):
    def __init__(self, class_weights, pos_weight, w_imp=1.0, w_q=1.0):
        super().__init__()
        self.ce  = nn.CrossEntropyLoss(weight=class_weights)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.mse = nn.MSELoss(); self.w_imp=w_imp; self.w_q=w_q
    def forward(self, out, dis_y, imp_y, q_y):
        dl, qp, il = out
        return self.ce(dl, dis_y) + self.w_imp*self.bce(il, imp_y.float()) + self.w_q*self.mse(torch.sigmoid(qp), q_y)

model = TridentNet().to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())/1e6
with torch.no_grad():
    o = model(torch.randn(2,3,IMG_SIZE,IMG_SIZE).to(DEVICE))
print(f"params: {n_params:.2f}M | forward shapes: disease {tuple(o[0].shape)}, quality {tuple(o[1].shape)}, impetig {tuple(o[2].shape)}")''')

# ----------------------------------------------------------------------------- M10
md(r'''## 9. CPU smoke-train — prove the whole loop runs end-to-end  *(Phase 3)*

A tiny loop over a handful of batches. **Not real training** — it confirms data → model → multi-task loss → backward works on *any* machine. Real training (≥50 epochs, all seeds/folds) belongs in Notebook 02 on a GPU (local or the MIRASOL grant).''')

# ----------------------------------------------------------------------------- C11
code(r'''crit = TridentLoss(cw.to(DEVICE), pos_weight.to(DEVICE))
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
loader = DataLoader(PassionDataset(img_train, train=True), batch_size=8, shuffle=True)

model.train(); N_SMOKE = 5
for step, (xb, yb, ib, qb) in enumerate(loader):
    xb, yb, ib, qb = xb.to(DEVICE), yb.to(DEVICE), ib.to(DEVICE), qb.to(DEVICE)
    opt.zero_grad()
    loss = crit(model(xb), yb, ib, qb)
    loss.backward(); opt.step()
    print(f"step {step+1}/{N_SMOKE}  loss {loss.item():.3f}")
    if step+1 >= N_SMOKE: break
print("✅ end-to-end pipeline works: data → 3 heads → multi-task loss → backward.")''')

# ----------------------------------------------------------------------------- M11
md(r'''## 10. Next steps

This notebook covers **Phases 0–3** (data, audit, degradation, splits, model, smoke-test). Still to build:

| Notebook | Phase | Contents |
|---|---|---|
| **02_train.ipynb** | 5–6 | Full training (≥50 epochs, ≥3 seeds), cost matrix, **learnable triage head vs cost rule (T6)** — **needs a GPU** |
| **03_calibrate_eval.ipynb** | 4,7 | Temperature scaling + conformal; risk–coverage; per-QF & per-LOCO metrics; impetig safety; equity |
| **04_export_tflite.ipynb** | 9 | ONNX → TFLite INT8, size/latency on a 2 GB device |

**Compute reminder:** no local GPU was detected. Develop here on CPU; run 02/03 on the **MIRASOL / Digital Research Alliance** grant (apply early) or a local GPU. **Do not move the data onto Kaggle/Colab/Drive** — keep paediatric images off public clouds (licence + ethics).''')

# ----------------------------------------------------------------------------- build
def mk(kind, src):
    base = {"metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        base.update({"cell_type": "code", "execution_count": None, "outputs": []})
    else:
        base["cell_type"] = "markdown"
    return base

nb = {
    "cells": [mk(k, s) for k, s in cells],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
out = os.path.join(os.path.dirname(__file__), "01_data_degradation_pipeline.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "with", len(cells), "cells")
