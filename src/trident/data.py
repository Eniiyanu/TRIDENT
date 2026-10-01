"""Label loading, the official split, leakage-free partitions, LOCO folds, and the Dataset.

The data-logic functions (load_labels, build_image_table, make_splits, loco_folds) are the
exact patterns verified against the real data in notebook 01.
"""
import os
import re
import glob
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (CLS2IDX, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD, QF_SWEEP, RESIZE_CHOICES,
                     RETAKE_SEVERITIES, RETAKE_KINDS, SEED, N_CLASSES)
from .degrade import simulate_whatsapp, blur_severity, exposure_severity


# --- frames -----------------------------------------------------------------
def load_labels(label_csv, split_csv):
    """Merge per-subject labels with the official TRAIN/TEST split; encode the 4 classes."""
    labels = pd.read_csv(label_csv)
    split = pd.read_csv(split_csv)                       # columns: subject_id, Split
    df = labels.merge(split, on="subject_id", how="left")
    df["disease_idx"] = df["conditions_PASSION"].map(CLS2IDX)
    df["impetig_int"] = df["impetig"].fillna(0).astype(int)
    assert df["disease_idx"].isna().sum() == 0, "unmapped conditions present"
    assert df["Split"].isna().sum() == 0, "subjects missing a split"
    return df


def build_image_table(df, images_dir):
    """One row per image (path + subject + inherited labels). Asserts a clean join."""
    paths = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
    rx = re.compile(r"(.+)_\d+\.jpg$")
    rows = [(p, rx.match(os.path.basename(p)).group(1)) for p in paths if rx.match(os.path.basename(p))]
    img_df = pd.DataFrame(rows, columns=["path", "subject_id"]).merge(df, on="subject_id", how="left")
    assert img_df["disease_idx"].isna().sum() == 0, "orphan images (no matching label)"
    return img_df


# --- splits -----------------------------------------------------------------
def make_splits(df, seed=SEED, val_frac=0.15):
    """Official patient-level TRAIN/TEST + a stratified val slice carved from TRAIN.
    Returns dict of subject_id sets and asserts no leakage."""
    tr = df[df.Split == "TRAIN"]
    te = df[df.Split == "TEST"]
    tr_ids, val_ids = train_test_split(
        tr["subject_id"], test_size=val_frac, random_state=seed, stratify=tr["disease_idx"]
    )
    tr_ids, val_ids, te_ids = set(tr_ids), set(val_ids), set(te["subject_id"])
    assert tr_ids.isdisjoint(val_ids) and tr_ids.isdisjoint(te_ids) and val_ids.isdisjoint(te_ids), \
        "SPLIT LEAKAGE"
    return {"train": tr_ids, "val": val_ids, "test": te_ids}


def loco_folds(df, min_fold=50):
    """Leave-one-country-out folds. Marks folds whose test set is too small to trust."""
    folds = {}
    for c in df["country"].unique():
        test_c = set(df[df.country == c]["subject_id"])
        train_c = set(df[df.country != c]["subject_id"])
        assert test_c.isdisjoint(train_c)
        folds[c] = {"train": train_c, "test": test_c, "small": len(test_c) < min_fold}
    return folds


def frame_for(img_df, subject_ids):
    """Image-level frame restricted to a set of subject_ids."""
    return img_df[img_df.subject_id.isin(subject_ids)].reset_index(drop=True)


# --- weighting --------------------------------------------------------------
def class_weights(frame, n_classes=N_CLASSES):
    cnt = frame["disease_idx"].value_counts().reindex(range(n_classes)).fillna(0).values.astype(float)
    return cnt.sum() / (n_classes * np.maximum(cnt, 1))


def impetig_pos_weight(frame):
    pos = frame["impetig_int"].mean()
    return float((1 - pos) / max(pos, 1e-6))


# --- torch Dataset ----------------------------------------------------------
def make_transforms(train, erasing=True):
    import torchvision.transforms as T
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        augs = [
            T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.3, contrast=0.3),   # NO hue/saturation (fairness)
            T.ToTensor(), norm,
        ]
        if erasing:
            # Occlude a random patch — forces the model to use global context,
            # reducing reliance on texture shortcuts that don't transfer to WhatsApp photos.
            augs.append(T.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3)))
        return T.Compose(augs)
    return T.Compose([T.Resize(int(IMG_SIZE * 1.14)), T.CenterCrop(IMG_SIZE), T.ToTensor(), norm])


# Deferred base: inherit torch Dataset when available, else `object` so this module still
# imports for the pure-pandas logic tests (the dataset methods just aren't exercised there).
try:
    from torch.utils.data import Dataset as _DatasetBase
except Exception:  # torch not installed
    _DatasetBase = object


class PassionDataset(_DatasetBase):
    """Returns (x, disease_idx, impetig, q_target).

    Modes:
      - train=True  : random on-the-fly degradation (prob degrade_p) for the deployment channel.
      - fixed_qf=N  : every image degraded at QF=N (for the per-QF evaluation sweep).
      - else        : clean (eval / in-distribution).

    quality_corruption selects what family of corruption supervises the quality target q:
      - "jpeg"   (default): JPEG recompression only, q = 1 - QF/100. Original behaviour.
      - "retake" : blur / underexposure / overexposure only, q = severity in [0,1]. These
                   are the failures an actual CHW retake can fix (unlike JPEG, which
                   WhatsApp reapplies identically to any retake) -- see degrade.py.
      - "mixed"  : each degraded sample independently draws "jpeg" or "retake".
    Only affects the train=True, non-fixed_qf branch; fixed_qf sweeps are unchanged.
    """
    def __init__(self, frame, train=True, degrade_p=0.7, fixed_qf=None, fixed_resize=1.0,
                quality_corruption="jpeg"):
        super().__init__()
        assert quality_corruption in ("jpeg", "retake", "mixed"), quality_corruption
        self.f = frame.reset_index(drop=True)
        self.train = train
        self.degrade_p = degrade_p
        self.fixed_qf = fixed_qf
        self.fixed_resize = fixed_resize
        self.quality_corruption = quality_corruption
        self.tf = make_transforms(train)

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        import cv2
        import torch
        from PIL import Image as PILImage
        r = self.f.iloc[i]
        bgr = cv2.imread(r["path"])
        if bgr is None:
            bgr = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
        # Cap before JPEG encode: full-res clinical photos (2–4MP) make encode/decode
        # ~100× slower with zero benefit — the quality target is QF-based, not resolution-based.
        _MAX = IMG_SIZE * 2  # 448px
        h, w = bgr.shape[:2]
        if max(h, w) > _MAX:
            _s = _MAX / max(h, w)
            bgr = cv2.resize(bgr, (max(1, int(w * _s)), max(1, int(h * _s))),
                             interpolation=cv2.INTER_AREA)
        if self.fixed_qf is not None:
            deg = simulate_whatsapp(bgr, self.fixed_qf, self.fixed_resize)
            q = 1.0 - self.fixed_qf / 100.0
        elif self.train and random.random() < self.degrade_p:
            family = self.quality_corruption
            if family == "mixed":
                family = random.choice(("jpeg", "retake"))
            if family == "retake":
                # Blur / exposure severity IS the target directly: unlike JPEG's QF,
                # there's no compression-artifact confound to convert through.
                kind = random.choice(RETAKE_KINDS)
                q = random.choice(RETAKE_SEVERITIES)
                deg = blur_severity(bgr, q) if kind == "blur" else exposure_severity(bgr, q, direction=kind)
            else:
                # QF-based quality target: 1 - QF/100 spans [0, 0.70] and varies meaningfully
                # with compression level. SSIM at 224x224 is insensitive to JPEG (targets
                # ~0.03 regardless of QF after resize), so the head never learned to
                # discriminate quality that way.
                applied_qf = random.choice(QF_SWEEP)
                deg = simulate_whatsapp(bgr, applied_qf, random.choice(RESIZE_CHOICES))
                q = 1.0 - applied_qf / 100.0
        else:
            deg = bgr
            q = 0.0
        img = PILImage.fromarray(cv2.cvtColor(cv2.resize(deg, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB))
        x = self.tf(img)
        return x, int(r["disease_idx"]), int(r["impetig_int"]), torch.tensor(q, dtype=torch.float32)


def make_loader(frame, train, batch_size=32, num_workers=4, **ds_kwargs):
    from torch.utils.data import DataLoader
    ds = PassionDataset(frame, train=train, **ds_kwargs)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=num_workers,
                      drop_last=train, pin_memory=True)
