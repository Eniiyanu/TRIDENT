"""Project-wide constants, path resolution, seeding, and the clinical cost matrix."""
import os
import glob
import random
import numpy as np

# --- Labels / classes -------------------------------------------------------
CLASS_NAMES = ["Eczema", "Fungal", "Scabies", "Others"]          # 4 classes, no 'background'
CLS2IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX2CLS = {i: c for c, i in CLS2IDX.items()}
N_CLASSES = len(CLASS_NAMES)

# --- Degradation / image ----------------------------------------------------
QF_SWEEP = [100, 90, 80, 70, 60, 50, 40, 30]                     # JPEG quality factors
RESIZE_CHOICES = [1.0, 1.0, 0.75, 0.5]                           # downscale factors (1.0 weighted)

# Retake-correctable corruption supervision (data.PassionDataset(quality_corruption=...)):
# blur (bad focus/hand shake) and exposure (bad lighting) are failures an actual retake
# can fix, unlike JPEG recompression. See src/trident/degrade.py.
RETAKE_SEVERITIES = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
RETAKE_KINDS = ["blur", "dark", "bright"]
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SEED = 42

# --- Triage action space ----------------------------------------------------
ACTIONS = ["retake", "treat", "refer"]
ACT2IDX = {a: i for i, a in enumerate(ACTIONS)}

# --- Clinical cost matrix (asymmetric: missed impetig >> treat error >> refer >> retake) ---
# Used by the deterministic cost rule, the oracle-action labels, and evaluation.
COST = {
    "retake": 0.10,          # airtime/time of asking for a better photo (cheapest)
    "treat_correct": 0.00,   # correct local management
    "refer": 0.30,           # specialist referral (scarce-resource cost)
    "treat_wrong": 1.00,     # wrong local treatment (diagnostic miss)
    "treat_impetig": 5.00,   # treating a secondary-infected case locally (steroid-on-infection harm)
}


def find_first(patterns):
    """Return the first existing path matching any glob pattern, else None."""
    for p in patterns:
        hits = sorted(glob.glob(p, recursive=True))
        if hits:
            return hits[0]
    return None


def resolve_paths(local_root="."):
    """Auto-locate label.csv, PASSION_split.csv, and images/ across local / Kaggle / cwd."""
    label = find_first([
        f"{local_root}/PASSION_MICCAI_2024/label.csv",
        "/kaggle/input/**/label.csv",
        "./**/label.csv",
    ])
    split = find_first([
        f"{local_root}/PASSION_project/MICCAI_2024/PASSION_split.csv",
        "/kaggle/input/**/PASSION_split.csv",
        "./**/PASSION_split.csv",
    ])
    images = os.path.join(os.path.dirname(label), "images") if label else None
    return label, split, images


def seed_everything(seed=SEED):
    """Seed python / numpy / torch (if available) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
