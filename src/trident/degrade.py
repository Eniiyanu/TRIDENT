"""WhatsApp degradation simulation and held-out degradations.

quality_target (1-SSIM) is kept for Notebook 01 visualisation only — the training
pipeline uses the QF-based target (1 - QF/100) in data.py, not this function.
"""
import cv2
import numpy as np

from .config import IMG_SIZE


def simulate_whatsapp(img_bgr, quality_factor, resize_factor=1.0):
    """JPEG-recompress (optionally downscaling first) to mimic messaging-app handling."""
    img = img_bgr
    if resize_factor < 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(
            img, (max(1, int(w * resize_factor)), max(1, int(h * resize_factor))),
            interpolation=cv2.INTER_AREA,
        )
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality_factor)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def quality_target(clean_bgr, degraded_bgr, at=IMG_SIZE):
    """1 - SSIM at model input size. For Notebook 01 illustration only.

    Training uses 1 - QF/100 (in data.py) — that signal is stronger because SSIM
    at 224×224 is insensitive to JPEG artefacts after resize (~0.03 regardless of QF).
    """
    from skimage.metrics import structural_similarity as ssim
    a = cv2.resize(clean_bgr, (at, at))
    b = cv2.resize(degraded_bgr, (at, at))
    return 1.0 - float(ssim(a, b, channel_axis=2))


def gaussian_blur(img_bgr, k=7):
    """Held-out degradation (NOT used in training) — tests that the quality head learned
    'unreadability', not just JPEG."""
    k = k | 1  # force odd
    return cv2.GaussianBlur(img_bgr, (k, k), 0)


def brightness(img_bgr, factor=0.5):
    """Held-out lighting degradation (NOT used in training)."""
    return np.clip(img_bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)


# --- Retake-correctable corruptions ------------------------------------------
# Unlike JPEG recompression (WhatsApp re-applies it identically to any retake), these are
# acquisition failures a CHW's retake can actually fix: reshoot steadier (blur), reshoot
# with better lighting (exposure). Used to supervise an alternate quality-head target
# (data.PassionDataset(quality_corruption="retake"|"mixed")) so q-hat's training
# distribution matches what the retake action is meant to catch, per the reviewer
# question this answers (Lesson 2 / camera-ready response to Reviewer FYCA).
RETAKE_MAX_BLUR_RADIUS = 12.0   # matches BLUR_LEVELS max in eval_blur_diagnostic.py
RETAKE_DARK_FACTOR = 0.75       # severity=1 -> brightness * 0.25 (near-black)
RETAKE_BRIGHT_FACTOR = 1.5      # severity=1 -> brightness * 2.5 (blown out, then clipped)


def blur_severity(img_bgr, severity, max_radius=RETAKE_MAX_BLUR_RADIUS):
    """Gaussian blur scaled by severity in [0,1] (0 = no blur, 1 = max_radius px)."""
    if severity <= 0:
        return img_bgr
    radius = severity * max_radius
    k = int(2 * round(radius) + 1)
    if k <= 1:
        return img_bgr
    return cv2.GaussianBlur(img_bgr, (k, k), 0)


def exposure_severity(img_bgr, severity, direction="dark"):
    """Under- or over-exposure scaled by severity in [0,1]. direction: 'dark' or 'bright'."""
    if severity <= 0:
        return img_bgr
    if direction == "dark":
        factor = 1.0 - RETAKE_DARK_FACTOR * severity
    else:
        factor = 1.0 + RETAKE_BRIGHT_FACTOR * severity
    return np.clip(img_bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)
