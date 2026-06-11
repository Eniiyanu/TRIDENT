"""All evaluation metrics: classification, calibration, selective/triage, safety, equity.

Pure numpy/sklearn — unit-testable without torch.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, balanced_accuracy_score, roc_auc_score, precision_score, recall_score,
)


# --- classification ---------------------------------------------------------
def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro"))


def bal_acc(y_true, y_pred):
    return float(balanced_accuracy_score(y_true, y_pred))


# --- calibration ------------------------------------------------------------
def ece(probs, labels, n_bins=15):
    """Expected Calibration Error (15 bins, top-label)."""
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    N = len(labels)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0:
            e += abs(acc[m].mean() - conf[m].mean()) * m.sum() / N
    return float(e)


def brier_multiclass(probs, labels, n_classes=4):
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    onehot = np.eye(n_classes)[labels]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


# --- selective / risk-coverage ---------------------------------------------
def risk_coverage(confidences, correct):
    """Sort by descending confidence. Returns (coverages, risks, AURC)."""
    confidences = np.asarray(confidences)
    correct = np.asarray(correct).astype(float)
    order = np.argsort(-confidences)
    c = correct[order]
    cum_err = np.cumsum(1 - c)
    n = len(c)
    coverages = np.arange(1, n + 1) / n
    risks = cum_err / np.arange(1, n + 1)
    return coverages, risks, float(risks.mean())


def selective_risk_at_coverage(confidences, correct, coverage):
    confidences = np.asarray(confidences)
    correct = np.asarray(correct).astype(float)
    order = np.argsort(-confidences)
    c = correct[order]
    k = max(1, int(round(coverage * len(c))))
    return float(1 - c[:k].mean())


def coverage_at_risk(confidences, correct, max_risk):
    cov, risk, _ = risk_coverage(confidences, correct)
    ok = np.where(risk <= max_risk)[0]
    return float(cov[ok.max()]) if len(ok) else 0.0


def referrals_per_100(actions, refer_idx=2):
    return float(100.0 * (np.asarray(actions) == refer_idx).mean())


# --- safety (impetiginization) ---------------------------------------------
def impetig_metrics(p_imp, y_imp, thresh=0.5):
    p_imp = np.asarray(p_imp)
    y_imp = np.asarray(y_imp)
    pred = (p_imp >= thresh).astype(int)
    out = {
        "precision": float(precision_score(y_imp, pred, zero_division=0)),
        "recall": float(recall_score(y_imp, pred, zero_division=0)),
        "f1": float(f1_score(y_imp, pred, zero_division=0)),
    }
    try:
        out["auroc"] = float(roc_auc_score(y_imp, p_imp))
    except ValueError:
        out["auroc"] = float("nan")
    return out


# --- equity -----------------------------------------------------------------
def equity_referral_burden(actions, groups, refer_idx=2):
    """Referral rate per group (Fitzpatrick / country). Disparity = max - min."""
    actions = np.asarray(actions)
    df = pd.DataFrame({"g": list(groups), "refer": (actions == refer_idx).astype(float)})
    burden = df.groupby("g")["refer"].mean()
    return {"per_group": burden.to_dict(), "disparity": float(burden.max() - burden.min())}


# --- subject-level aggregation ---------------------------------------------
def subject_aggregate(subject_ids, probs):
    """Mean-aggregate image-level probabilities to subject level.
    Returns (subject_probs (S,C), subject_ids list) aligned by group order."""
    probs = np.asarray(probs)
    df = pd.DataFrame(probs, columns=[f"p{k}" for k in range(probs.shape[1])])
    df["subject_id"] = list(subject_ids)
    g = df.groupby("subject_id").mean()
    return g.values, g.index.tolist()
