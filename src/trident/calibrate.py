"""Calibration: temperature scaling + split-conformal prediction (LAC).

softmax_np / conformal_* are pure numpy (unit-testable without torch).
TemperatureScaler needs torch (it's an nn.Module fit with LBFGS).
"""
import numpy as np


def softmax_np(logits):
    logits = np.asarray(logits, dtype=float)
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --- Temperature scaling ----------------------------------------------------
def fit_temperature(logits, labels, max_iter=200, lr=0.01):
    """Fit a single scalar T on validation logits (minimise NLL). Returns (T, scale_fn)."""
    import torch
    import torch.nn as nn
    logits_t = torch.as_tensor(np.asarray(logits), dtype=torch.float32)
    labels_t = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    log_T = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_T], lr=lr, max_iter=max_iter)
    nll = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(logits_t / log_T.exp(), labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    T = float(log_T.exp().item())
    return T, (lambda lg: softmax_np(np.asarray(lg) / T))


# --- Split-conformal prediction (LAC: threshold on softmax) -----------------
def conformal_qhat(val_probs, val_labels, alpha=0.1):
    """Calibrate the nonconformity threshold q-hat on the validation split.
    Nonconformity s_i = 1 - p_model[true_i]; q-hat = the ceil((n+1)(1-alpha))/n quantile."""
    val_probs = np.asarray(val_probs)
    val_labels = np.asarray(val_labels)
    scores = 1.0 - val_probs[np.arange(len(val_labels)), val_labels]
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(max(k, 1), n)
    return float(np.sort(scores)[k - 1])


def conformal_sets(probs, qhat):
    """Boolean (N, C): class y is in the set iff (1 - p[y]) <= qhat  <=>  p[y] >= 1 - qhat."""
    return np.asarray(probs) >= (1.0 - qhat)


def coverage_and_size(probs, labels, qhat):
    """Empirical coverage (should be ~1-alpha) and mean set size on a test split."""
    sets = conformal_sets(probs, qhat)
    labels = np.asarray(labels)
    covered = float(sets[np.arange(len(labels)), labels].mean())
    size = float(sets.sum(axis=1).mean())
    return covered, size


def conformal_defer(probs, qhat):
    """Selective rule: defer (refer) when the conformal set is not a singleton."""
    sets = conformal_sets(probs, qhat)
    return sets.sum(axis=1) != 1
