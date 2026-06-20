"""The triage policy: the deterministic cost rule (primary), the oracle-action labels, and
the learnable triage head (the headline contribution / T6 ablation).

The cost rule and oracle-action functions are pure numpy (no torch) so they can be unit-tested
without a GPU. The TriageHead needs torch.
"""
import numpy as np

from .config import ACTIONS, ACT2IDX, COST


# --- Primary triage: deterministic cost-sensitive decision rule (no triage labels) ---
def cost_rule(p_dis, q, p_imp, tau_imp=0.5, tau_q=0.5, tau_u=0.3):
    """Vectorized rule. Order matters (later overrides earlier):
        treat-if-confident  ->  retake-if-unreadable  ->  refer-if-impetig.
    Args:
        p_dis : (N, C) calibrated class probabilities
        q     : (N,)   predicted image-quality score (higher = worse)
        p_imp : (N,)   impetiginization probability
    Returns: (N,) action indices {0: retake, 1: treat, 2: refer}.
    """
    p_dis = np.asarray(p_dis, dtype=float)
    q = np.asarray(q, dtype=float)
    p_imp = np.asarray(p_imp, dtype=float)
    u = 1.0 - p_dis.max(axis=1)                     # diagnostic uncertainty

    act = np.full(len(p_dis), ACT2IDX["refer"], dtype=int)   # default: refer (uncertain)
    act[u <= tau_u] = ACT2IDX["treat"]              # confident -> treat
    act[q >= tau_q] = ACT2IDX["retake"]             # unreadable -> retake (overrides treat)
    act[p_imp >= tau_imp] = ACT2IDX["refer"]        # safety gate -> refer (overrides all)
    return act


def confidence_only_rule(p_dis, tau_u=0.3):
    """Magnitude-based deferral BASELINE (T6): the standard selective-prediction policy.

    Uses ONLY diagnostic confidence u = 1 - max p. It cannot express 'retake' (no quality
    signal) and has no impetiginization safety gate -- so a blurry image and a genuinely
    ambiguous case are indistinguishable, and an impetiginized case can be sent to 'treat'.
    This isolates the value of TRIDENT's source-aware routing.

    Returns (N,) action indices over {treat, refer} only (never retake).
    """
    p_dis = np.asarray(p_dis, dtype=float)
    u = 1.0 - p_dis.max(axis=1)
    act = np.full(len(p_dis), ACT2IDX["refer"], dtype=int)
    act[u <= tau_u] = ACT2IDX["treat"]
    return act


def select_tau_u_confidence(p_dis, true_class, impetig, pred_class,
                            tau_u_grid=None, safety_floor=0.05):
    """Pick tau_u for the confidence-only baseline on the validation split (min mean cost
    subject to the same TREAT safety floor used for the cost rule). Returns dict."""
    tau_u_grid = tau_u_grid if tau_u_grid is not None else np.linspace(0.1, 0.5, 9)
    pred_class = np.asarray(pred_class); true_class = np.asarray(true_class)
    best = None
    for tu in tau_u_grid:
        act = confidence_only_rule(p_dis, tu)
        treat = act == ACT2IDX["treat"]
        treat_err = np.mean(pred_class[treat] != true_class[treat]) if treat.sum() else 0.0
        if treat_err > safety_floor:
            continue
        cost = total_cost(act, true_class, pred_class, impetig)
        if best is None or cost < best["cost"]:
            best = {"tau_u": float(tu), "cost": cost, "treat_err": float(treat_err)}
    return best


def oracle_action(true_class, impetig, applied_d, teacher_class, teacher_conf,
                  d_thresh=0.5, conf_thresh=0.7):
    """Cost-optimal action per *training* image, used to supervise the learnable head.

    Computed from ground truth + the *applied* degradation severity + a TEACHER pass
    (teacher_class/teacher_conf from a held-out model) — the teacher avoids the circularity
    of labelling with the model's own train-time predictions.

    Returns: (N,) action indices.
    """
    true_class = np.asarray(true_class)
    impetig = np.asarray(impetig)
    applied_d = np.asarray(applied_d, dtype=float)
    correct = (np.asarray(teacher_class) == true_class) & (np.asarray(teacher_conf) >= conf_thresh)

    act = np.full(len(true_class), ACT2IDX["refer"], dtype=int)   # default: refer
    act[correct] = ACT2IDX["treat"]                  # confident & correct -> treat
    act[applied_d >= d_thresh] = ACT2IDX["retake"]   # too degraded -> retake (overrides treat)
    act[impetig == 1] = ACT2IDX["refer"]             # impetiginized -> refer (overrides all)
    return act


def action_cost(action_idx, true_class, pred_class, impetig):
    """Realized clinical cost of a single action under the COST matrix (for evaluation
    and threshold selection)."""
    a = ACTIONS[int(action_idx)]
    if a == "retake":
        return COST["retake"]
    if a == "refer":
        return COST["refer"]
    # treat-as-pred
    if impetig == 1:
        return COST["treat_impetig"]
    return COST["treat_correct"] if pred_class == true_class else COST["treat_wrong"]


def total_cost(actions, true_class, pred_class, impetig):
    """Mean realized cost over a set of decisions."""
    actions = np.asarray(actions); true_class = np.asarray(true_class)
    pred_class = np.asarray(pred_class); impetig = np.asarray(impetig)
    return float(np.mean([action_cost(actions[i], true_class[i], pred_class[i], impetig[i])
                          for i in range(len(actions))]))


def select_thresholds(p_dis, q, p_imp, true_class, impetig, pred_class,
                      tau_imp_grid=None, tau_q_grid=None, tau_u_grid=None,
                      safety_floor=0.05):
    """Pick (tau_imp, tau_q, tau_u) on the validation split that minimise mean cost subject to
    a safety floor: error rate among TREAT decisions <= safety_floor. Brute-force small grid."""
    tau_imp_grid = tau_imp_grid if tau_imp_grid is not None else np.linspace(0.3, 0.7, 5)
    tau_q_grid = tau_q_grid if tau_q_grid is not None else np.linspace(0.3, 0.7, 5)
    tau_u_grid = tau_u_grid if tau_u_grid is not None else np.linspace(0.1, 0.5, 5)
    pred_class = np.asarray(pred_class); true_class = np.asarray(true_class)
    best = None
    for ti in tau_imp_grid:
        for tq in tau_q_grid:
            for tu in tau_u_grid:
                act = cost_rule(p_dis, q, p_imp, ti, tq, tu)
                treat = act == ACT2IDX["treat"]
                treat_err = np.mean(pred_class[treat] != true_class[treat]) if treat.sum() else 0.0
                if treat_err > safety_floor:
                    continue
                cost = total_cost(act, true_class, pred_class, impetig)
                if best is None or cost < best["cost"]:
                    best = {"tau_imp": float(ti), "tau_q": float(tq), "tau_u": float(tu),
                            "cost": cost, "treat_err": float(treat_err)}
    return best


# --- The learnable triage head (needs torch) --------------------------------
def build_triage_head(feat_dim, hidden=128, n_actions=len(ACTIONS)):
    """Small MLP over [z; u; q; p_imp] -> action logits. Returns an nn.Module."""
    import torch
    import torch.nn as nn

    class TriageHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(feat_dim + 3, hidden), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(hidden, n_actions),
            )

        def forward(self, z, u, q, p_imp):
            x = torch.cat([z, u.unsqueeze(1), q.unsqueeze(1), p_imp.unsqueeze(1)], dim=1)
            return self.net(x)

    return TriageHead()
