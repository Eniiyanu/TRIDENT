# Methodology — TRIDENT

**Uncertainty-source-aware selective triage for pigmented paediatric teledermatology in resource-constrained settings.**
Detailed, implementation-ready methodology. Pairs with `concept_v2_triage_head.md` (plan), `literature_review.md` (evidence), `abstract_draft.md`.

---

## 0. Aim, research questions, and objectives

### 0.1 Aim
To develop and evaluate **TRIDENT** — a lightweight, on-device selective-triage model for pigmented paediatric teledermatology — that routes each case by the **source** of its uncertainty into one of three actions (**retake / treat / refer**), so as to reduce specialist referrals at a fixed safety level under realistic messaging-app image degradation and cross-region population shift.

### 0.2 Research questions
Each RQ maps to a specific experiment/figure (full discussion in `concept_v2_triage_head.md §2b`).

- **RQ1 — Reframing (main).** Can an on-device, calibrated *selective-triage* model reduce specialist referrals for pigmented paediatric skin disease at a fixed safety level, relative to a forced-choice classifier and to the human teledermatology referral rate (~41–47%)? → *risk–coverage; T1, F2.*
- **RQ2 — Source-aware routing (the novelty).** Does routing by *uncertainty source* — separating image-quality (aleatoric) from diagnostic (epistemic) uncertainty into **retake** vs **refer** actions — improve the safety/efficiency trade-off over magnitude-based deferral and fixed thresholds? → *ablation T6.*
- **RQ3 — Degradation (the open question).** Under simulated WhatsApp/JPEG degradation, does degradation manifest as *increased image-quality uncertainty* (correctly triggering retakes) rather than silent over-confident misclassification, and at what quality factor does reliable triage break down? → *F2, F3.*
- **RQ4 — Distribution shift.** Do calibration and triage safety hold under cross-region population shift (leave-one-country-out on PASSION), or does the model become over-confident on unseen populations? → *F4, T3.*
- **RQ5 — Safety gate.** Can a cost-sensitive impetiginization head flag secondary bacterial infection with high enough recall to prevent unsafe local treatment? → *T5.*
- **RQ6 — Equity.** Is the *referral burden* equitable across Fitzpatrick types and countries — i.e., does the policy avoid disproportionately deferring darker-skin / out-of-distribution cases (equal referral burden, not just equal coverage, per Cresswell 2025)? → *T4.*

### 0.3 Specific objectives
Each objective is a concrete, verifiable piece of work; the RQ(s) it serves are noted in brackets.

- **O1 — Baseline.** Reproduce a PASSION EfficientNet-B0 classifier on the official 80/20 patient-level split as the field-default comparator (B1). *(→ RQ1)*
- **O2 — Degradation suite.** Build a reproducible WhatsApp-JPEG degradation pipeline (QF 100→30, optional downscale/blur) plus the retake loop, and derive the free `1 − SSIM` quality-supervision target. *(→ RQ3)*
- **O3 — Model.** Implement the EfficientNet-B0 backbone with three heads (disease, image-quality, impetiginization), the cost matrix, and both the cost-sensitive decision rule and the learnable triage head. *(→ RQ2, RQ5)*
- **O4 — Calibration.** Calibrate predictions with temperature scaling and split-conformal prediction; report ECE, Brier, and coverage. *(→ RQ1, RQ4)*
- **O5 — Referral reduction.** Quantify referrals per 100 patients at fixed safety versus the naive classifier and the ~41–47% human referral rate. *(→ RQ1)*
- **O6 — Source-aware routing.** Run the headline ablation (T6): learned fusion vs fixed thresholds, and 3-action vs 2-action deferral. *(→ RQ2)*
- **O7 — Degradation response.** Characterise the action mix versus quality factor and locate the QF at which reliable triage breaks down; confirm degradation shifts mass to *retake*, not silent misclassification. *(→ RQ3)*
- **O8 — Shift robustness.** Evaluate calibration and triage safety under leave-one-country-out folds (Madagascar/Guinea/Malawi/Tanzania). *(→ RQ4)*
- **O9 — Safety gate.** Validate impetiginization detection recall/precision/AUROC against the asymmetric clinical cost. *(→ RQ5)*
- **O10 — Equity.** Assess referral-burden disparity across Fitzpatrick III–VI and across countries. *(→ RQ6)*
- **O11 — Deployability.** Export to TFLite INT8 and verify model size, parameter count, and single-pass latency on a budget 2 GB Android device. *(efficiency constraint)*

---

## 1. Overview of the pipeline

```
PASSION image ──► [RCS degradation simulator] ──► EfficientNet-B0 backbone ──► 3 heads
                                                                              │ disease (+uncertainty)
                                                                              │ image-quality (aleatoric)
                                                                              │ impetiginization (risk)
                                                                              ▼
                                            [calibration: temperature scaling / conformal]
                                                                              ▼
                                              [learnable triage head] ──► action ∈ {retake, treat, refer}
```

The model is trained once on PASSION with on-the-fly degradation, calibrated on a validation split, and evaluated under clean / degraded / cross-region conditions.

---

## 2. Dataset and splits

- **Dataset:** PASSION (Gottfrois et al., 2024) — 4,901 clinical smartphone images, 1,653 patients; four categories (eczema, fungal, scabies, others) + binary impetiginization label; Fitzpatrick III–VI; Madagascar/Guinea/Malawi/Tanzania.
- **Primary split:** the official **stratified 80/20 patient-level split** (no patient appears in both train and test — prevents leakage). A validation slice (~15% of train, patient-level) is held out for temperature/conformal calibration and triage-threshold selection.
- **Cross-region protocol (RQ4):** **leave-one-country-out (LOCO)** — 4 folds, each training on three countries and testing on the held-out country, to create a real population/acquisition shift without external data. Report mean ± sd across folds.
- **External (optional):** a small LASUTH (Nigeria) set, if obtained, as a fifth out-of-distribution test (bonus; the paper stands without it).
- **Evaluation unit:** report both **image-level** and **subject-level** (majority/uncertainty-aggregated) metrics, because PASSION shows a ~6-point image→subject drop.

---

## 3. Preprocessing and augmentation

- Resize to 256×256, center-crop 224×224; ImageNet normalisation.
- **Skin-tone-preserving augmentation:** random resized crop (0.8–1.0), horizontal flip, ≤15° rotation, mild brightness/contrast jitter. **No hue/strong-saturation shifts** (they alter perceived skin tone and corrupt fairness analysis).
- Class imbalance handled with class-weighted loss (fungal 579 > scabies 471 > eczema 414 > others 189) and/or balanced sampling.

---

## 4. RCS degradation simulation (RQ3) — the SharpXR-style "simulate it" move

WhatsApp re-encodes photos with JPEG compression and downscaling. We simulate this on PASSION:

```python
def simulate_whatsapp(img, quality_factor, resize_factor=1.0):
    if resize_factor < 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w*resize_factor), int(h*resize_factor)))
    _, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), quality_factor])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)
```

- **Quality-factor sweep:** QF ∈ {100, 90, 80, 70, 60, 50, 40, 30} (+ optional downscale 1.0/0.75/0.5).
- **Free supervision for the quality head (made precise):** the image-quality head regresses a **perceptual fidelity target `d = 1 − SSIM(original, degraded) ∈ [0,1]`** (higher = more information lost), computed for free during simulation. We use `1 − SSIM` rather than the raw JPEG quality factor because it is **degradation-type-agnostic** — it captures "unreadability" from blur/lighting too, not just JPEG — so the head generalises beyond the training degradation. It is trained as a **no-reference predictor**: the reference image exists only at training time (via simulation); at deployment the head predicts `d` from the degraded image alone (the TrueImage/ImageQX setup). At decision time, `retake` fires when predicted `d ≥ τ_q`. (Raw QF, or a task-aware "does the disease head still get it right" target, are alternatives — the latter is circular, so it is left as future work.)
- **Generalisation check:** also evaluate on held-out degradation types *not* seen in training (Gaussian blur, brightness/lighting shift) to show the quality head learned "unreadability," not just "JPEG."
- **Retake loop:** a "retake" returns a higher-QF version of the same image (simulating the worker re-shooting); the model reprocesses once. This lets us measure the end-to-end value of the retake action.

---

## 5. Model architecture

### 5.1 Backbone
EfficientNet-B0 (ImageNet-pretrained, **~4.02M params** with the original 1000-class classifier replaced by our three heads; the commonly-cited 5.3M includes that removed head) → feature vector `z ∈ ℝ^1280`. (MobileNetV3-Small/Large as edge comparators.)

### 5.2 Three heads
- **Disease head:** `z_dis = W_dis z` → calibrated `p_dis = softmax(z_dis / T)`. Diagnostic uncertainty `u = 1 − max(p_dis)` (or calibrated entropy / conformal set size).
- **Image-quality head:** `q = σ(w_q·z) ∈ [0,1]` = "unreadable" score; supervised by the known degradation level (§4).
- **Impetiginization head:** `p_imp = σ(w_imp·z)`.

### 5.3 Learnable triage head (the core contribution)
A small MLP fuses the signals into an action distribution (the SharpXR-fusion analogue):

```
a = softmax( MLP([ z ; u ; q ; p_imp ]) ),   a ∈ {retake, treat, refer}
```

**Design choice — rule first, learned head as the upgrade (important).** The paper's *primary* triage mechanism is a **principled cost-sensitive decision rule** (§7): `argmin_a E[cost]` over `{retake, treat, refer}` using the calibrated `p_dis`, the quality score `q`, and `p_imp` under a clinical cost matrix. This needs **no triage labels**, is deterministic and fully defensible, and is itself a complete contribution (the novelty is the *action space + source-aware signals*, not the fusion mechanism). The **learnable head is the ablation/upgrade** on top of it, so the paper survives even if the learned head does not beat the rule.

**Training signal for the learnable head (when used).** PASSION has no triage-action labels, so we supervise with **programmatically-derived oracle actions**: at training time the true class, the impetiginization label, and the *applied* degradation level are all known, so we compute the **cost-optimal action per image** under the cost matrix (severe degradation → `retake`; true-impetiginized → `refer`; confident-correct → `treat`; otherwise → `refer`). The head learns this policy as cost-sensitive classification from the **full feature vector `z`** — its justification over the scalar rule is that it can exploit feature interactions the three scalar signals discard. To avoid circularity (the oracle action depends on model correctness), the "correct/confident" component of the oracle label is computed from a **held-out/teacher pass**, not the model's own training-time predictions. The headline ablation (T6) is therefore **learned head vs. cost rule**; if it does not win, the cost rule is the reported method.

---

## 6. Uncertainty quantification & calibration

- **Calibration:** temperature scaling (Guo et al. 2017) — fit single `T` on the validation split (minimise NLL). Report **ECE** (15 bins), Brier, reliability diagrams.
- **Conformal prediction (primary UQ):** split-conformal prediction sets at risk level α; defer when the set is non-singleton. Chosen because Fayyad et al. 2024 (CMPB) show conformal beats MC-dropout/EDL on skin lesions, and it gives a distribution-free coverage guarantee with a single forward pass (battery-friendly).
- **Shift-aware reporting (RQ4):** recompute ECE and conformal coverage **per QF level and per LOCO fold** — the central robustness test (calibration is known to degrade under shift, Snoek/Ovadia 2019).
- **Single-pass only:** no MC-dropout/ensembles (too costly on a 2 GB phone — itself a reported finding).

---

## 7. Triage decision policy

For each case choose the action minimising expected cost under a clinical cost matrix:

```
if p_imp ≥ τ_imp:           action = REFER          # safety gate (RQ5)
elif q ≥ τ_q:               action = RETAKE         # image unreadable (RQ2/RQ3)
elif u ≤ τ_u (confident):   action = TREAT-as-argmax
else:                       action = REFER          # diagnostic uncertainty
```

- Thresholds `τ` selected on the validation split to satisfy a **safety floor** (error on TREAT cases ≤ ε).
- **Equity (RQ6):** following Cresswell et al. 2025, the equity objective targets **equal referral burden / equal set size** across Fitzpatrick groups and countries, *not* equal coverage.

---

## 8. Loss and training

$$\mathcal{L} = \mathcal{L}^{\text{CE}}_{\text{disease}} + \lambda_1\mathcal{L}^{\text{BCE}}_{\text{imp}} + \lambda_2\mathcal{L}_{\text{quality}} + \lambda_3\mathcal{L}^{\text{cost}}_{\text{triage}}$$

- Disease: class-weighted cross-entropy. Impetiginization: BCE (up-weighted; asymmetric cost). Quality: regression/CE on degradation level. Triage: cost-sensitive action loss (target = cost-optimal action from ground truth).
- Optimiser AdamW, lr 1e-4, weight decay 1e-4, cosine schedule; up to 50 epochs; early stopping on val macro-F1; fixed seeds.
- Degradation applied on-the-fly during training (random QF per image) so the model sees the deployment channel.

---

## 9. On-device deployment

- Export → ONNX → TF SavedModel → **TFLite INT8** (post-training quantization, ~100–200 representative images for calibration).
- Report model size (MB), parameter count, and **latency on a budget Android device (2 GB RAM, ARM CPU)**; confirm single-pass inference.

---

## 10. Evaluation protocol

**Conditions:** (i) clean/in-distribution; (ii) degradation sweep; (iii) LOCO shift.

**Baselines:**
| # | Baseline | Isolates |
|---|---|---|
| B0 | PASSION ResNet-50 (reported) | comparability |
| B1 | EfficientNet-B0, argmax, full coverage | field-default classifier |
| B2 | B1 + fixed-threshold deferral (treat/refer) | deferral without learned fusion / retake |
| B3 | quality filter (TrueImage-style) + classifier, **unfused** | quality and diagnosis not jointly routed |
| B4 | MC-dropout / deep-ensemble selective | heavy uncertainty (deployability cost) |
| **Ours** | TRIDENT (learnable triage head, 3 actions) | the fused, source-aware policy |

**Metrics:**
- *Classification:* macro-F1, balanced accuracy (vs PASSION 0.70).
- *Calibration:* ECE, Brier, reliability — per QF and per LOCO fold.
- *Selective/triage:* risk–coverage curve, AURC, **selective risk @ fixed coverage**, **coverage @ ≤ε risk**, **referrals per 100 patients @ fixed safety** (vs ~41–47% human rate).
- *Retake (RQ3):* retake rate vs QF; accuracy recovery after retake.
- *Safety (RQ5):* impetiginization precision/recall/F1/AUROC.
- *Equity (RQ6):* referral-burden / set-size disparity across Fitzpatrick III–VI and countries.
- *Efficiency:* INT8 size, latency, params.

---

## 11. Ablations (RQ2)
| Variant | Tests |
|---|---|
| argmax, full coverage | base classifier |
| + fixed-threshold deferral (2-action) | value of deferral |
| + temperature/conformal calibration | value of calibration |
| + image-quality head → 3-action (retake) | value of the retake action |
| + impetiginization safety gate | value of the safety policy |
| **learned triage head vs fixed thresholds** | **value of learned fusion (headline ablation)** |

---

## 12. Statistical analysis & reproducibility
- Report mean ± sd over LOCO folds and ≥3 seeds; bootstrap 95% CIs for headline metrics; paired tests (e.g. McNemar / paired bootstrap) for ours-vs-baseline.
- Fixed seeds; exact PASSION split; released code + degradation suite + configs for full reproducibility.

---

## 13. Compute requirements (and the MIRASOL grant)
- PASSION is small (~4.9k images). EfficientNet-B0 fine-tune ≈ 1–3 GPU-hours/run on a single T4/A100. Full study — 4 LOCO folds × variants × ≥3 seeds + QF-sweep *evaluation* (cheap, inference-only) + ablations — realistically **~20–50 GPU-hours total**.
- **Feasible on free tiers:** Kaggle (30 GPU-h/week) or Colab (free/Pro). **The MIRASOL compute grant is not strictly required**, but worth applying for as headroom/insurance (see response). SharpXR ran the comparable workload on a single T4.

---

## 14. Ethics & data governance
- PASSION is open-access (verify exact licence/terms in the repo before any redistribution).
- Any LASUTH data requires LUTH HREC approval; fully anonymised, retrospective, encrypted local storage, no cloud upload. Stands as future work if ethics/timeline slip.

---

## 15. Known limitations (state plainly in the paper)
- Degradation is **simulated**, not real WhatsApp traffic; cross-region shift is **within-PASSION** (LOCO), not true West-African data.
- Impetiginization label is binary and imbalanced (191 cases) — report CIs.
- No human-CHW comparison labels → selective classification, not full learning-to-defer (future work).
