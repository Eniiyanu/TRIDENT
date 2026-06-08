# Concept Document — Selective, Calibrated Teledermatology for Pigmented Skin

**Target:** MIRASOL 2026 @ MICCAI 2026 · Springer LNCS · 8 pages + 2 references
**Status:** design spec (pre-implementation). Companion to `literature_review.md` (Section 11 = method core) and `sharpxr.pdf` (structural template).

---

## 1. Working titles

- **"Knowing When to Refer: Calibrated Selective Teledermatology for Pigmented Paediatric Skin under Real-World Image Degradation"**
- "Trustworthy on the Edge: Degradation- and Shift-Aware Selective Prediction for Teledermatology in Low-Resource Settings"
- "Defer to the Few: Specialist-Efficient Skin-Disease Triage on Pigmented Skin"

*(Lead candidate is the first. Decide once results are in.)*

---

## 2. One-paragraph thesis (draft abstract seed)

In Sub-Saharan Africa there is roughly one dermatologist per million people, so the practical value of an AI teledermatology tool is not how often it can label a rash but how much scarce specialist time it can safely save. We argue the field measures the wrong thing — forced-choice accuracy on near-clinical images — and instead frame teledermatology as **selective prediction under deployment shift**: a lightweight, on-device model that returns a confident diagnosis only when its **calibrated** uncertainty is low, and otherwise **defers** the case to a specialist. We show that naive classifiers become silently overconfident under the two shifts that actually occur in the field — messaging-app (WhatsApp) JPEG degradation and cross-region population shift — and that a calibrated, cost-sensitive selective policy recovers safety, auto-handling a large fraction of cases at a fixed low error while routing the rest (and all suspected impetiginization, a prescribing-safety hazard) to a human. We evaluate entirely on the open PASSION dataset using a leave-one-country-out shift protocol and a reproducible degradation suite, with an INT8 model that runs on a 2 GB Android phone.

---

## 3. The reframing (the conceptual contribution)

**Old framing (field default + our original plan):** maximize classification accuracy/macro-F1 on the PASSION test split.

**New framing:** maximize **coverage** (fraction of cases auto-handled) subject to a **safety ceiling** (error rate on accepted cases), under realistic deployment conditions. The deliverable to a community health worker (CHW) is a **treat-or-refer** decision, not a class label. Headline metric: *"X% of presentations safely auto-handled at ≤Y% error → each specialist's reach multiplied by ~1/(1−X)."*

---

## 4. Contributions (4, in priority order)

1. **Reframing + evaluation protocol** — teledermatology as risk–coverage under deployment shift, with calibration (ECE) reported across **skin tone × degradation level × region**. (the high-citation, field-shaping part)
2. **Method** — a lightweight, **calibrated selective classifier** with a **cost-sensitive, impetiginization-aware deferral policy** that stays calibrated under degradation and shift. (the technical/derivable part)
3. **Benchmark** — PASSION + a reproducible field-condition degradation suite + **leave-one-country-out** OOD protocol; released as code. (the resource part)
4. **On-device demonstration** — INT8 quantized, single-pass calibrated confidence (no MC-dropout/ensembles) on a 2 GB phone. (efficiency in service of the system)

---

## 5. Method pipeline

```
CHW WhatsApp photo (already JPEG-compressed)
        │
        ▼
[1] Lightweight backbone  (EfficientNet-B0 / MobileNetV3-Small, INT8)
        │   → disease logits z_dis ,  impetiginization logit z_imp
        ▼
[2] Calibration  (temperature scaling, single T on val set)
        │   → honest p_dis = softmax(z_dis / T),  p_imp
        ▼
[3] Deferral policy  (cost-sensitive)
        │   if p_imp ≥ τ_imp           → REFER (safety gate)
        │   elif max p_dis ≥ τ_cov     → TREAT as argmax
        │   else                       → REFER (low confidence)
        ▼
   Output to CHW:  "TREAT as <class>"   or   "REFER to specialist"
```

### 5.1 Backbone
Reuse the lightweight models already in the workbook: **EfficientNet-B0** (primary) and **MobileNetV3-Small/Large** (edge comparators), fine-tuned on PASSION, INT8-quantized via TFLite. Single forward pass (deployability constraint).

### 5.2 Calibration
Post-hoc **temperature scaling** (Guo et al., 2017): fit one scalar $T$ on the validation split to minimize NLL.

$$\hat{p} = \mathrm{softmax}(z / T)$$

Report **Expected Calibration Error**:

$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n}\,\big|\,\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\,\big|$$

(M = 15 bins). Also report Brier score and reliability diagrams. Crucially, **re-measure ECE under each degradation level and each held-out country** (cf. Snoek/Ovadia et al., 2019).

### 5.3 Selective prediction
Confidence score $\kappa(x) = \max_c \hat{p}_c(x)$. Accept if $\kappa \ge \tau_{\text{cov}}$, else defer. Sweep $\tau_{\text{cov}}$ to trace the **risk–coverage curve** (Geifman & El-Yaniv, 2017):

$$\text{coverage} = \frac{1}{n}\sum_i \mathbb{1}[\kappa(x_i)\!\ge\!\tau], \quad \text{selective risk} = \frac{\sum_i \mathbb{1}[\kappa(x_i)\!\ge\!\tau]\cdot \ell(\hat y_i, y_i)}{\sum_i \mathbb{1}[\kappa(x_i)\!\ge\!\tau]}$$

Summarize with **AURC** (area under risk–coverage). Optionally compare a threshold policy vs an end-to-end **SelectiveNet** head (Geifman & El-Yaniv, 2019).

### 5.4 Cost-sensitive deferral & the impetiginization safety gate
Missing impetiginization (→ steroid on bacterial co-infection) is asymmetrically dangerous, so it carries higher misclassification cost (Mozannar & Sontag, 2020). Operationally: a **separate, low threshold $\tau_{\text{imp}}$** forces referral whenever impetiginization is plausible, independent of disease confidence. Frame as minimizing expected clinical cost under a referral budget, with cost matrix weighting impetiginization misses.

---

## 6. Experimental design

### 6.1 Data & splits
PASSION, official **80/20 patient-level split** for the main results. Validation slice carved from train for temperature fitting and threshold selection.

### 6.2 Three evaluation conditions
1. **Clean / in-distribution** — the official test split (sanity + comparability to PASSION baseline).
2. **Degradation suite** — JPEG quality factors {100, 90, 80, 70, 60, 50, 40, 30} (the workbook's `simulate_whatsapp_degradation`), optionally + downscale/blur. The robustness axis.
3. **Leave-one-country-out (LOCO)** — 4 folds: train on 3 countries, test on the held-out one (Madagascar / Guinea / Malawi / Tanzania). Real population/acquisition shift **without needing Nigerian data**. Nigerian/LASUTH set, if it arrives, becomes a 5th external-shift test.

### 6.3 Baselines
| # | Baseline | What it isolates |
|---|---|---|
| B0 | PASSION ResNet-50 (reported) | comparability |
| B1 | EfficientNet-B0, argmax, full coverage, **uncalibrated** | the field-default classifier |
| B2 | B1 + softmax-threshold selective (uncalibrated) | deferral without honest confidence |
| B3 | MC-Dropout / Deep-Ensemble selective | strong-but-heavy uncertainty (deployability cost) |
| **Ours** | EfficientNet-B0 + temp-scaling + cost-sensitive deferral | calibrated, cheap, safe |

### 6.4 Metrics
- **Classification:** macro-F1, balanced accuracy (compare to PASSION 0.70).
- **Calibration:** ECE, Brier, reliability diagrams — *per degradation level and per LOCO fold*.
- **Selective:** risk–coverage curve, AURC, **selective risk @ fixed coverage**, **coverage @ fixed risk** (e.g. coverage achievable at ≤5% error).
- **Clinical:** specialist-workload reduction (= coverage), impetiginization recall at the safety gate.
- **Efficiency:** params, INT8 size (MB), latency on a budget Android device.

---

## 7. Figures & tables (where the rigour lives — the SharpXR lesson)

**Figures**
- **Fig. 1** — System/pipeline diagram (CHW photo → on-device model → calibrated confidence → treat/refer). *(architecture figure, like SharpXR Fig. 1)*
- **Fig. 2** — Risk–coverage curves, ours vs B1–B3, on clean and degraded data. *(the headline)*
- **Fig. 3** — **ECE / reliability vs JPEG quality factor** — naive model diverges, ours stays calibrated. *(the money figure)*
- **Fig. 4** — Calibration / selective risk under LOCO shift (bar per held-out country).
- **Fig. 5** — Qualitative: example treat vs refer cases with confidence (+ optional Grad-CAM, cf. SkiNet).

**Tables**
- **T1** — Main results: macro-F1, balanced acc, ECE, AURC, coverage@5%-risk, size, latency (all models). *(SharpXR Table 1 analogue)*
- **T2** — Degradation robustness: metrics across quality factors. *(SharpXR Table 2/3 analogue)*
- **T3** — LOCO generalization: per-held-out-country.
- **T4** — Per-skin-tone (Fitzpatrick III–VI) selective risk — the fairness cut.
- **T5** — Impetiginization detection (precision/recall/F1/AUROC at the gate).
- **T6** — Ablation.

---

## 8. Ablation study (SharpXR-style)

| Variant | Isolates |
|---|---|
| Argmax, full coverage | base classifier |
| + selective (uncalibrated threshold) | value of deferral alone |
| + temperature scaling | value of calibration |
| + cost-sensitive impetiginization gate | value of the safety policy |
| Full (ours) | combined |

Expected story: each component improves selective risk and/or safety; calibration is what makes deferral trustworthy under shift.

---

## 9. Expected narrative / central finding

> *Uncalibrated models look strong in-distribution but become overconfident under WhatsApp degradation and on held-out countries — they keep cases they should refer, harming safety. A simple, cheap calibration + cost-sensitive deferral recovers safety: it auto-handles the easy majority at a fixed low error, defers the rest and all suspected impetiginization, and degrades gracefully (defers more) as image quality falls — all on a 2 GB phone.*

This is supported by prior evidence (calibration degrades under shift — Snoek/Ovadia 2019; the *Medicina* smartphone-setting drop to 0.81) and is a genuine, non-trivial result rather than a guaranteed-win benchmark number.

---

## 10. LNCS section plan (≈8 pages) — mapped to SharpXR

| § | Content | ~pages |
|---|---|---|
| 1 Introduction | scarcity → "measure referral utility, not accuracy"; contributions | 1 |
| 2 Related Work | condense `comprehensive_literature_review.md`: diversity/PASSION; lightweight; **calibration/selective/deferral** | 1 |
| 3 Method | pipeline, calibration, selective + cost-sensitive deferral, safety gate (eqs from §5) | 1.5 |
| 4 Experiments | data, LOCO, degradation suite, baselines, metrics | 0.75 |
| 5 Results | T1–T6, Fig 2–5, ablation | 2.5 |
| 6 Discussion / Limitations | no real Nigerian data yet; single-pass calibration vs ensembles; future LASUTH external test | 0.5 |
| 7 Conclusion | — | 0.25 |

---

## 11. Risks & mitigations

- **"Calibration under shift recovers safety" doesn't hold strongly** → still a valid, publishable *characterization* result (the failure of naive confidence is itself the finding); LOCO + degradation give multiple shots.
- **Selective gains look marginal** → emphasize the *calibration-under-degradation* figure (Fig. 3) and per-skin-tone safety as primary; risk–coverage as support.
- **Reviewer: "temperature scaling is standard"** → the contribution is the *protocol + the shift/degradation evaluation + cost-sensitive clinical deferral on pigmented skin*, not the calibration primitive. Position explicitly against Mobiny 2019 (no shift, no degradation, dermoscopic light skin, MC-dropout heavy).
- **Learning-to-defer needs human labels** → default to selective classification (no human model needed); mention L2D as future work unless CHW-comparison data appears.

---

## 12. Immediate next actions
1. Reproduce PASSION EfficientNet-B0 baseline on the official split (B1).
2. Implement the degradation suite + LOCO folds.
3. Add temperature scaling + ECE + risk–coverage tooling (a `calibration_demo.py` first, on dummy data).
4. Produce Fig. 3 (ECE vs QF) early — it is the paper's pivot; if it's flat, rethink before investing further.
