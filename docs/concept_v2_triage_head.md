# Concept v2 — The Learnable Triage Head (the MIRASOL-winning shape)

**Target:** MIRASOL 2026 @ MICCAI 2026, Strasbourg · Springer LNCS · 8 pages + 2 references
**Supersedes:** `concept_selective_teledermatology.md` (v1). This version compresses the whole vision into **one SharpXR-isomorphic mechanism** so it fits a workshop paper that *wins*.
**Why this shape:** MIRASOL = *Medical Image Computing in Resource-Constrained Settings*; its named topic pillars include **"improvement in human resources (rapid diagnosis, reporting)"** and **"translation from concept to clinic in RCS."** A triage system that allocates scarce specialist time hits that pillar directly. SharpXR (MIRASOL 2025) won with one crisp mechanism + simulated degradation on a public dataset + one downstream clinical number. We mirror that exactly.

---

## 1. Working names
- **TRIDENT** — *TRIage of DErmatology uNder degradaTion* (lead)
- **SafeRefer** / **DermTriage** / **RouteDerm**

*(Pick after results; a named system reads as a method contribution, like "SharpXR".)*

---

## 2. The one-sentence thesis

> A lightweight, on-device dermatology model with a **learnable triage head** that fuses three signals — diagnostic uncertainty, image-quality uncertainty, and secondary-infection (impetiginization) risk — into a single action: **retake**, **treat-as-X**, or **refer**. Under simulated WhatsApp degradation on PASSION it saves specialist referrals at fixed safety, protects against impetiginization, and behaves equitably across skin tone and country.

---

## 2b. Research Questions

Each RQ maps to a specific experiment/figure, so the paper answers them one by one.

- **RQ1 (Reframing — main).** Can an on-device, calibrated *selective-triage* model reduce specialist referrals for pigmented paediatric skin disease at a fixed safety level, relative to a forced-choice classifier and to the human teledermatology referral rate (~41–47%)? → *risk–coverage, T1, F2.*
- **RQ2 (Source-aware routing — the novelty).** Does routing by *uncertainty source* — separating image-quality (aleatoric) from diagnostic (epistemic) uncertainty into **retake** vs **refer** actions — improve the safety/efficiency trade-off over magnitude-based deferral and fixed thresholds? → *ablation T6.*
- **RQ3 (Degradation — the open question).** Under simulated WhatsApp/JPEG degradation, does degradation manifest as *increased image-quality uncertainty* (correctly triggering retakes) rather than silent over-confident misclassification, and at what quality factor does reliable triage break down? → *F2, F3.*
- **RQ4 (Distribution shift).** Do calibration and triage safety hold under cross-region population shift (leave-one-country-out on PASSION), or does the model become over-confident on unseen populations? → *F4, T3.*
- **RQ5 (Safety gate).** Can a cost-sensitive impetiginization head flag secondary bacterial infection with high enough recall to prevent unsafe local treatment? → *T5.*
- **RQ6 (Equity).** Is the *referral burden* equitable across Fitzpatrick types and countries — i.e., does the policy avoid disproportionately deferring darker-skin / out-of-distribution cases (equal referral burden, not just equal coverage, per Cresswell 2025)? → *T4.*

---

## 3. The SharpXR isomorphism (why it's the winning shape)

| SharpXR (MIRASOL 2025) | TRIDENT (this work) |
|---|---|
| Shared U-Net encoder | Shared **EfficientNet-B0** backbone (INT8, on-device) |
| Decoder A: denoise · Decoder B: edge-preserve | **Head A:** disease (+uncertainty) · **Head B:** image-quality (aleatoric) · **Head C:** impetiginization |
| **Learnable fusion module** (attention over the two decoder outputs) | **Learnable triage head** (fuses the three signals → action) ← *the core novelty* |
| Output = denoised image | Output = **action {retake, treat, refer}** |
| Simulated **Poisson–Gaussian noise** on public CXR | Simulated **WhatsApp JPEG degradation** on PASSION |
| Downstream: pneumonia 88.8→92.5% | Downstream: **referrals ↓ at fixed safety; impetiginization recall held under QF30** |
| 7 baselines · per-noise tables · ablation of fusion | PASSION baseline + variants · per-QF tables · **ablation of the triage head** |
| Single T4, 50 epochs | Single T4/Colab, reproducible on PASSION |

The mapping **"learnable fusion → learnable triage head"** is the crisp, nameable, architecturally-SharpXR-grade contribution. Everything else is supporting evidence.

---

## 4. Contributions (3, focused)

1. **The learnable triage head** — first model to fuse disease-uncertainty + image-quality-uncertainty + infection-risk into a *cost-aware action* (retake / treat / refer). The novelty is the **retake** action: no teledermatology classifier distinguishes *"I can't see it"* (free fix) from *"I don't know it"* (costly referral).
2. **First uncertainty-aware impetiginization safety gate** — a pristine, unaddressed cell; secondary-infection flag with asymmetric cost (prevents corticosteroid-on-infection harm).
3. **First RCS-degradation robustness study on pigmented paediatric skin** — a reproducible WhatsApp-JPEG benchmark on PASSION, with referral-burden equity across Fitzpatrick and leave-one-country-out shift.

---

## 5. Method

### 5.1 Backbone & heads
EfficientNet-B0 → feature vector `z`. Three heads:
- **Disease head:** logits `z_dis` → calibrated `p_dis`. Diagnostic (epistemic-ish) uncertainty `u = 1 − max(p_dis)` (or calibrated entropy / conformal set size).
- **Image-quality head:** scalar `q ∈ [0,1]` = "too degraded to read." **Supervised for free:** because we *simulate* the degradation, the applied quality factor is a ground-truth label — train `q` to predict degradation severity. (This is what makes the *retake* action learnable.)
- **Impetiginization head:** `p_imp = σ(z_imp)`.

### 5.2 The learnable triage head (core)
A small MLP fuses the signals into an action distribution:

$$a = \mathrm{softmax}\big(\mathrm{MLP}([\,z;\,u;\,q;\,p_{\text{imp}}\,])\big),\qquad a\in\{\text{retake},\,\text{treat},\,\text{refer}\}$$

This is the SharpXR-fusion analogue: instead of attention-weighting two images into one output, it learns to weight three uncertainty signals into one *action*. The **learned** fusion is the contribution; fixed hand-tuned thresholds are the ablation baseline.

### 5.3 Losses
$$\mathcal{L} = \mathcal{L}^{\text{CE}}_{\text{disease}} + \lambda_1 \mathcal{L}^{\text{BCE}}_{\text{imp}} + \lambda_2 \mathcal{L}_{\text{quality}} + \lambda_3 \mathcal{L}^{\text{cost}}_{\text{triage}}$$

The triage loss is **cost-sensitive**: each sample's target action is the cost-optimal one under a clinical cost matrix (retake ≪ treat-error ≪ missed-impetiginization), computable at train time from ground truth. Disease loss is class-weighted (fungal 579 > scabies 471 > eczema 414 > others 189).

### 5.4 Degradation simulation (the SharpXR "simulate it" move)
WhatsApp-style pipeline on PASSION: JPEG quality factors `{100,90,80,70,60,50,40,30}` (+ optional downscale/blur), via OpenCV (the workbook's `simulate_whatsapp_degradation`). The applied QF doubles as the supervision signal for the quality head.

### 5.5 The retake loop (simulate-able)
A "retake" costs airtime but returns a higher-quality image (re-sample at a higher QF); the model re-processes once. This lets us *measure* the value of the retake action end-to-end — a clean experiment no prior work runs.

---

## 6. Experiments

- **Data:** PASSION official **80/20 patient-level split**; val slice for calibration + triage-head training.
- **Conditions:** (i) clean; (ii) **degradation sweep** QF 100→30; (iii) **leave-one-country-out** (Madagascar/Guinea/Malawi/Tanzania) for real population shift — no Nigerian data needed (LASUTH = bonus if it arrives).
- **Baselines:**
  | # | Baseline | Isolates |
  |---|---|---|
  | B0 | PASSION ResNet-50 (reported) | comparability |
  | B1 | EfficientNet-B0, argmax, full coverage | field-default classifier |
  | B2 | B1 + fixed-threshold deferral (treat/refer only) | deferral without retake / without learned fusion |
  | B3 | + quality filter (TrueImage/ImageQX-style retake) **separately** | quality and diagnosis *not* fused |
  | **Ours** | TRIDENT (learnable triage head, 3 actions) | the fused, cost-aware policy |
- **Metrics:** disease macro-F1 & balanced acc (vs PASSION 0.70); **referrals per 100 patients at fixed safety (error on treated ≤ ε)**; retake rate & post-retake recovery; impetiginization precision/recall/AUROC; ECE; per-Fitzpatrick referral-burden; INT8 size & latency.

---

## 7. Figures & tables (SharpXR-density)

**Figures**
- **F1** TRIDENT architecture (backbone → 3 heads → learnable triage head → action). *(SharpXR Fig.1 analogue)*
- **F2 (headline)** Referral rate & safety vs JPEG quality factor — ours vs B1–B3. *(the money figure)*
- **F3** Action mix vs QF: degradation should shift mass to **retake**, not silent misclassification.
- **F4** Leave-one-country-out: referral/safety per held-out country.
- **F5** Qualitative: example retake / treat / refer cases.

**Tables**
- **T1** Main: macro-F1, balanced acc, referrals@fixed-safety, ECE, size, latency. *(SharpXR T1 analogue)*
- **T2** Degradation: metrics across QF. *(SharpXR per-noise-level analogue)*
- **T3** Leave-one-country-out.
- **T4** Per-Fitzpatrick (III–VI) referral-burden equity.
- **T5** Impetiginization detection.
- **T6** **Ablation of the triage head** (learned fusion vs fixed thresholds; 2-action vs 3-action) — *the SharpXR fusion-ablation analogue, your most important table*.

---

## 8. Expected central finding

> Under WhatsApp QF30 a naive classifier silently misdiagnoses (overconfident). TRIDENT's quality head detects unviewable images and **requests a retake**, recovering safety, while **referring only the genuinely ambiguous cases** — saving X% of referrals vs naive at matched safety, never missing impetiginization, and keeping referral burden equitable across skin tone and country. The *learned* triage head beats fixed thresholds (T6).

A clean, falsifiable claim, supported by known facts (calibration degrades under shift; ~50% of teledermatology images have quality issues) and a genuine chance of a surprising result.

---

## 9. LNCS section plan (≈8 pages)

| § | Content | ~pp |
|---|---|---|
| 1 Intro | RCS scarcity → triage not classification; MIRASOL human-resources framing; contributions | 1 |
| 2 Related Work | condense `comprehensive_literature_review.md` (incl. competitive-landscape fencing) | 1 |
| 3 Method | backbone, 3 heads, **learnable triage head**, losses, degradation sim (eqs §5) | 1.5 |
| 4 Experiments | data, LOCO, degradation suite, baselines, metrics | 0.75 |
| 5 Results | T1–T6, F2–F5, ablation | 2.5 |
| 6 Discussion/Limitations | simulated (not real) WhatsApp/Nigerian data; future cascade/distillation | 0.5 |
| 7 Conclusion | — | 0.25 |

---

## 10. Deliberately CUT → future work (protects focus)
Foundation-model (PanDerm) distillation · multi-level CHW→GP→specialist cascade · formal capacity-budget optimization · full equity-as-resource-justice treatment · conformal coverage-repair under shift. These are the journal extension / paper #2 — including any of them sinks the 8 pages, exactly as a sprawling SharpXR would have failed.

---

## 11. Risks & mitigations
- **Triage head doesn't beat thresholds (T6 flat)** → still publishable as the *retake-action benchmark*; report the negative ablation honestly (SharpXR-style).
- **Retake value marginal** → emphasize impetiginization safety + degradation-robustness as primary.
- **"Just multi-task learning"** → the contribution is the *cost-aware action fusion incl. retake* + the RCS degradation/equity evaluation on an ignored population, not multi-head per se.
- **Quality head trivially learns QF** → also test on *held-out* degradation types (blur/lighting) not seen in training, to show it generalizes beyond JPEG.

---

## 12. Immediate next actions
1. Reproduce PASSION EfficientNet-B0 baseline on the official split (B1).
2. Build the degradation suite (+ retake loop) and the QF supervision for the quality head.
3. Implement the three heads + learnable triage head; add the cost matrix.
4. Produce **F2 + F3 early** — if degradation does *not* shift action mass toward retake, rethink the quality head before investing further.
