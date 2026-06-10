# Competitive Landscape & Novelty Positioning

**Purpose:** an honest map of what already exists around the "knowing when to refer" thesis, where the real threats are, what survives as genuinely novel, and how to adjust the method/positioning accordingly. Compiled 2026-06-08 from a deep literature sweep. Companion to `concept_selective_teledermatology.md` and `literature_review.md`.

---

## 0. The honest verdict (read this first)

**Every individual ingredient of your plan already exists somewhere in dermatology AI.** Lightweight TFLite apps, uncertainty estimation, conformal prediction, fairness across skin tone, image-quality handling, domain adaptation, African dark-skin infectious-disease models, and dermatology foundation models have all been published — several in 2024–2025. The earlier review made the gap look wider than it is.

**But the specific *intersection* you target is still unoccupied**, and a few differentiators are robust to scrutiny. The novelty is **not any single technique** — it is the combination of: deployment-faithful **triage framing** (workload vs safety) + **calibration/selective prediction under degradation *and* cross-region shift** + **on-device** + **pigmented African *paediatric infectious* disease (PASSION)** + the **impetiginization safety gate**. No paper occupies that cell.

**Two consequences:**
1. You should **upgrade the uncertainty method from plain temperature scaling to conformal prediction** (details in §4) — it is now the field-standard tool for exactly this goal and strengthens, rather than duplicates, the closest competitor.
2. You must **position explicitly** against ~6 specific papers (§3), or a reviewer who knows this literature will see the work as incremental.

---

## 1. Map of prior work by theme

| Theme | Key prior work | What they did | What they did **not** do (your opening) |
|---|---|---|---|
| Lightweight mobile derm app | **Oztel et al. 2023** `10.1002/aisy.202300211` | Small nets → TFLite → Android camera app | No calibration, deferral, degradation, or pigmented/African skin |
| Uncertainty + referral (closest precedent) | **Mobiny et al. 2019** `10.3390/jcm8081241` | MC-dropout risk-aware classifier; 90% acc referring 35% | Dermoscopic cancer, light skin, in-distribution, research HW |
| Uncertainty + explainability | **SkiNet 2022** `10.1371/journal.pone.0276836` | MC-dropout + saliency for lesions | Cancer/dermoscopic; no shift/degradation/on-device |
| **Conformal prediction + fairness** (closest on method) | **Bhattacharyya, Pal, Chakraborti 2025** `10.1007/s13755-025-00412-z` (arXiv 2503.23819) | Conformal UQ on **DermFoundation** to evaluate fairness across demographics, with coverage guarantee | **Fairness *evaluation* only** — no triage/deferral system, no degradation, no on-device, ISIC-style not African paediatric |
| Conformal prediction (trustworthy lesions) | **Empirical Validation of Conformal Prediction…** arXiv `2312.07460` | Validates conformal sets on skin lesions | Cancer; no African skin, shift, or deployment |
| Uncertainty under distribution shift | **Multi-criterion / ensemble UQ for skin-cancer OOD** medRxiv `10.1101/2025.08.20.25334101` | OOD detection across 5 countries, melanoma | Cancer/dermoscopic; detection not triage; not on-device |
| Skin tone + OOD detection | **IBM Research, ISBI 2024** (skin-tone representation & OOD) | Effect of skin-tone representation on OOD detectors | Evaluation study; no deferral system or deployment |
| Image quality in teledermatology | **ImageQX 2023** `10.1089/tmj.2022.0405` | CNN flags bad framing/lighting/blur/low-res; ~50% of patient images have quality issues | Quality *assessment* (ask retake) ≠ robustness of diagnosis under compression; not African; no uncertainty/triage |
| Dermatology foundation model | **PanDerm (Nature Medicine 2025)** `10.1038/s41591-025-03747-y` (arXiv 2410.15038) | 2M-image multimodal FM; +16.5% non-dermatologist clinical-photo dx across 128 conditions | **Large, not on-device**; not African-paediatric-infectious-focused; no degradation/triage framing |
| African dark-skin infectious-disease DL | **Skin-NTD pilot 2023** `10.1371/journal.pntd.0011230` | DL on 5 skin NTDs (Buruli, leprosy, mycetoma, **scabies**, yaws), 1,709 images, W. Africa, Fitzpatrick IV+ | Different disease set; no uncertainty/deferral; no degradation/on-device |
| Human African teledermatology | **Africa Teledermatology Project 2015** `10.1016/j.jaad.2015.02.1119` | 1,229 human consultations; ~53–59% treatable remotely, ~41–47% need in-person | Human, not AI — but gives a **real-world referral-rate anchor** for your triage metric |
| Domain adaptation/generalization for skin | arXiv `2412.00702`, `2409.00873` (2024) | Active domain adaptation / equitable transfer | Lesion datasets; not PASSION; not uncertainty-driven triage |

**On PASSION specifically:** I found **no published follow-up** applying uncertainty, calibration, selective prediction, deferral, or domain-generalization *on PASSION*. That precise intersection appears genuinely open — your strongest factual claim.

---

## 2. What this means — the three uncomfortable truths

1. **"Uncertainty/conformal in dermatology" is taken.** You cannot frame the contribution as "we bring uncertainty/selective prediction to skin disease." Bhattacharyya 2025 and others got there. Frame it as **deployment-faithful triage on pigmented African paediatric skin under real-world shift** — much narrower and defensible.
2. **The foundation-model elephant (PanDerm).** A reviewer will ask "why not just use PanDerm?" You need a crisp answer: PanDerm is a large server-side model, evaluated on (largely) cancer/lesion and general clinical photos, not built for 2 GB phones, WhatsApp degradation, or African paediatric infectious disease + triage. **Opportunity:** *distil* PanDerm into your on-device model (foundation-model → edge) as an extra contribution that turns the threat into a strength.
3. **Almost all uncertainty/conformal derm work is cancer/melanoma/dermoscopic.** Your **common infectious paediatric disease on clinical (non-dermoscopic) pigmented skin** is a real, underexplored differentiator. Lean on it.

---

## 3. The closest competitors — position against these explicitly

- **Bhattacharyya, Pal & Chakraborti (2025)** — *Conformal UQ to evaluate predictive fairness of a foundation model.* The nearest methodological cousin. **Your differentiation:** they *evaluate fairness*; you *build a triage system* that acts on the uncertainty (defer/treat), and you add degradation, cross-region shift, on-device, and a clinical workload metric — on African paediatric infectious disease, not ISIC lesions.
- **Mobiny et al. (2019)** — closest *referral* precedent (refer 35%, 90% acc). **Your differentiation:** calibration *under shift/degradation*, conformal coverage guarantee, on-device single-pass (vs their MC-dropout), pigmented skin, impetiginization safety gate.
- **PanDerm (2025)** — the capability ceiling. **Your differentiation:** on-device, African paediatric infectious, deployment-faithful evaluation; optionally distil from it.
- **Skin-NTD pilot (2023)** — proves African dark-skin clinical infectious-disease DL works (and overlaps on scabies). **Your differentiation:** PASSION's common conditions, uncertainty-driven triage, degradation, on-device. Use it as feasibility evidence, not a competitor.
- **ImageQX (2023)** — quality assessment. **Your differentiation/synergy:** they ask for a retake on bad *quality*; you defer on diagnostic *uncertainty*. You can cite the 50%-bad-image statistic as motivation and note your system handles degradation rather than just rejecting it.
- **Oztel et al. (2023)** — the mobile-app precedent your *original* plan duplicated; now a one-line contrast.

---

## 4. Strategic adjustment: adopt conformal prediction

The biggest method takeaway from this sweep: **the field has moved from temperature-scaling/MC-dropout toward conformal prediction for trustworthy derm**, because it gives a **distribution-free coverage guarantee** — exactly the property a referral system needs. Instead of "confidence ≥ τ," conformal prediction lets you say *"with 90% guarantee the true class is in this set; defer when the set is not a singleton."*

Why this strengthens your paper:
- **Rigorous triage:** "refer the non-singleton cases" gives a *guaranteed* error rate on accepted cases — a stronger claim than threshold-on-softmax.
- **Cheap & on-device-friendly:** conformal calibration is post-hoc and single-pass (no ensembles/MC-dropout) — consistent with your efficiency story.
- **Engages the closest competitor on its own terms** while clearly differentiating (they evaluate fairness; you build a degradation- and shift-robust on-device triage system).
- **The novel empirical question becomes sharper:** *does conformal coverage hold under WhatsApp degradation and leave-one-country-out shift?* (Conformal guarantees assume exchangeability, which shift breaks — so testing/repairing conformal coverage under shift on pigmented skin is a genuine, publishable contribution.)

**Recommendation:** make conformal prediction the primary uncertainty mechanism, keep temperature scaling + ECE as a calibration baseline, and frame the headline result around **coverage validity under degradation and shift**. Update `concept_selective_teledermatology.md` §5.2–5.3 accordingly.

---

## 5. The defensible novelty (updated one-line gap)

> No prior work delivers an **on-device, calibrated/conformal selective-prediction triage system** for **pigmented Sub-Saharan African paediatric *infectious* skin disease (PASSION)** whose **referral validity is tested and maintained under the two deployment shifts that actually occur — WhatsApp-style JPEG degradation and cross-region population shift (leave-one-country-out)** — with a **cost-sensitive impetiginization safety gate**, benchmarked on a clinically meaningful **specialist-workload-vs-safety** metric anchored to real teledermatology referral rates.

Every clause is needed to escape an existing paper. Drop "African/PASSION" → Bhattacharyya/Mobiny territory. Drop "under shift/degradation" → ordinary selective prediction. Drop "on-device" → PanDerm/foundation work. Drop "infectious paediatric" → cancer/melanoma work. The conjunction is the contribution.

---

## 6. New references to add to the review (with DOIs)

1. Oztel, I., Yolcu, G., Şahin, V. H. (2023). *Deep Learning-Based Skin Diseases Classification using Smartphones.* Advanced Intelligent Systems. `10.1002/aisy.202300211`
2. Bhattacharyya, S., Pal, U., Chakraborti, T. (2025). *Conformal uncertainty quantification to evaluate predictive fairness of foundation AI model for skin lesion classes across patient demographics.* Health Information Science and Systems. `10.1007/s13755-025-00412-z` (arXiv 2503.23819)
3. *Empirical Validation of Conformal Prediction for Trustworthy Skin Lesions Classification* (2023). arXiv. `10.48550/arXiv.2312.07460`
4. Yan, S., et al. (2025). *A Multimodal Vision Foundation Model for Clinical Dermatology (PanDerm).* Nature Medicine. `10.1038/s41591-025-03747-y` (arXiv 2410.15038)
5. *ImageQX / Explainable Image Quality Assessments in Teledermatological Photography* (2023). Telemedicine and e-Health. `10.1089/tmj.2022.0405`
6. Lipoff, J. B., Cobos, G., Kaddu, S., Kovarik, C. L. (2015). *The Africa Teledermatology Project: A retrospective case review of 1229 consultations from sub-Saharan Africa.* JAAD. `10.1016/j.jaad.2015.02.1119`
7. *Deep learning for AI-based diagnosis of skin-related neglected tropical diseases: a pilot study* (2023). PLOS Neglected Tropical Diseases. `10.1371/journal.pntd.0011230`
8. *Multi-criterion / ensemble uncertainty estimation improves skin-cancer distribution-shift detection and malignancy prediction* (2025). medRxiv preprint. `10.1101/2025.08.20.25334101`
9. *Evaluating the Impact of Skin Tone Representation on Out-of-Distribution Detection Performance in Dermatology* (2024). IBM Research, ISBI 2024. *(DOI to confirm.)*

*(Brings the review to ~34 references — still within the LNCS 2-page allowance.)*

---

## 7. Recommended next moves
1. **Decide on conformal prediction** as the primary method (§4). If yes, I update the concept doc's method section and figures (coverage-validity-under-shift becomes the headline).
2. **Add the PanDerm-distillation option** to the contributions, or at minimum the "why not PanDerm" rebuttal paragraph.
3. **Anchor the triage metric** to the Africa Teledermatology Project's ~41–47% in-person-referral rate — gives reviewers a human benchmark for "how much can AI safely auto-handle."
4. Fold the §6 references into `literature_review.md` (new sub-section: *Competitive landscape — uncertainty, conformal, foundation models, and African teledermatology*).
