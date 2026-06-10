# Blue-Ocean Analysis — Genuinely Uncontested Territory

**Purpose:** after two deep literature sweeps, separate *pristine* blue ocean (searches return ~nothing) from *light-blue* (machinery exists, your specific deployment-faithful application is open) from *red* (done — apply, don't claim). Then propose the most defensible novel thesis. Compiled 2026-06-08. Companion to `landscape_and_positioning.md`.

---

## 0. Honest framing

Blue ocean is scarce in this space — dermatology AI is a crowded field and almost every *technique* (uncertainty, conformal, fairness, aleatoric/epistemic decomposition, image-quality retake, equalized coverage) already has a precedent, several from 2024–2025. Chasing a technique nobody has used is the wrong move; you'll either find it's taken or that it's untaken for a reason.

The durable blue ocean here is **not a new technique** — it is a **new framing of the deployment problem** plus **one genuinely empty clinical cell**, evaluated on a population (pigmented African paediatric *infectious* disease) that the uncertainty/conformal literature has essentially ignored (it is ~entirely melanoma/dermoscopy/light-skin).

---

## 1. The map: openness verdict per candidate

| Candidate angle | Verdict | Who closes it (if anyone) |
|---|---|---|
| Lightweight TFLite mobile derm app | 🔴 Red | Oztel 2023 |
| Uncertainty/conformal in dermatology (general) | 🔴 Red | Mobiny 2019; SkiNet; Combalia 2020; many |
| Aleatoric/epistemic uncertainty *decomposition* in skin lesions | 🔴 Red | Combalia et al. 2020 (CVPRW); standard since Kendall & Gal 2017 |
| Equalized-coverage conformal *across Fitzpatrick* | 🔴 Red | **Lu et al. 2022 (Fair Conformal Predictors, AAAI)** — on Fitzpatrick17k |
| Conformal + fairness on a foundation model | 🔴 Red | Bhattacharyya et al. 2025 |
| Image-quality assessment + guided *retake* | 🔴 Red | TrueImage 2021; ImageQX 2023 |
| Weighted/Mondrian conformal under covariate shift | 🔴 Red (method) | WCP, group-weighted CP, KMM-CP |
| "Abstention can amplify subgroup disparity" (theory) | 🟡 established theory | Classification-with-abstention-without-disparities (UAI'21); Selective Regression under Fairness (ICML'22) |
| **Equitable referral *burden* under deployment shift, on African paediatric infectious disease** | 🟦 Light blue | machinery (Lu 2022) exists; this reframing + PASSION + degradation/region stress test is open |
| **Uncertainty-*source*-aware 3-action triage (treat / retake / refer)** | 🟦 Light blue | components exist separately; the integrated cost-appropriate action policy is open |
| **Uncertainty/safety-aware secondary-infection (impetiginization) detection** | 🔵 **Pristine** | *no DL/uncertainty work found at all* |

---

## 2. The one pristine cell: uncertainty-aware impetiginization (secondary-infection) flagging

Searches for deep-learning detection of impetiginization / secondary bacterial infection returned **nothing** — only general eczema/psoriasis classifiers and clinical (non-ML) descriptions. Yet:
- PASSION provides the **binary impetiginized label** (191 cases) that **no published model has built a dedicated detector for**, let alone an uncertainty-aware one.
- It is **safety-critical and asymmetric**: missing it → corticosteroid prescribed on a Staph-colonised lesion (60–90% S. aureus colonisation in atopic dermatitis) → harm. This is a textbook case for **cost-sensitive selective prediction**.
- It is a **clean, narrow "first"**: *"the first uncertainty-aware secondary-bacterial-infection safety flag for pigmented paediatric skin."*

This is your bluest water. It is small on its own, but it is the anchor that makes the larger thesis original rather than incremental.

---

## 3. The novel *framing* that ties it together (the real blue ocean)

Existing systems collapse all "I'm not sure" into a single action — *refer to a human*. But in a specialist-scarce setting the decisions form a **cost ladder**, and the system's real job is to route each case to the **cheapest sufficient intervention**:

```
retake photo   <   treat locally (CHW)   <   refer to specialist
 (free, patient)      (cheap, on-site)        (costly: travel to 1-per-million)
```

The unexploited insight: **different *sources* of uncertainty imply different *actions*, and the literature has never mapped them onto this ladder.**

- **Aleatoric / image-quality uncertainty** ("I can't *see* the lesion") → **retake** — a free, patient-side fix. (Quality tools like TrueImage stop here; they never fuse this with diagnosis.)
- **Epistemic / disease-ambiguity uncertainty** ("I see it but don't *know* it") → **refer** — needs a human. (Uncertainty-referral tools like Mobiny stop here; they never separate out the photo problem.)
- **Confident + safe** → **treat locally.**
- **Suspected secondary infection** → **refer (hard safety gate)**, regardless of confidence.

No teledermatology paper disentangles *image-quality aleatoric* from *diagnostic epistemic* uncertainty and routes each to a **cost-distinct action**. That integration — "**triage by uncertainty source**" — is the genuinely novel, deployment-grounded contribution, and it subsumes everything you already have.

### The falsifiable experiment that makes it science (not engineering)
> **Does WhatsApp/JPEG degradation register in the *correct* uncertainty channel?** A safe system should respond to a compressed/blurry photo by raising **aleatoric** uncertainty (→ retake), *not* by silently corrupting **epistemic** confidence (→ dangerous overconfident misdiagnosis). Whether degradation is *detectable in the right channel on pigmented skin* is an open, testable question with a real chance of a surprising (publishable either way) answer.

And the equity twist (riding Lu 2022's machinery into open water):
> **Is the *referral burden* equitable across skin tone and region?** If a naive system defers disproportionately on darker skin / held-out countries, it gives the under-served population the *least* autonomous benefit and the *most* travel burden — inverting the equity goal. Equalized-coverage conformal (Lu 2022) exists, but reframing it as **fair referral burden in a specialist-scarce setting**, on African paediatric infectious disease, under degradation and leave-one-country-out shift, is open.

---

## 4. Recommended blue-ocean thesis

> **"Cheapest Sufficient Action": uncertainty-source-aware triage for pigmented paediatric teledermatology.**
> An on-device system that decomposes predictive uncertainty by source and routes each case to the cheapest adequate action — *retake* (image-quality/aleatoric), *treat locally* (confident), or *refer* (diagnostic/epistemic), with a hard cost-sensitive **impetiginization safety gate** — and demonstrates that (a) degradation correctly triggers retakes rather than silent misdiagnosis, (b) regional shift correctly triggers referrals, and (c) the resulting **referral burden is equitable** across Fitzpatrick subgroups and countries, on PASSION.

**Three contributions, each in genuinely open or near-open water:**
1. **Triage-by-uncertainty-source** (the framing + the treat/retake/refer policy) — novel integration.
2. **The first uncertainty-aware impetiginization safety gate** — pristine cell.
3. **Deployment-faithful equity + robustness evaluation** — referral-burden fairness and uncertainty-channel behaviour under WhatsApp degradation and leave-one-country-out shift, on pigmented African paediatric infectious disease — a population the field has ignored.

This is defensible because no single paper occupies any of the three, and *nobody* occupies their union.

---

## 5. How to fence it off from the nearest competitors (cite these to pre-empt reviewers)

- **Lu et al. 2022** (equalized-coverage conformal across Fitzpatrick) → "we go beyond *equal coverage* to **equal referral burden under deployment shift**, and act on it in a triage policy rather than only reporting set sizes."
- **TrueImage 2021 / ImageQX 2023** (quality → retake) → "we *fuse* image-quality uncertainty with diagnostic uncertainty into a single action policy; quality tools never decide treat-vs-refer."
- **Combalia 2020** (aleatoric/epistemic in dermoscopy) → "we map the *decomposition to cost-distinct actions* (retake vs refer) and tie aleatoric to real image degradation, not dermoscopic noise."
- **Mobiny 2019** (uncertainty referral) → "source-aware (not single-threshold) deferral, on-device, pigmented infectious paediatric skin, with the impetiginization gate."
- **Bhattacharyya 2025 / PanDerm** → "deployment-faithful on-device triage, not fairness *evaluation* or a server-side foundation model."

---

## 6. New references (with DOIs) to add

1. Lu, C., et al. (2022). *Fair Conformal Predictors for Applications in Medical Imaging.* AAAI 2022. `10.48550/arXiv.2109.04392` (equalized coverage on Fitzpatrick17k — the paper to position against).
2. *Conformal Classification with Equalized Coverage for Adaptively Selected Groups* (2024). NeurIPS 2024. `10.48550/arXiv.2405.15106`
3. *Conformal Prediction Sets Can Cause Disparate Impact* (2024). `10.48550/arXiv.2410.01888`
4. Vodrahalli, K., Daneshjou, R., et al. (2021). *TrueImage: A Machine Learning Algorithm to Improve the Quality of Telehealth Photos.* Pacific Symposium on Biocomputing. `10.48550/arXiv.2010.02086`
5. Combalia, M., et al. (2020). *Uncertainty Estimation in Deep Neural Networks for Dermoscopic Image Classification.* CVPR Workshops 2020. (ISIC; aleatoric/epistemic in derm.)
6. *Classification with Abstention but Without Disparities* (2021). UAI 2021. `10.48550/arXiv.2102.12258`
7. *Selective Regression Under Fairness Criteria* (2022). ICML 2022. `10.48550/arXiv.2110.15403`
8. Kendall, A., Gal, Y. (2017). *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* NeurIPS 2017. `10.48550/arXiv.1703.04977` (aleatoric/epistemic foundation).

---

## 7. Bottom line

- **Pristine blue ocean:** only the **impetiginization-uncertainty** cell is truly empty — use it as the anchor "first."
- **The real opportunity** is the **framing**: *triage by uncertainty source / cheapest sufficient action*, which no one has built, plus the **ignored population** (African paediatric infectious disease) and the **deployment-faithful stress tests** (degradation channel + referral-burden equity).
- **Do not** claim to invent uncertainty, conformal, fairness, or aleatoric/epistemic decomposition — those are red. Claim the **integration, the actions, the safety gate, and the population.**
