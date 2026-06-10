# Literature Review — Nigeria-Ready Teledermatology (MIRASOL 2026)

> Initial annotated literature review for the lightweight skin-disease-AI project on the PASSION dataset.
> Each entry: full citation + DOI, problem/motivation, methods, key findings, limitations, and **relevance to our project**.
> Compiled 2026-06-08. Figures quoted are from the source papers; verify exact numbers against the PDF before citing in the manuscript.

---

## Reading order

1. **PASSION** — your dataset and baseline (read first, it defines everything you benchmark against).
2. **Fitzpatrick17k** & **SCIN** — how the field builds and labels diverse/real-world skin datasets.
3. **Equity & Generalizability review** & **Skin-tone label granularity** — your fairness framing.
4. **Knowledge distillation** & **Mobile-acquired images** — lightweight/mobile method landscape.
5. **JPEG compression studies** — grounding for the WhatsApp-degradation novelty.
6. **EfficientNet** & **MobileNetV3** — your backbone citations.

---

## 1. PASSION for Dermatology — the core dataset

**Citation.** Gottfrois, P., et al. *PASSION for Dermatology: Bridging the Diversity Gap with Pigmented Skin Images from Sub-Saharan Africa.* MICCAI 2024.
**DOI:** `10.1007/978-3-031-72384-1_66` · Preprint: arXiv `2411.04584`

**Problem / motivation.** Africa has fewer than one dermatologist per million people, yet a large share of the paediatric population has untreated skin disease. Existing AI dermatology models are trained mostly on light skin (Fitzpatrick I–III) and generalize poorly to pigmented skin. PASSION is built as the first open dataset to close this gap for Sub-Saharan Africa.

**Methods / dataset construction.**
- **Scale:** 1,653 patients → 4,901 images, collected 2020–2023.
- **Countries:** Madagascar (985 cases), Guinea (384), Malawi (261), Tanzania (23).
- **Conditions:** four categories — eczema, fungal, scabies, others (44 conditions total), with ICD-10/11 coding.
- **Impetiginization:** a separate **binary label** (191 cases, ~11.5%) because impetigo co-occurs with the primary conditions.
- **Skin types:** Fitzpatrick IV–VI dominant (Guinea mostly VI; Madagascar/East Africa III–VI). Paediatric-skewed age; slightly male-skewed (56–65%).
- **Capture:** mobile phones (teledermatology-like). Cleaning was algorithmic + expert manual verification; anonymization via inpainting/cropping.
- **Split:** stratified **80/20 at the patient level** (prevents leakage — use this exact split).
- **Baseline model:** transfer-learned **ResNet-50** (ImageNet), dropout + BN + new head, weighted cross-entropy, Adam, 5-fold CV on the dev set.

**Key results.**
- Overall **balanced accuracy ≈ 0.70** for condition classification.
- **Impetigo detection F1 ≈ 0.63** (precision 0.52, sensitivity 0.79).
- **Subject-level** (majority vote per patient) drops to ~0.64 — about 6% lower than image-level. *Report both.*
- Per-Fitzpatrick balanced accuracy: III 0.72, IV 0.66, V 0.70, VI 0.73 → ~7% spread.
- Multi-centre training matters: 2 centres 0.61 ± 0.05 vs all-3 0.68 ± 0.01.
- Age generalization is fragile: adolescent-only training generalizes poorly (0.43).

**Limitations.** No West African data (our gap). Modest absolute accuracy. Subject-level performance notably lower than image-level. Baseline is intentionally simple — explicit room for stronger architectures.

**Relevance to us.** This is the spine of the project. It gives the exact split, the baseline numbers to beat, the impetiginization label we build a head on, and the per-country/per-Fitzpatrick reporting template. The "no West Africa / simple baseline / no mobile deployment" gaps are precisely our contributions.

---

## 2. Fitzpatrick17k — measuring accuracy across skin tone

**Citation.** Groh, M., et al. *Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology with the Fitzpatrick 17k Dataset.* CVPR ISIC Workshop 2021.
**DOI:** `10.48550/arXiv.2104.09957`

**Problem / motivation.** Asks directly: *how does skin-condition classification accuracy vary across skin colour?* Public datasets underrepresent dark skin and rarely carry Fitzpatrick labels.

**Methods.** 16,577 clinical images from two dermatology atlases, 114 conditions; human annotators assigned Fitzpatrick types. Trained a DNN to classify all 114 conditions and analysed accuracy by Fitzpatrick type. Also compared algorithmic skin-tone estimation (individual typology angle, ITA) against human labels.

**Key findings.** Models are **most accurate on the skin types they were trained on** — training composition directly drives accuracy disparities. The dataset is heavily imbalanced toward lighter skin.

**Limitations.** Atlas images (not consumer/teledermatology). Light-skin imbalance constrains evaluation on dark skin — the very population we care about.

**Relevance to us.** The methodological precedent for **per-Fitzpatrick reporting** and the canonical citation for "models underperform on under-represented skin tones." Motivates why a Sub-Saharan-trained model (PASSION) matters and frames our cross-regional generalization analysis.

---

## 3. SCIN — crowdsourced real-world dermatology images

**Citation.** Ward, A., et al. *Crowdsourcing Dermatology Images with Google Search Ads: Creating a Real-World Skin Condition Dataset for AI Development.* Annals of Family Medicine, 2024.
**DOI:** `10.1370/afm.22.s1.6186` · Preprint: arXiv `2402.18545` · Data: github.com/google-research-datasets/scin

**Problem / motivation.** Clinical datasets lack diversity and real-world (consumer-camera) disease representation. SCIN tests a novel acquisition route.

**Methods.** Google Search ads (Mar–Nov 2023) invited US users searching skin terms to submit images + symptoms + demographics with informed consent. Dermatologists curated, de-identified, and labelled. Provides **estimated Fitzpatrick (eFST) and Monk Skin Tone (eMST)** labels.

**Key findings.** 10,408 images from 5,033 contributors; >97.5% usable. Median 22 submissions/day. Dermatologist label confidence correlated with completeness of patient-provided context. Younger/female/over-represented vs US population; ~32.6% non-White.

**Limitations.** US-only; self-selected sample; consumer photos vary in quality; not paediatric-focused.

**Relevance to us.** Strong precedent for (a) **telemedicine-quality, non-dermoscope images** being viable for AI, (b) attaching **skin-tone metadata** (Monk scale is a good complement to Fitzpatrick for our V–VI population), and (c) the idea that **accompanying context improves label reliability** — relevant to a CHW-facing tool.

---

## 4. Equity & Generalizability of AI for Skin-Lesion Diagnosis — systematic review

**Citation.** *Equity and Generalizability of Artificial Intelligence for Skin-Lesion Diagnosis Using Clinical, Dermoscopic, and Smartphone Images: A Systematic Review and Meta-Analysis.* Medicina, 61(12):2186, 2025.
**DOI:** `10.3390/medicina61122186` · Open access: PMC12735087

**Problem / motivation.** Aggregates evidence on whether derm-AI is equitable across skin tones and generalizable across image modalities (clinical / dermoscopic / smartphone).

**Methods.** Systematic review + meta-analysis of **18 studies** (11 melanoma-focused, 7 mixed benign–malignant), >70,000 test images, published 2020–2025. Pooled accuracy via bivariate HSROC and random-effects AUROC; stratified by Fitzpatrick group and by clinical setting/device.

**Key findings (verified from the paper).**
- Overall: pooled sensitivity **0.91** (95% CI 0.74–0.97), specificity **0.64** (0.47–0.78); **HSROC AUROC 0.88** (0.84–0.92).
- **Skin-tone equity gap:** Fitzpatrick **I–III AUROC 0.89 vs IV–VI 0.82** — a consistent **~7-point gap (Δ = −0.07, p < 0.01)**.
- **Modality/setting generalization:** specialist 0.90 → community 0.85 → **smartphone 0.81** (steady degradation toward real-world capture).
- Root cause: light-skin-dominant training repositories.
- Recommendations: dataset diversification (more IV–VI), **mandatory external validation across devices/settings**, routine fairness auditing with subgroup reporting, and **human-in-the-loop** deployment.

**Limitations.** Melanoma/lesion-cancer focus (not infectious paediatric disease); heterogeneity across pooled studies; dark-skin estimates rest on fewer studies.

**Relevance to us.** The quantitative backbone of our **Introduction/Motivation**: the ~7-point dark-skin AUROC gap and the smartphone-setting drop (0.81) directly justify (a) a Sub-Saharan-trained model, (b) our WhatsApp-degradation benchmark, and (c) external validation on Nigerian data + per-Fitzpatrick fairness reporting. Their four recommendations essentially describe our method.

---

## 5. Skin-Tone Label Granularity — performance & fairness

**Citation.** Shah, P., Sankhe, D., Rashid, M., et al. *The Impact of Skin Tone Label Granularity on the Performance and Fairness of AI-Based Dermatology Image Classification Models.* FAIMI 2025 (Fairness of AI in Medical Imaging), Springer LNCS 15976.
**DOI:** `10.1007/978-3-032-05870-6_14` — **now peer-reviewed/Scopus-indexed** (A. King group, KCL; preprint arXiv 2509.11184). MICCAI-affiliated workshop, so venue-relevant too.

**Problem / motivation.** Does the *granularity* of skin-tone labels (6-point Fitzpatrick vs merged groups vs Monk) affect accuracy and fairness? The Fitzpatrick scale is finer for light skin, which may itself bias training.

**Methods.** DenseNet-161 benign/malignant classifiers on **Fitzpatrick17k** (1,746 filtered images, FST grouped 1/2, 3/4, 5/6) + **DDI** (364 images, same 3 groups). Experiment 1: FST-specific vs balanced-mixed models. Experiment 2: merge categories (reduce granularity) and observe effect.

**Key findings.** **FST-specific models beat a single balanced model across all groups** and reduce disparities. **Merging categories hurts performance.** Authors argue Fitzpatrick measures UV susceptibility (not tone) and is light-biased; recommend the **Monk scale**.

**Limitations.** Small filtered datasets; binary (benign/malignant) task, not multi-condition; separate-model-per-group is costly to deploy.

**Relevance to us.** Informs **how we stratify and label skin tone** for our V–VI-heavy West African data, and warns against collapsing PASSION's III–VI into coarse bins. Supports reporting fairness metrics and possibly adopting Monk alongside Fitzpatrick.

---

## 6. Knowledge Distillation for Lightweight Skin-Cancer Classification

**Citation.** *Knowledge Distillation Approach for Skin Cancer Classification on Lightweight Deep Learning Model.* Healthcare Technology Letters, 12(1):e12120, 2025.
**DOI:** `10.1049/htl2.12120`

**Problem / motivation.** Large CNNs are impractical on mobile/IoT/embedded medical devices. Goal: keep accuracy while shrinking the model enough for low-power deployment.

**Methods.** Teacher→student distillation with soft targets + hard labels (two-loss objective). Datasets: **HAM10000** (10,015 dermoscopic images, 7 classes) and **ISIC2019** (25,331, 8 classes), augmented to balance classes (~1,200/class). Custom student: **0.29M parameters** (10 conv + 5 pool + 3 FC), 224×224 RGB — vs 13–25M-param teachers.

**Key findings.** Distilled 0.29M student reaches **~88.6–89.0% (HAM10000)** and **~81–83% (ISIC2019)**; paired t-test shows no significant gap vs teachers on ISIC2019 (p=0.146). Concludes the tiny model is deployable on resource-constrained devices.

**Limitations.** Dermoscopic (not clinical/smartphone) images; cancer task, not infectious paediatric disease; absolute accuracy below teachers on HAM10000.

**Relevance to us.** Distillation is a credible **alternative or complement to INT8 quantization** for our budget-Android target, and a useful comparison point: we can argue quantized EfficientNet-B0/MobileNetV3 achieves similar size goals on *clinical* images. Good "related work" on lightweight derm models.

---

## 7. Toward Accessible Dermatology — mobile-acquired images

**Citation.** Newaz, A., Ishti, M. M., Azam, A. Z. M. A., Adib, A. U. R. *Toward Accessible Dermatology: Skin Lesion Classification Using Deep Learning Models on Mobile-Acquired Images.* arXiv, 2025.
**DOI:** `10.48550/arXiv.2509.04800`

**Problem / motivation.** Diagnosis in low-resource settings needs models that work on **mobile-camera** images across many conditions.

**Methods.** Curated a >50-category dataset of mobile-acquired images; benchmarked multiple architectures (CNNs vs Transformers); added Grad-CAM for interpretability.

**Key findings.** **Transformers — especially the Swin Transformer — outperform CNNs** by capturing global context. Grad-CAM highlights clinically relevant regions.

**Limitations.** Preprint (not peer-reviewed); Transformers are heavier than our mobile target; dataset not Africa-specific.

**Relevance to us.** Directly comparable framing (mobile images, resource-limited, interpretability). Its Swin>CNN result is a **counterpoint we must address**: justify our CNN choice on **latency/size/INT8-friendliness** for 2GB-RAM ARM devices, and consider Grad-CAM in our CHW-facing output. Good for the "why lightweight CNN, not Transformer" discussion.

---

## 8. JPEG compression & deep learning — grounding the WhatsApp novelty

Two complementary references for the degradation-robustness contribution.

**8a. Review.** *Using Compressed JPEG and JPEG2000 Medical Images in Deep Learning: A Review.* Applied Sciences, 14(22):10524, 2024.
**DOI:** `10.3390/app142210524`
- Surveys how JPEG/JPEG2000 compression affects medical-DL classifiers. Reports cases where models are largely **invariant** to moderate compression, but accuracy loss grows with aggressive quality factors (e.g. ~13% accuracy loss noted at one operating point). Key mitigation: **train on compressed images** (and stability training using original+distorted pairs) to improve robustness.
- *Relevance:* the survey that frames our QF 90→30 benchmark and motivates compression-augmented training as a defence.

**8b. Empirical.** *Compression Helps Deep Learning in Image Classification.* Entropy, 23(7):881, 2021.
**DOI:** `10.3390/e23070881`
- Counter-intuitive finding: choosing among multiple JPEG-compressed versions can **improve** Top-1 accuracy (HRS: +5.6% Top-1 at ~8× compression on ImageNet) because aggressive quantization removes more background than foreground energy, yielding cleaner feature maps. An 11-branch parallel CNN over compressed variants gives smaller gains (~0.4% Top-1).
- *Relevance:* nuances the naive "compression always hurts" story. Useful in Discussion: WhatsApp compression is not uniformly harmful, and there may be a quality sweet-spot — our benchmark can find the **minimum reliable QF** rather than assuming monotonic decay.

**Caveat for both:** most evidence is on ImageNet/radiology, not pigmented clinical skin — our PASSION+WhatsApp benchmark is the contribution that fills this exact gap.

---

## 9. Backbone architectures (method citations)

**9a. EfficientNet.** Tan, M., Le, Q. V. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
**DOI:** `10.48550/arXiv.1905.11946`
- **Compound scaling** balances depth/width/resolution with one coefficient. EfficientNet-B0 (~5.3M params) is the NAS-designed baseline of the family; B7 hits 84.3% ImageNet Top-1 while being 8.4× smaller / 6.1× faster than the prior best. Strong transfer learning.
- *Relevance:* justifies **EfficientNet-B0** as our primary backbone — high accuracy-per-parameter, transfer-friendly, INT8-quantizable.

**9b. MobileNetV3.** Howard, A., et al. *Searching for MobileNetV3.* ICCV 2019.
**DOI:** `10.48550/arXiv.1905.02244`
- Hardware-aware **NAS + NetAdapt** tuned for mobile CPUs. Two variants: **Large** (high-resource) and **Small** (low-resource). vs MobileNetV2: Large +3.2% accuracy / −15% latency; Small +4.6% accuracy / −5% latency on ImageNet.
- *Relevance:* justifies **MobileNetV3-Large/Small** as our ultra-lightweight comparators for the lowest-end Nigerian devices; the Small variant targets 2GB-RAM phones.

---

## 10. Nigerian paediatric skin-disease epidemiology (motivation / external-validity)

These ground the "why Nigeria, why these four conditions" argument and the claim that West African disease patterns differ from PASSION's East/Southern African data. All DOIs verified except where noted.

**10a. Lagos (South-West).** Ayanlowo, O., Puddicombe, O., Gold-Olufadi, S. *Pattern of skin diseases amongst children attending a dermatology clinic in Lagos, Nigeria.* Pan African Medical Journal, 29:162, 2018.
**DOI:** `10.11604/pamj.2018.29.162.14503`
- n = 6,373 children. Categories: **infections 26.1%**, **eczematous 24.9%**, infestations 13.6%, papulosquamous 8.0%, bullous 3.7%. Top individual diagnoses: atopic dermatitis 15.1%, papular urticaria 10.2%, **tinea capitis 8.1%** (~half of fungal infections). Eczema predominates in under-5s; infections peak in infants/adolescents.
- *Relevance:* largest paediatric series; anchors the SW-Nigeria disease mix and the infection+eczema dominance that matches PASSION's four categories.

**10b. Kano (North-West).** Yahya, A. *Pattern of pediatric skin disorders in Murtala Muhammad Specialist Hospital Kano, Nigeria.* Acta Biomedica, 91(4), 2020.
**DOI:** `10.23750/abm.v91i4.8727`
- n = 338 (0–14 y). **Infections/infestations 48.2%**, inflammatory 39.3%. Top five: **tinea capitis 15.5%**, atopic eczema 13.0%, miliaria 11.2%, papular urticaria 6.8%, **impetigo 6.5%**.
- *Relevance:* Northern Nigeria, higher infection burden; explicitly lists **tinea capitis, eczema, scabies, and impetigo** — directly mirroring PASSION's labels (incl. our impetiginization head).

**10c. Benin City (South-South).** Ukonu, B. A., Eze, E. U. *Pattern of Skin Diseases at University of Benin Teaching Hospital, Benin City, Edo State, South-South Nigeria: A 12-Month Prospective Study.* Global Journal of Health Science, 4(3):148, 2012.
**DOI:** `10.5539/gjhs.v4n3p148`
- n = 755 new patients. **Eczematous dermatitis 20.9% (most common)**, papulosquamous 9.0%, fungal 7.9%, HIV-related 7.9%, viral 7.6%. (All-ages, not paediatric-only.)
- *Relevance:* South-South zone; confirms eczema-leads pattern and flags **HIV co-presentation** (7.9%) — relevant to secondary infection / impetiginization context.

**10d. Enugu (South-East).** Emodi, I. J., Ikefuna, A. N., Uchendu, U., Duru, U. A. *Skin diseases among children attending the outpatient clinic of the University of Nigeria Teaching Hospital, Enugu.* African Health Sciences, 10(4), 2010.
**DOI:** not assigned — cite via PMID 21416038 / PMCID PMC3052811.
- n = 1,506 children with skin disease (of 16,337 seen). **Pyoderma 29.81%**, non-specific dermatitis 24.17%, **scabies 13.55%**, allergic dermatitis 13.21%, superficial mycoses 13.15%. 33% referred to specialists; 48.4% of referrals were non-specific dermatitis — flagged as a **diagnostic-training gap** among non-specialists.
- *Relevance:* South-East zone; the "non-specialists misdiagnose / over-refer" finding is the clearest published justification for a **CHW-facing decision-support tool** — our deployment target.

**Cross-zone synthesis for the manuscript.** Across all four geopolitical zones the dominant burden is **infections (esp. tinea capitis), eczema/atopic dermatitis, scabies, and impetigo/pyoderma** — exactly PASSION's categories — but the *ranking* shifts by zone (eczema-led in SW/SS/SE clinics vs infection-led in Kano/Enugu paediatrics). This intra-Nigeria variation, plus HIV co-presentation and the non-specialist diagnostic gap, is the empirical basis for (a) needing West African validation and (b) a CHW-oriented referral output.

---

## 11. Calibration, selective prediction & learning-to-defer (NEW — the reframed method core)

> Added after the project pivoted from "classify African skin" to **"knowing when to refer": a calibrated, degradation- and shift-aware selective classifier that defers uncertain/high-risk cases to a scarce specialist.** These papers supply the machinery (calibration, risk–coverage, deferral) and, crucially, the dermatology precedents proving the framing is publishable.

### 11.1 Calibration and uncertainty under distribution shift

**11a. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017.
**DOI:** `10.48550/arXiv.1706.04599` (PMLR v70).
- Shows modern deep nets are systematically **overconfident**, and that **temperature scaling** (a single scalar on the logits) is a simple, strong fix. Foundational — this is the method you'll actually run, and the canonical citation for ECE + temperature scaling.

**11b. Snoek, J., Ovadia, Y., Fertig, E., Lakshminarayanan, B., et al. (2019).** *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift.* NeurIPS 2019.
**DOI:** `10.48550/arXiv.1906.02530`.
- The key evidence for your thesis: **post-hoc calibration degrades under dataset shift**, and naive confidence becomes untrustworthy exactly when inputs drift. Directly motivates measuring calibration **across WhatsApp degradation and leave-one-country-out shift** — i.e., your central experiment.

### 11.2 Selective prediction (the "reject option") and learning-to-defer

**11c. Geifman, Y., El-Yaniv, R. (2017).** *Selective Classification for Deep Neural Networks.* NeurIPS 2017.
**DOI:** `10.48550/arXiv.1705.08500`.
- Formalises the **risk–coverage trade-off** for deep nets — the curve your headline figure is built on. The reference for "abstain on low confidence" and reporting risk at a chosen coverage.

**11d. Geifman, Y., El-Yaniv, R. (2019).** *SelectiveNet: A Deep Neural Network with an Integrated Reject Option.* ICML 2019.
**DOI:** `10.48550/arXiv.1901.09192` (PMLR v97).
- End-to-end training of a model that jointly learns to **predict and to abstain** at a target coverage. The architectural alternative to threshold-based deferral; cite as the option you compare against / build on.

**11e. Mozannar, H., Sontag, D. (2020).** *Consistent Estimators for Learning to Defer to an Expert.* ICML 2020.
**DOI:** `10.48550/arXiv.2006.01862`.
- The principled **learning-to-defer** framework via a consistent **cost-sensitive** surrogate loss — and their worked example is *chest-X-ray triage*, i.e. medical routing to an expert. This underpins your **cost-sensitive deferral policy** (impetiginization = high-cost miss → forced referral). The richer extension if CHW/expert-comparison labels are obtainable; otherwise cite as the principled basis for the cost weighting.

### 11.3 Uncertainty foundations (cite briefly as methods)

**11f. Gal, Y., Ghahramani, Z. (2016).** *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning (MC Dropout).* ICML 2016.
**DOI:** `10.48550/arXiv.1506.02142`.
**11g. Lakshminarayanan, B., Pritzel, A., Blundell, C. (2017).** *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017.
**DOI:** `10.48550/arXiv.1612.01474`.
- The two standard ways to get an uncertainty estimate beyond raw softmax. Note the deployment tension: **MC dropout = many forward passes; ensembles = many models** — both costly on a 2 GB phone, which is itself a finding (cheap single-pass calibrated confidence is what's deployable). Cite to justify your lightweight choice.

### 11.4 Uncertainty & referral in dermatology (the precedents that prove it publishes)

**11h. Mobiny, A., Singh, A., Nguyen, H. V. (2019).** *Risk-Aware Machine Learning Classifier for Skin Lesion Diagnosis.* Journal of Clinical Medicine, 8(8):1241.
**DOI:** `10.3390/jcm8081241`.
- **The closest precedent to your thesis.** A Bayesian (MC-dropout) skin classifier that refers high-uncertainty cases to dermatologists, achieving **90% accuracy while referring only 35% of cases** — exactly the "specialist-workload vs safety" framing. Your differentiators: pigmented African skin, on-device/quantized, **calibration under WhatsApp degradation and regional shift** (they test neither), and the impetiginization safety gate.

**11i. Singh, R. K., Gorantla, R., Allada, S. G. R., Narra, P. (2022).** *SkiNet: A deep learning framework for skin lesion diagnosis with uncertainty estimation and explainability.* PLoS One, 17(10):e0276836.
**DOI:** `10.1371/journal.pone.0276836`.
- Uncertainty (MC dropout + test-time augmentation) **plus** saliency explainability (Grad-CAM/XRAI) for skin lesions. Relevant to a trustworthy CHW-facing output that pairs a referral decision with a visual rationale.

**11j. *Quantifying Uncertainty of Deep Neural Networks in Skin Lesion Classification.*** MICCAI 2019 UNSURE Workshop.
**DOI:** `10.1007/978-3-030-32689-0_6`.
- Selective classification + risk–coverage on skin lesions, presented at a MICCAI workshop — venue-matched precedent that this exact contribution type belongs at MICCAI.

**Common limitation across 11h–11j (your opening):** all use dermoscopic/lighter-skin lesion-cancer data, in-distribution, on research hardware — **none** address pigmented African skin, messaging-app degradation, regional shift, or on-device deployment. That gap is your paper.

---

## 12. Foundational datasets, competitive landscape & RCS works (Scopus-indexed)

> Added during the Scopus-focused deep sweep. These are all published in Scopus-indexed venues (journals, or IEEE/Springer/AAAI/PMLR/NeurIPS/World-Scientific proceedings). Concise relevance notes; full citations in the Master Reference List below.

### 12.1 Foundational datasets & reviews
- **Esteva et al. (2017), *Nature*** `10.1038/nature21056` — the landmark "dermatologist-level" CNN (129,450 images). The origin point of derm-AI; cite as the field's starting line and the light-skin-data baseline our work corrects.
- **Tschandl et al. (2018), HAM10000, *Scientific Data*** `10.1038/sdata.2018.161` — the dominant dermoscopic benchmark (10,015 images). Cite to contrast *dermoscopic cancer* (what the field optimises) with our *clinical infectious paediatric* setting.
- **Daneshjou et al. (2022), DDI, *Science Advances*** `10.1126/sciadv.abq6147` — diverse, pathology-confirmed dark-skin set; SOTA models drop **27–36% ROC-AUC** on dark skin, recovered by fine-tuning. The cleanest quantitative proof of the dark-skin gap — a core motivation citation alongside the *Medicina* review.
- **Choy et al. (2023), *npj Digital Medicine*** `10.1038/s41746-023-00914-8` — systematic review of DL for skin-disease diagnosis/monitoring. Use for the Related-Work overview sentence.

### 12.2 Competitive landscape — mobile, conformal, foundation models
- **Oztel et al. (2023), *Advanced Intelligent Systems*** `10.1002/aisy.202300211` — small-net → TFLite → Android derm app. The mobile-classifier precedent our *original* plan duplicated; now a one-line contrast (no calibration/deferral/degradation/pigmented skin).
- **Lu et al. (2022), Fair Conformal Predictors, *AAAI*** `10.1609/aaai.v36i11.21459` — equalized-coverage conformal across **Fitzpatrick** on lesion data. The paper to position against: we go beyond *equal coverage reporting* to *equal referral burden under deployment shift*, acted on in a triage policy.
- **Bhattacharyya et al. (2025), *Health Information Science & Systems*** `10.1007/s13755-025-00412-z` — conformal UQ to *evaluate fairness* of a foundation model (DermFoundation) across demographics. Closest methodological cousin; differs in that it evaluates, not deploys/triages, and ignores degradation/on-device.
- **Combalia et al. (2020), *CVPR Workshops (IEEE)*** `10.1109/CVPRW50498.2020.00380` — MC-sampling aleatoric/epistemic uncertainty on ISIC; detects OOD/hard cases. The decomposition precedent; we map the *sources to cost-distinct actions* (retake vs refer), which they do not.
- **Yan et al. (2025), PanDerm, *Nature Medicine*** `10.1038/s41591-025-03747-y` — 2M-image multimodal foundation model; +16.5% non-dermatologist clinical-photo dx. The "why not PanDerm?" elephant: large/server-side, not African-paediatric-infectious, not on-device — and a future distillation target.

### 12.3 Teledermatology, image quality & African clinical context
- **Vodrahalli et al. (2021), TrueImage, *PSB (World Scientific)*** `10.1142/9789811232701_0021` — ML telehealth photo-quality + guided **retake**; rejects ~50% sub-par images. The quality-retake precedent; we *fuse* quality with diagnostic uncertainty into one action policy (they stop at retake).
- **ImageQX (2023), *Telemedicine and e-Health*** `10.1089/tmj.2022.0405` — image-quality CNN; **~50% of patient images have quality issues**. The statistic that motivates the degradation problem and the retake action.
- **Lipoff et al. (2015), Africa Teledermatology Project, *JAAD*** `10.1016/j.jaad.2015.02.1119` — 1,229 human consultations; **~41–47% needed in-person referral**. The real-world human referral-rate anchor for our triage metric.
- **Skin-NTD pilot (2023), *PLOS Neglected Tropical Diseases*** `10.1371/journal.pntd.0011230` — DL on 5 skin NTDs (incl. **scabies**), 1,709 images, West Africa, Fitzpatrick IV+. Proves African dark-skin clinical infectious-disease DL is feasible; feasibility evidence, not a competitor.
- **Kendall & Gal (2017), *NeurIPS*** — foundational aleatoric/epistemic decomposition; cite as the basis for the source-aware uncertainty in our triage head.

### 12.4 Conformal prediction in dermatology & the equity of prediction sets (newly added; were preprints, now published)
- **Fayyad, Alijani & Najjaran (2024), *Computer Methods and Programs in Biomedicine*** `10.1016/j.cmpb.2024.108231` — empirically validates that **conformal prediction outperforms MC-dropout and evidential deep learning** for uncertainty on pigmented skin lesions across diverse test conditions. The strongest published evidence that conformal prediction is the right UQ tool for our triage head — **directly supports the v2 method choice.** Strong Scopus journal (CMPB).
- **Cresswell, Kumar, Sui & Belbahri (2025), *Conformal Prediction Sets Can Cause Disparate Impact*, ICLR 2025 (Spotlight)** (arXiv 2410.01888) — **a finding that changes our equity design:** providing prediction sets can cause disparate impact, and *equalizing coverage actually increases it* — equalizing **set sizes** across groups lowers it. Implication: our referral-burden-equity metric should target **equal set size / equal referral burden**, not equal coverage (this also sharpens the contrast with Lu et al. 2022). Top-tier venue (ICLR Spotlight; confirm Scopus indexing — ICLR coverage varies).

---

## Master Scopus-Indexed Reference List (≥25)

> All entries below are in Scopus-indexed venues. **J** = journal, **C** = indexed conference/workshop proceedings (IEEE/Springer-LNCS/AAAI/PMLR/NeurIPS/World-Scientific). Verify current indexing for items marked ⚠ before camera-ready.

| # | Citation | Venue (type) | DOI |
|---|---|---|---|
| 1 | Esteva et al. 2017, *Dermatologist-level classification of skin cancer with DNNs* | Nature (J) | 10.1038/nature21056 |
| 2 | Tschandl et al. 2018, *HAM10000* | Scientific Data (J) | 10.1038/sdata.2018.161 |
| 3 | Groh et al. 2021, *Fitzpatrick17k* | CVPR Workshops, IEEE (C) | arXiv 2104.09957 — confirm IEEE Xplore DOI |
| 4 | Daneshjou et al. 2022, *Disparities in Dermatology AI (DDI)* | Science Advances (J) | 10.1126/sciadv.abq6147 |
| 5 | Gottfrois et al. 2024, *PASSION* | MICCAI, Springer LNCS (C) | 10.1007/978-3-031-72384-1_66 |
| 6 | Ward et al. 2024, *SCIN* | Annals of Family Medicine (J) | 10.1370/afm.22.s1.6186 |
| 7 | Choy et al. 2023, *DL image analyses for skin disease (review)* | npj Digital Medicine (J) | 10.1038/s41746-023-00914-8 |
| 8 | (2025) *Equity & Generalizability of AI for Skin-Lesion Dx* | Medicina (J) | 10.3390/medicina61122186 |
| 9 | Yan et al. 2025, *PanDerm* | Nature Medicine (J) | 10.1038/s41591-025-03747-y |
| 10 | Tan & Le 2019, *EfficientNet* | ICML, PMLR (C) | arXiv 1905.11946 |
| 11 | Howard et al. 2019, *MobileNetV3* | ICCV, IEEE (C) | 10.1109/ICCV.2019.00140 |
| 12 | (2025) *Knowledge Distillation for Lightweight Skin Cancer* | Healthcare Technology Letters (J) | 10.1049/htl2.12120 |
| 13 | Oztel et al. 2023, *DL Skin Disease Classification using Smartphones* | Advanced Intelligent Systems (J) | 10.1002/aisy.202300211 |
| 14 | (2024) *Compressed JPEG/JPEG2000 in DL: A Review* | Applied Sciences (J) | 10.3390/app142210524 |
| 15 | (2021) *Compression Helps DL in Image Classification* | Entropy (J) | 10.3390/e23070881 |
| 16 | Guo et al. 2017, *On Calibration of Modern NNs* | ICML, PMLR (C) | arXiv 1706.04599 |
| 17 | Snoek/Ovadia et al. 2019, *Can You Trust Your Model's Uncertainty?* | NeurIPS (C) | arXiv 1906.02530 |
| 18 | Geifman & El-Yaniv 2017, *Selective Classification for Deep NNs* | NeurIPS (C) | arXiv 1705.08500 |
| 19 | Geifman & El-Yaniv 2019, *SelectiveNet* | ICML, PMLR (C) | arXiv 1901.09192 |
| 20 | Mozannar & Sontag 2020, *Consistent Estimators for Learning to Defer* | ICML, PMLR (C) | arXiv 2006.01862 |
| 21 | Gal & Ghahramani 2016, *Dropout as a Bayesian Approximation* | ICML, PMLR (C) | arXiv 1506.02142 |
| 22 | Lakshminarayanan et al. 2017, *Deep Ensembles* | NeurIPS (C) | arXiv 1612.01474 |
| 23 | Kendall & Gal 2017, *What Uncertainties Do We Need…* | NeurIPS (C) | arXiv 1703.04977 |
| 24 | Mobiny et al. 2019, *Risk-Aware ML Classifier for Skin Lesion Dx* | J. Clinical Medicine (J) | 10.3390/jcm8081241 |
| 25 | Combalia et al. 2020, *Uncertainty Estimation in DNNs for Dermoscopy* | CVPR Workshops, IEEE (C) | 10.1109/CVPRW50498.2020.00380 |
| 26 | Singh et al. 2022, *SkiNet* | PLoS One (J) | 10.1371/journal.pone.0276836 |
| 27 | (2019) *Quantifying Uncertainty of DNNs in Skin Lesion Classification* | MICCAI UNSURE, Springer LNCS (C) | 10.1007/978-3-030-32689-0_6 |
| 28 | Lu et al. 2022, *Fair Conformal Predictors for Medical Imaging* | AAAI (C) | 10.1609/aaai.v36i11.21459 |
| 29 | Bhattacharyya et al. 2025, *Conformal UQ for Predictive Fairness* | Health Information Science & Systems (J) | 10.1007/s13755-025-00412-z |
| 30 | Vodrahalli et al. 2021, *TrueImage* | Pacific Symp. Biocomputing, World Scientific (C) | 10.1142/9789811232701_0021 |
| 31 | (2023) *ImageQX / Explainable Image Quality in Teledermatology* | Telemedicine and e-Health (J) | 10.1089/tmj.2022.0405 |
| 32 | Lipoff et al. 2015, *Africa Teledermatology Project* | JAAD (J) | 10.1016/j.jaad.2015.02.1119 |
| 33 | (2023) *DL for skin-related neglected tropical diseases* | PLOS Neglected Tropical Diseases (J) | 10.1371/journal.pntd.0011230 |
| 34 | Ayanlowo et al. 2018, *Paediatric skin diseases, Lagos* | Pan African Medical Journal (J) | 10.11604/pamj.2018.29.162.14503 |
| 35 | Yahya 2020, *Paediatric skin disorders, Kano* | Acta Biomedica (J) | 10.23750/abm.v91i4.8727 |
| 36 | ⚠ Ukonu & Eze 2012, *Skin diseases, Benin City* | Global J. Health Science (J) | 10.5539/gjhs.v4n3p148 |
| 37 | ⚠ Emodi et al. 2010, *Skin diseases in children, Enugu* | African Health Sciences (J) | no DOI; PMID 21416038 |
| 38 | Shah et al. 2025, *Skin Tone Label Granularity & Fairness* | FAIMI, Springer LNCS 15976 (C) | 10.1007/978-3-032-05870-6_14 |
| 39 | Fayyad et al. 2024, *Empirical Validation of Conformal Prediction for Skin Lesions* | Computer Methods & Programs in Biomedicine (J) | 10.1016/j.cmpb.2024.108231 |
| 40 | Cresswell et al. 2025, *Conformal Prediction Sets Can Cause Disparate Impact* | ICLR Spotlight (C) ⚠ | arXiv 2410.01888 (OpenReview; verify Scopus) |

**Now resolved (were preprints, now confirmed peer-reviewed/Scopus):** #38 granularity → FAIMI/Springer LNCS; #39 conformal validation → CMPB journal; #40 disparate impact → ICLR 2025 Spotlight.

**Still preprints — replace/verify before camera-ready (2):** Newaz et al. mobile-acquired (arXiv 2509.04800); multi-criterion uncertainty for skin-cancer OOD (medRxiv 2025.08.20.25334101).

*(Note: the NeurIPS/ICML/IEEE/PMLR rows list the open-preprint arXiv ID for convenience; the **proceedings** versions are Scopus-indexed — cite the proceedings, not arXiv, in the manuscript.)*

---

## 13. Structured Digest — Contribution · Methodology · Gap (all 40 works)

> Uniform per-paper summary. *C* = contribution, *M* = methodology, *G* = gap/limitation (the opening it leaves for us). Numbering matches the Master Reference List.

### Foundational datasets & reviews
**1. Esteva et al. 2017 (Nature).** *C:* first "dermatologist-level" CNN, igniting derm-AI. *M:* single CNN (Inception-v3) fine-tuned on 129,450 clinical+dermoscopic images; vs 21 dermatologists. *G:* light-skin, cancer-centric data; no uncertainty/deployment; no dark-skin validation.
**2. Tschandl et al. 2018 — HAM10000 (Scientific Data).** *C:* the dominant dermoscopic benchmark (10,015 imgs, 7 classes). *M:* multi-source curation + histopath/expert confirmation. *G:* dermoscopic (not clinical/phone), light-skin, lesion-cancer only.
**3. Groh et al. 2021 — Fitzpatrick17k (CVPRW).** *C:* benchmark + method to measure accuracy across skin tone. *M:* 16,577 atlas images, 114 conditions, human Fitzpatrick labels; DNN per-FST analysis. *G:* atlas (not telederm) images; light-skin imbalance; no deployment/uncertainty.
**4. Daneshjou et al. 2022 — DDI (Science Advances).** *C:* clearest quantitative proof of the dark-skin gap. *M:* 656 pathology-confirmed diverse-tone clinical images; SOTA models drop 27–36% AUROC, recovered by fine-tuning. *G:* small; cancer-focused; not paediatric/infectious; no triage.
**5. Gottfrois et al. 2024 — PASSION (MICCAI).** *C:* first open Sub-Saharan paediatric dataset (+ impetiginization label). *M:* 4,901 imgs/1,653 patients, 4 categories, phone-captured; ResNet-50 baseline, balanced-acc 0.70, impetigo F1 0.63; 80/20 patient split. *G:* no West Africa; simple baseline; no quantization, degradation, uncertainty, or referral design. **← our base.**
**6. Ward et al. 2024 — SCIN (Annals of Family Medicine).** *C:* crowdsourced real-world consumer-image dataset with tone labels. *M:* Google-Ads recruitment, 10,408 imgs, dermatologist + eFST/eMST labels. *G:* US-only, not paediatric; no model/triage.
**7. Choy et al. 2023 (npj Digital Medicine).** *C:* systematic review of DL for skin-disease dx/monitoring. *M:* PRISMA synthesis. *G:* descriptive; confirms cancer/light-skin skew; no RCS focus. Use for Related-Work overview.
**8. *Equity & Generalizability* 2025 (Medicina).** *C:* the field's quantitative equity meta-analysis. *M:* 18 studies, >70k imgs, HSROC; AUROC 0.88; **I–III 0.89 vs IV–VI 0.82 (Δ0.07, p<0.01); smartphone setting 0.81.** *G:* cancer/lesion-focused; prescribes (not builds) human-in-the-loop + external validation. **← our motivation.**
**9. Yan et al. 2025 — PanDerm (Nature Medicine).** *C:* large multimodal derm foundation model; +16.5% non-dermatologist clinical-photo dx. *M:* self-supervised pretrain on 2M imgs, 4 modalities. *G:* large/server-side, not on-device; not African-paediatric-infectious; no triage. **← "why not PanDerm" + distillation target.**

### Lightweight / mobile / efficient
**10. Tan & Le 2019 — EfficientNet (ICML).** *C:* compound scaling; B0 ~5.3M params. *M:* NAS baseline + depth/width/resolution scaling. *G:* generic ImageNet; not derm/uncertainty. Backbone citation.
**11. Howard et al. 2019 — MobileNetV3 (ICCV).** *C:* mobile-CPU-optimized nets (Large/Small). *M:* hardware-aware NAS + NetAdapt. *G:* generic; edge-comparator citation.
**12. Knowledge Distillation 2025 (Healthcare Tech. Letters).** *C:* 0.29M-param student ≈ teacher on skin cancer. *M:* teacher→student soft-target distillation on HAM10000/ISIC2019. *G:* dermoscopic cancer, light skin; no uncertainty/deployment. Distillation precedent.
**13. Oztel et al. 2023 (Advanced Intelligent Systems).** *C:* TFLite Android skin-classification app. *M:* small pretrained nets → best→TFLite → camera app. *G:* no calibration/deferral/degradation; not pigmented/African. **← the mobile precedent we differentiate from.**

### Image-degradation robustness
**14. *JPEG/JPEG2000 in DL: Review* 2024 (Applied Sciences).** *C:* survey of compression effects on medical DL. *M:* literature synthesis. *G:* not dermatology/pigmented; motivates train-on-compressed. **← grounds the degradation benchmark.**
**15. *Compression Helps DL* 2021 (Entropy).** *C:* compression can *raise* accuracy (+5.6% top-1 @ ~8×). *M:* highest-rank selector + parallel multi-branch CNN on ImageNet. *G:* ImageNet, not skin; shows non-monotonic effect → find the *minimum reliable QF*.

### Calibration / uncertainty / selective prediction / deferral
**16. Guo et al. 2017 (ICML).** *C:* modern nets are over-confident; temperature scaling fixes it. *M:* ECE analysis + 1-param logit scaling. *G:* in-distribution only (see #17). **← the calibration tool we use.**
**17. Snoek/Ovadia et al. 2019 (NeurIPS).** *C:* calibration degrades under dataset shift. *M:* large benchmark across shift types. *G:* not medical/derm; motivates our degradation+LOCO calibration test. **← core to the thesis.**
**18. Geifman & El-Yaniv 2017 (NeurIPS).** *C:* selective classification / risk–coverage for deep nets. *M:* softmax-response & MC-dropout selection; SGR. *G:* generic vision; no clinical cost/deployment. **← the risk–coverage figure.**
**19. Geifman & El-Yaniv 2019 — SelectiveNet (ICML).** *C:* end-to-end predict-and-abstain at target coverage. *M:* 3-head architecture. *G:* generic; no shift/cost. Architectural alternative to compare.
**20. Mozannar & Sontag 2020 (ICML).** *C:* consistent cost-sensitive learning-to-defer. *M:* surrogate loss generalizing cross-entropy; CXR-triage example. *G:* needs expert-decision labels. **← basis for cost-sensitive deferral / safety gate.**
**21. Gal & Ghahramani 2016 — MC Dropout (ICML).** *C:* dropout as Bayesian uncertainty. *M:* multiple stochastic forward passes. *G:* many passes → costly on-device. Justifies single-pass choice.
**22. Lakshminarayanan et al. 2017 — Deep Ensembles (NeurIPS).** *C:* simple strong uncertainty via ensembles. *M:* train N models, average. *G:* N× compute/memory → infeasible on 2GB phone. Justifies cheap calibration.
**23. Kendall & Gal 2017 (NeurIPS).** *C:* aleatoric vs epistemic uncertainty decomposition. *M:* Bayesian DL with learned observation noise. *G:* not mapped to clinical actions. **← basis for source-aware triage head.**

### Uncertainty / conformal / fairness in dermatology
**24. Mobiny et al. 2019 (J. Clinical Medicine).** *C:* closest referral precedent — 90% acc referring 35%. *M:* MC-dropout Bayesian classifier + entropy threshold. *G:* dermoscopic cancer, light skin, in-distribution, heavy MC-dropout; no degradation/shift/on-device. **← nearest competitor.**
**25. Combalia et al. 2020 (CVPRW).** *C:* aleatoric/epistemic uncertainty detects hard/OOD lesions. *M:* MC-sampling on ISIC 2018/19. *G:* both sources → single "review" action; dermoscopic. **← we map sources to distinct actions.**
**26. Singh et al. 2022 — SkiNet (PLoS One).** *C:* uncertainty + explainability pipeline. *M:* Bayesian MultiResUNet + MC-dropout/TTA + Grad-CAM/XRAI. *G:* lesion-focused; no shift/deployment/triage. Trustworthy-output precedent.
**27. *Quantifying Uncertainty* 2019 (MICCAI UNSURE).** *C:* selective classification + risk–coverage on skin lesions at MICCAI. *M:* uncertainty thresholds on lesion data. *G:* cancer/lesion, in-distribution. Venue-matched precedent.
**28. Lu et al. 2022 (AAAI).** *C:* equalized-coverage conformal across Fitzpatrick. *M:* group APS/RAPS on Fitzpatrick17k. *G:* reports coverage, doesn't act/triage; in-distribution; **and equalizing coverage may worsen impact (see #40).** **← position against.**
**29. Bhattacharyya et al. 2025 (Health Info Sci & Systems).** *C:* conformal UQ to evaluate FM fairness across demographics. *M:* conformal sets on DermFoundation + F1 sampling. *G:* evaluates, doesn't deploy/triage; no degradation/on-device; ISIC-style. **← closest method cousin.**
**38. Shah et al. 2025 — Granularity (FAIMI/LNCS).** *C:* FST label granularity affects fairness/perf. *M:* DenseNet-161 on Fitzpatrick17k+DDI, merged FST groups. *G:* binary cancer task, small; recommends Monk scale. Informs our tone-labelling.
**39. Fayyad et al. 2024 (Comp. Methods Programs Biomed.).** *C:* conformal prediction beats MC-dropout & EDL for skin-lesion UQ. *M:* CP vs MCD vs EDL on 3 medical datasets. *G:* lesion/in-distribution; no degradation/shift/on-device. **← published backing for our conformal choice.**
**40. Cresswell et al. 2025 — Disparate Impact (ICLR Spotlight).** *C:* prediction sets can cause disparate impact; **equal coverage worsens it, equal set-size helps.** *M:* theory + human-subject experiments. *G:* general (not derm). **← redefines our equity metric to equal referral burden, not equal coverage.**

### Teledermatology, image quality & African clinical context
**30. Vodrahalli et al. 2021 — TrueImage (PSB).** *C:* telehealth photo-quality scoring + guided retake. *M:* segmentation + quality CNN; rejects ~50% poor images. *G:* quality only — never fused with diagnostic uncertainty into one action. **← the retake precedent we fuse.**
**31. ImageQX 2023 (Telemedicine & e-Health).** *C:* explainable image-quality assessment; ~50% of patient images have quality issues. *M:* CNN trained on 26,635 dermatologist-rated photos. *G:* assessment only; not African; no diagnosis/triage. Motivates degradation + retake.
**32. Lipoff et al. 2015 — Africa Teledermatology Project (JAAD).** *C:* real human teledermatology baseline; ~41–47% need in-person. *M:* retrospective review of 1,229 consults. *G:* human, no AI. **← referral-rate anchor for our metric.**
**33. Skin-NTD pilot 2023 (PLOS NTD).** *C:* DL feasible for African dark-skin clinical infectious disease. *M:* CNN on 1,709 imgs, 5 NTDs (incl. scabies), Côte d'Ivoire/Ghana, FST IV+. *G:* different disease set; no uncertainty/deferral/degradation. Feasibility evidence.

### Nigerian paediatric epidemiology
**34. Ayanlowo et al. 2018 — Lagos (PAMJ).** *C:* largest SW-Nigeria paediatric series. *M:* n=6,373; infections 26.1%, eczema 24.9%, tinea capitis 8.1%. *G:* single-centre, descriptive. Motivation.
**35. Yahya 2020 — Kano (Acta Biomedica).** *C:* NW-Nigeria paediatric pattern. *M:* n=338; infections/infestations 48.2%; impetigo 6.5%. *G:* small, single-centre. Mirrors PASSION labels incl. impetigo.
**36. Ukonu & Eze 2012 — Benin City (GJHS).** *C:* SS-Nigeria pattern; eczema-led (20.9%), HIV 7.9%. *M:* n=755 prospective, all-ages. *G:* not paediatric-only; ⚠ verify Scopus currency.
**37. Emodi et al. 2010 — Enugu (Afr. Health Sci.).** *C:* SE-Nigeria; pyoderma 29.8%, scabies 13.6%; non-specialist over-referral. *M:* n=1,506 with skin disease. *G:* old; no DOI. **← justifies CHW-facing tool.**

---

## Synthesis — how these map to our four contributions

| Our contribution | Supporting / contrasting papers |
|---|---|
| Lightweight quantized classifier | EfficientNet (9a), MobileNetV3 (9b), Knowledge distillation (6), Mobile-acquired (7) |
| WhatsApp degradation benchmark | JPEG review (8a), Compression-helps (8b) — *no prior work on pigmented clinical skin = our gap* |
| Impetiginization detection head | PASSION (1) provides the label; no prior dedicated detection head = our gap |
| Cross-regional (West Africa) generalization & fairness | PASSION (1), Fitzpatrick17k (2), Equity review (4), Label granularity (5), SCIN (3) |

## Open items before writing the manuscript
- [x] Confirm exact pooled accuracy numbers in the **Equity review (4)** — verified via PMC12735087 (AUROC 0.88; I–III 0.89 vs IV–VI 0.82; smartphone 0.81).
- [x] Verify the **DOI for paper 8b** (Compression Helps Deep Learning) — `10.3390/e23070881` (Entropy 23(7):881, 2021).
- [x] Add **Nigerian paediatric epidemiology** papers (Lagos/Kano/Benin/Enugu) — added as Section 10 with verified DOIs.
- [ ] Decide whether to adopt the **Monk Skin Tone scale** alongside Fitzpatrick (per papers 3 & 5).
- [ ] Source a DOI/stable citation for the **Enugu paper (10d)** if the journal later assigned one (currently PMID/PMCID only).
- [x] Compile a **Scopus-indexed master reference list (≥25)** — done: 37 works (Section 12 + Master Reference List), with non-Scopus preprints flagged for replacement.
- [ ] Confirm the **IEEE Xplore DOI for Fitzpatrick17k** (CVPRW 2021) and cite the proceedings (not arXiv) in the manuscript.
- [ ] Replace the 5 flagged **preprints** with peer-reviewed versions if/when published, or drop them.
