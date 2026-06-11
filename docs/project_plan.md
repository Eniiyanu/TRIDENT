# TRIDENT — Master Project Plan (start → finish)

**Project:** TRIDENT — *uncertainty-source-aware selective triage for pigmented paediatric teledermatology in resource-constrained settings.*
**Target:** MIRASOL 2026 Workshop @ MICCAI 2026, Strasbourg · Springer LNCS, 8 pages + 2 references.
**Submission deadline:** 15 July 2026 (AoE) · **Camera-ready:** 3 September 2026.
**This file is the single source of truth for *what to do next*.** It links out to the deep docs rather than repeating them:
[methodology.md](methodology.md) (how) · [concept_v2_triage_head.md](concept_v2_triage_head.md) (the winning shape + RQs) · [abstract_draft.md](abstract_draft.md) (the story) · [guide.md](guide.md) (older v1 workbook — useful code/epidemiology, but the *classifier* framing is superseded by TRIDENT).

> **Reading note.** Where this plan and `guide.md` disagree (e.g. "dual head" vs "three heads + triage head", "5 classes" vs "4 classes"), **this plan is correct** — it reflects the v2 TRIDENT design and the verified dataset. `guide.md` should eventually be reconciled or archived (see §11, open items).

---

## 0. The project in one paragraph

In Sub-Saharan Africa there is roughly one dermatologist per million people, so the clinically useful job of an AI teledermatology tool is **triage** — deciding which cases a frontline worker can treat and which must reach a scarce specialist — not labelling every rash. TRIDENT is a lightweight, on-device model that adds a **learnable triage head**: it fuses three signals — diagnostic uncertainty, image-quality uncertainty, and impetiginization (secondary-infection) risk — into one action: **retake**, **treat**, or **refer**. The key idea is **routing by the *source* of uncertainty**: *"I can't see the lesion"* → a free retake; *"I don't know the lesion"* → a costly referral. Trained on the open **PASSION** dataset with simulated WhatsApp JPEG degradation (which gives free supervision for the quality head), it aims to cut referrals at fixed safety, never miss impetiginization, and stay equitable across skin tone and country — all on a 2 GB phone.

---

## 1. Status dashboard — what has been done ✅

| # | Item | Status | Evidence / location |
|---|---|---|---|
| 1 | PASSION data-access request approved | ✅ Done | Approval email, 2026-06-11 |
| 2 | Dataset downloaded | ✅ Done | `PASSION_MICCAI_2024/` (4,901 images + `label.csv` + official notebook) |
| 3 | **Dataset integrity verified** | ✅ Done | 4,901 imgs / 1,653 subjects; **0 orphan images, 0 subjects missing images**; class & impetig counts match the literature exactly (see §3) |
| 4 | Official code/labels repo cloned | ✅ Done | `PASSION_project/` (contains `MICCAI_2024/`, gitignored) |
| 5 | Repo cleanup | ✅ Done | Obstetrics doc removed; all `.md` consolidated in `docs/`; `archive/` emptied |
| 6 | **Sensitive data protected from git** | ✅ Done | `.gitignore` now ignores `PASSION_MICCAI_2024/` → `label.csv` (pediatric metadata) **and** images can't be committed. Verified via `git check-ignore` |
| 7 | Research questions + Aim + Objectives formalised | ✅ Done | [methodology.md §0](methodology.md) — RQ1–RQ6, Aim, O1–O11 |
| 8 | Methodology written (implementation-ready) | ✅ Done | [methodology.md](methodology.md) §1–§15 |
| 9 | Concept / "winning shape" locked | ✅ Done | [concept_v2_triage_head.md](concept_v2_triage_head.md) — SharpXR isomorphism, contributions, figures/tables |
| 10 | Abstract draft + sentence-by-sentence rationale | ✅ Done | [abstract_draft.md](abstract_draft.md) |
| 11 | Literature review & positioning | ✅ Done | `docs/literature/` (review, comprehensive review, blue-ocean, landscape) |
| 12 | **`src/trident/` package (10 modules)** | ✅ Scaffolded + logic-tested | `config`, `data`, `degrade`, `model`, `triage`, `calibrate`, `metrics`, `train`, `export` — 6 pure-logic unit tests **PASS** |
| 13 | Degradation suite (Phase 2) | ✅ Logic-tested | `degrade.py` — `simulate_whatsapp()`, `1−SSIM` target, blur/brightness held-outs |
| 14 | Official split + LOCO (Phase 1) | ✅ Logic-tested | `data.py` — leakage-free splits; LOCO dict; Tanzania small-fold flag |
| 15 | EfficientNet-B0 + 3 heads (Phase 3) | ✅ Logic-tested | `model.py` — `TridentNet` + `TridentLoss`; **4.02M params verified in NB01** |
| 16 | Calibration (Phase 4) | ✅ Logic-tested | `calibrate.py` — temperature scaling + conformal (coverage 0.897 ≈ target 0.90 ✓) |
| 17 | Triage rule + oracle + learnable head (Phase 5) | ✅ Logic-tested | `triage.py` — `cost_rule`, `oracle_action`, `build_triage_head`, threshold grid search |
| 18 | Training loop (Phase 6) | ✅ Scaffolded | `train.py` — AdamW + cosine LR + early-stop on val macro-F1; **awaits GPU** |
| 19 | Evaluation suite (Phase 7) | ✅ Logic-tested | `metrics.py` — macro-F1, ECE, risk–coverage/AURC, impetig, equity; all unit tests pass |
| 20 | TFLite INT8 export (Phase 9) | ✅ Scaffolded | `export.py` — ONNX→TF→INT8 + latency; **awaits GPU run** |
| 21 | Notebooks 01–04 generated | ✅ NB01 verified running | NB01 (CPU ✓); NB02/03/04 generated with SMOKE mode; **awaits GPU** |
| 22 | Model artifacts protected from git | ✅ Done | `.gitignore` blocks `results/`, `*.pt`, `*.onnx`, `*.tflite`, `trident_tf/` |
| 23 | nbstripout safeguard | ✅ Done | `.gitattributes` (filter configured); run `pip install nbstripout && nbstripout --install` once to activate |

**In flight:** run NB02 in SMOKE mode on CPU (validates full train→eval pipeline without GPU) → submit MIRASOL/Alliance compute grant (deadline-sensitive) → run NB02–04 on GPU for real training results.

---

## 2. Locked design decisions (don't re-litigate these)

These are settled in the v2 docs; treat them as fixed unless an experiment forces a change.

- **Backbone:** EfficientNet-B0 (ImageNet-pretrained, **~4.02M params** with our 3 heads; the commonly-cited 5.3M includes the original 1000-class classifier we replace). MobileNetV3-Small/Large as edge comparators only.
- **Heads:** three — disease (multi-class + uncertainty), image-quality (aleatoric, regresses `1 − SSIM`), impetiginization (binary risk).
- **The contribution:** the **learnable triage head** over the action space {retake, treat, refer}. The *retake* action is the novel bit.
- **Rule first, learned head as the upgrade.** Primary triage = a deterministic **cost-sensitive decision rule** (needs no triage labels). The learned head is the **headline ablation** (T6) on top of it. The paper survives even if the learned head doesn't beat the rule.
- **Primary UQ:** split-conformal prediction (single forward pass, distribution-free coverage) + temperature scaling for calibration. **No MC-dropout/ensembles** (too costly on a 2 GB phone — itself a reported finding).
- **Splits:** official **80/20 patient-level** split (no patient in both) + a ~15% patient-level **val slice** for calibration/threshold/head training. **Leave-one-country-out (LOCO)** for cross-region shift.
- **Degradation:** simulated WhatsApp JPEG, QF sweep `{100,90,80,70,60,50,40,30}` (+ optional downscale/blur), applied on-the-fly in training.
- **Deployment target:** TFLite **INT8**, single-pass inference on a budget Android device (2 GB RAM, ARM CPU).
- **4 disease classes** (Eczema, Fungal, Scabies, Others) — **not 5**; there is no "background" class in the data.

---

## 3. The dataset — verified facts (use these numbers)

Source: `PASSION_MICCAI_2024/label.csv` (1,653 subject rows) + `images/` (4,901 `.jpg`), surveyed 2026-06-11.

**Schema (`label.csv`):** `subject_id, country, age, sex, fitzpatrick, body_loc, impetig, conditions_PASSION`
**Join key:** image filename is `SUBJECTID_N.jpg`; strip `_N.jpg` → `subject_id`. **Labels are per *subject*, not per image** — every image of a subject inherits that subject's label.

| Conditions (4-class) | n subjects | | Impetig | n | | Country | n | | Fitzpatrick | n |
|---|---|---|---|---|---|---|---|---|---|---|
| Fungal | 579 | | negative (0) | 1,462 | | Madagascar | 985 | | III (3) | 354 |
| Scabies | 471 | | **positive (1)** | **191** | | Guinea | 384 | | IV (4) | 486 |
| Eczema | 414 | | | | | Malawi | 261 | | V (5) | 428 |
| Others | 189 | | | | | **Tanzania** | **23** | | VI (6) | 384 |
| | | | | | | | | | *(type I (1)* | *1)* |

- **Images per subject:** 1–16 (664 subjects have 1 image; long tail to 16). → **report both image-level and subject-level metrics**; PASSION shows a ~6-pt image→subject drop, and the imbalance in images/subject can bias image-level numbers.
- **Class imbalance:** Fungal 579 ≫ Others 189 (≈3:1). Handle with class-weighted CE and/or balanced sampling. Correct counts for weighting: `[Eczema 414, Fungal 579, Scabies 471, Others 189]`.
- **Impetig is rare (191 / 1,653 ≈ 11.6%):** asymmetric/up-weighted BCE; report CIs; this drives the safety gate (RQ5).

### 3.1 ⚠️ Two data caveats that change the design
1. **Tanzania has only 23 subjects.** A LOCO fold that *tests* on Tanzania is too small for a stable estimate. **Decision needed** (see §11): either (a) report the Tanzania fold with wide bootstrap CIs and lean on the other 3 folds, or (b) fold Tanzania into training and run LOCO over the 3 larger countries only. Recommend (b) for the headline, (a) as a reported caveat.
2. **One subject is Fitzpatrick type I** (all others III–VI). Drop it or bin it separately — do **not** let a single subject form its own per-Fitzpatrick equity cell (T4/O10).

---

## 4. Environment & repository layout

### 4.1 Proposed code layout (to be created in Phase 1)
```
MICCAI/
├── PASSION_MICCAI_2024/         # DATA — gitignored (images/ + label.csv + official notebook)
├── PASSION_project/             # official upstream repo — gitignored
├── docs/                        # all markdown (this plan, methodology, concept, abstract, literature/)
├── references/                  # sharpxr.pdf, etc.
├── src/                         # ← create
│   ├── data/
│   │   ├── dataset.py           # PASSIONDataset: filename→subject join, label encoding
│   │   ├── splits.py            # official 80/20, val slice, LOCO folds (patient-level)
│   │   └── degrade.py           # simulate_whatsapp(), 1−SSIM target, retake loop
│   ├── models/
│   │   ├── backbone.py          # EfficientNet-B0 (timm), feature extractor
│   │   ├── heads.py             # disease / quality / impetiginization heads
│   │   └── triage.py            # cost-sensitive RULE + learnable triage head + cost matrix
│   ├── calibrate/
│   │   ├── temperature.py       # temperature scaling (fit T on val)
│   │   └── conformal.py         # split-conformal sets, coverage
│   ├── train.py                 # training loop, multi-task loss
│   ├── evaluate.py              # all metrics, per-QF, per-LOCO
│   ├── export_tflite.py         # ONNX → TF → TFLite INT8 + latency bench
│   └── config/                  # YAML configs + fixed seeds
├── notebooks/                   # exploration, figure generation
├── results/                     # metrics json, figures (gitignore large/raw outputs)
├── requirements.txt
└── README.md
```

### 4.2 Dependencies
```bash
# PyTorch (CUDA 11.8 build; use CPU build locally if no GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install timm albumentations opencv-python scikit-image pandas scikit-learn matplotlib seaborn pyyaml
pip install tensorflow onnx onnx-tf            # TFLite INT8 export path
# scikit-image → SSIM for the quality-head target; pyyaml → configs
```

### 4.3 Reproducibility rules (apply from day one)
- **Fixed seeds** everywhere (`torch`, `numpy`, `random`, CUDA deterministic where feasible); log the seed per run.
- **One YAML config per experiment** in `src/config/`; never hard-code hyperparameters in scripts.
- **Use the official split verbatim** — derive splits from PASSION's provided split file, not a fresh random split, or comparability to B0 breaks.
- Log: git commit hash, config, seed, and metrics → `results/<run_id>/`.
- Report **mean ± sd over ≥3 seeds** and over **LOCO folds**; bootstrap 95% CIs for headline numbers.

---

## 5. The build — phase by phase (nitty-gritty)

Each phase lists **Goal → Steps → Artifacts → Done-when (acceptance) → serves**. Phases 1–7 are the critical path.

### Phase 0 — Extract upstream conventions *(½ day)* · serves O1
- **Goal:** match PASSION's exact conventions before writing our own data code, so our baseline is directly comparable to B0.
- **Steps:**
  1. Read `PASSION_MICCAI_2024/Working_with_PASSION_Dataset.ipynb` and `PASSION_project/MICCAI_2024/`.
  2. Extract: how they (a) build the **official 80/20 split** (is there a split column / file?), (b) **encode labels** (4-class mapping; how impetig is stored), (c) **aggregate image→subject** at eval, (d) compute their reported baseline metrics.
  3. Note their image preprocessing (resize/crop/normalise) so we don't silently diverge.
- **Artifacts:** a short `docs/passion_conventions.md` capturing the above (split source, label map, eval unit, baseline recipe).
- **Done-when:** we can state precisely how to reproduce their split and metric definitions.

### Phase 1 — Data module & splits *(1–2 days)* · serves O1, O8
- **Goal:** a clean, leakage-free data pipeline returning `(image, disease_label, impetig_label, metadata)`.
- **Steps:**
  1. `dataset.py`: `PASSIONDataset` — read `label.csv`, list images, **join filename→subject**, attach labels + Fitzpatrick + country. Handle subjects with multiple images.
  2. `splits.py`:
     - **Primary:** official **80/20 patient-level** split + carve a **~15% patient-level val slice** from train (for calibration/threshold/head training). Assert **no subject_id appears in two splits**.
     - **LOCO:** 4 folds (or 3 — see §3.1 decision); each trains on N−1 countries, tests on the held-out one.
  3. Preprocessing (val/test): resize 256→center-crop 224→ImageNet normalise.
  4. Augmentation (train, **skin-tone-preserving**): RandomResizedCrop(0.8–1.0), HFlip, rotate ≤15°, mild brightness/contrast. **No hue / strong-saturation shifts** (they corrupt the fairness analysis).
- **Artifacts:** `src/data/`, a unit test asserting zero subject overlap across splits + correct row counts.
- **Done-when:** loaders yield correct shapes/labels; **split-leakage assertion passes**; class counts per split printed and sane.

### Phase 2 — Degradation suite + retake loop + free quality target *(1–2 days)* · serves O2, RQ3
- **Goal:** simulate the WhatsApp channel and manufacture free supervision for the quality head.
- **Steps:**
  1. `degrade.py`: `simulate_whatsapp(img, quality_factor, resize_factor=1.0)` — optional downscale → `cv2.imencode('.jpg', QF)` → `imdecode`. (Reference impl in [methodology.md §4](methodology.md).)
  2. **Quality target:** for each degraded image compute `d = 1 − SSIM(original, degraded) ∈ [0,1]` (use `skimage.metrics.structural_similarity`). This is the **regression target** for the quality head. We use `1 − SSIM` (not raw QF) so the head learns *"unreadability"* (blur/lighting too), not just JPEG. It's trained as a **no-reference** predictor — reference exists only at train time.
  3. **On-the-fly degradation** in the train loader: sample a random QF per image each epoch.
  4. **Retake loop:** a `retake` action returns a higher-QF version of the *same* image (re-shoot simulation); model reprocesses once. Build this as an eval-time function so we can measure end-to-end retake value.
  5. **Held-out degradations:** also build Gaussian-blur and brightness/lighting shifts **not used in training**, for the generalisation check (proves the quality head learned unreadability, not JPEG).
- **Artifacts:** `degrade.py` + a notebook showing QF→SSIM curves on sample images.
- **Done-when:** QF sweep + retake + SSIM targets all reproducible from one function; held-out degradations available.

### Phase 3 — Backbone + three heads *(2–3 days)* · serves O3
- **Goal:** the multi-task network.
- **Steps:**
  1. `backbone.py`: EfficientNet-B0 via `timm` (`num_classes=0`, global avg pool) → `z ∈ ℝ¹²⁸⁰`.
  2. `heads.py`:
     - **Disease head:** `Linear(1280, 4)` → logits; calibrated `p_dis = softmax(z/T)`; uncertainty `u = 1 − max(p_dis)` (or entropy / conformal set size).
     - **Quality head:** `Linear(1280, 1)` → `σ(·) ∈ [0,1]`, regresses `d` (the `1 − SSIM` target).
     - **Impetiginization head:** `Linear(1280, 1)` → `σ(·)` = `p_imp`.
  3. Dropout (~0.3) before heads.
- **Artifacts:** `models/` with a forward pass returning `(disease_logits, q, p_imp)`.
- **Done-when:** one forward pass on a batch returns all three outputs with correct shapes; param count ≈4.02M printed (verified).

### Phase 4 — Calibration *(1 day)* · serves O4, RQ4
- **Goal:** trustworthy probabilities + distribution-free deferral.
- **Steps:**
  1. `temperature.py`: fit single `T` on the **val slice** (minimise NLL). Report **ECE (15 bins), Brier, reliability diagram**.
  2. `conformal.py`: split-conformal at risk α; **defer when the prediction set is non-singleton**. (Chosen over MC-dropout/EDL per Fayyad 2024.)
  3. **Shift-aware reporting:** recompute ECE + conformal coverage **per QF level** and **per LOCO fold** — calibration is expected to degrade under shift; that's the finding.
- **Artifacts:** calibration utilities + reliability plots.
- **Done-when:** `T` fitted; ECE/Brier reported clean vs degraded; conformal coverage holds at target α in-distribution.

### Phase 5 — Triage policy: rule first, then learned head *(2–3 days)* · serves O3, O6, RQ2, RQ5
- **Goal:** the decision mechanism — and the headline ablation.
- **Steps:**
  1. **Cost matrix:** define clinical costs (retake ≪ treat-error ≪ missed-impetiginization). Document the numbers and their justification.
  2. **Decision RULE (primary, no triage labels):**
     ```
     if p_imp ≥ τ_imp:          REFER     # safety gate (RQ5)
     elif q ≥ τ_q:              RETAKE    # image unreadable (RQ3)
     elif u ≤ τ_u (confident):  TREAT-as-argmax
     else:                      REFER     # diagnostic uncertainty
     ```
     Select thresholds `τ` on the val slice to satisfy a **safety floor** (error on TREAT cases ≤ ε).
  3. **Learnable triage head (the upgrade):** small MLP, `a = softmax(MLP([z; u; q; p_imp]))`, `a ∈ {retake, treat, refer}`. Supervise with **programmatically-derived oracle actions** (cost-optimal action per image from ground truth + applied degradation). **Avoid circularity:** compute the "confident-correct" component from a **held-out/teacher pass**, not the model's own training-time predictions.
  4. **T6 (headline ablation):** learned head **vs** cost rule; 3-action **vs** 2-action. If the learned head doesn't win, **the cost rule is the reported method** (paper still stands).
- **Artifacts:** `triage.py` with both rule and head; the cost matrix documented in code + methodology.
- **Done-when:** both produce actions on val; thresholds meet the safety floor; T6 harness runs.

### Phase 6 — Training *(2–4 days incl. runs)* · serves O3
- **Goal:** train the multi-task model with on-the-fly degradation.
- **Steps:**
  1. **Loss:** `L = L_CE(disease, class-weighted) + λ₁·L_BCE(impetig, up-weighted) + λ₂·L_quality(regression) + λ₃·L_cost(triage)`.
  2. **Optimiser:** AdamW, lr 1e-4, weight decay 1e-4, cosine schedule, ≤50 epochs, early stop on **val macro-F1**, fixed seeds.
  3. Degradation applied on-the-fly (random QF/image) so the model sees the deployment channel.
  4. **Comparators:** also train MobileNetV3-Small/Large (single disease head) for the efficiency table.
- **Artifacts:** trained checkpoints + training curves per run, logged under `results/`.
- **Done-when:** disease **macro-F1 ≈ or > PASSION's ~0.70** on the official test split (sanity vs B0/B1); training reproducible from config+seed.

### Phase 7 — Evaluation protocol *(2–3 days)* · serves O5, O7, O8, O9, O10, O11
- **Goal:** every number the paper needs, under every condition.
- **Conditions:** (i) clean/in-distribution; (ii) degradation sweep QF 100→30; (iii) LOCO shift.
- **Baselines** (from [methodology.md §10](methodology.md)):

  | # | Baseline | Isolates |
  |---|---|---|
  | B0 | PASSION ResNet-50 (reported) | comparability |
  | B1 | EfficientNet-B0, argmax, full coverage | field-default classifier |
  | B2 | B1 + fixed-threshold deferral (treat/refer) | deferral w/o learned fusion / retake |
  | B3 | quality filter (TrueImage-style) + classifier, **unfused** | quality & diagnosis not jointly routed |
  | B4 | MC-dropout / deep-ensemble selective | heavy UQ (deployability cost) |
  | **Ours** | TRIDENT (learnable triage head, 3 actions) | the fused, source-aware policy |

- **Metrics:**
  - *Classification:* macro-F1, balanced accuracy (vs PASSION 0.70) — **image-level AND subject-level**.
  - *Calibration:* ECE, Brier, reliability — **per QF and per LOCO fold**.
  - *Selective/triage:* risk–coverage curve, AURC, selective risk @ fixed coverage, coverage @ ≤ε risk, **referrals per 100 patients @ fixed safety** (vs ~41–47% human rate).
  - *Retake (RQ3):* retake rate vs QF; accuracy recovery after retake.
  - *Safety (RQ5):* impetiginization precision/recall/F1/AUROC.
  - *Equity (RQ6):* referral-burden / set-size disparity across Fitzpatrick III–VI and countries.
  - *Efficiency:* INT8 size (MB), latency, params.
- **Done-when:** all of T1–T6 and F2–F5 (see §6) can be regenerated from `evaluate.py`.

### Phase 8 — Figures & tables *(1–2 days)*
- **F1** TRIDENT architecture (backbone → 3 heads → triage head → action) — draw in **draw.io/Excalidraw/TikZ**.
- **F2 (headline)** referral rate & safety vs JPEG QF — ours vs B1–B3.
- **F3** action mix vs QF (degradation should shift mass to *retake*).
- **F4** LOCO: referral/safety per held-out country.
- **F5** qualitative retake/treat/refer examples.
- **T1** main (F1, balanced acc, referrals@safety, ECE, size, latency) · **T2** degradation · **T3** LOCO · **T4** per-Fitzpatrick equity · **T5** impetiginization · **T6** triage-head ablation *(most important)*.
- **Done-when:** every figure/table script is committed and regenerable.

### Phase 9 — On-device deployment *(1–2 days)* · serves O11
- **Steps:** export PyTorch → ONNX → TF SavedModel → **TFLite INT8** (post-training quant, ~100–200 representative images). Bench **size, params, single-pass latency** on a budget Android device (2 GB RAM, ARM CPU).
- **Done-when:** INT8 model runs single-pass; size/latency numbers recorded for T1.

### Phase 10 — Writing *(parallel from Phase 6; hard push final week)*
- LNCS section plan (from [concept_v2_triage_head.md §9](concept_v2_triage_head.md)): Intro 1pp · Related 1pp · Method 1.5pp · Experiments 0.75pp · Results 2.5pp · Discussion/Limitations 0.5pp · Conclusion 0.25pp.
- Fill abstract `[X]` placeholders **only** with real numbers; keep the conservative variant (abstract_draft §D) ready if the method-win is modest.
- **Done-when:** 8 pages + ≤2 ref pages, LNCS format, all claims backed by a table/figure.

---

## 6. Experiment matrix (RQ → objective → experiment → artifact)

| RQ | Objective | Experiment | Figure/Table |
|---|---|---|---|
| RQ1 referral reduction @ fixed safety | O1, O5 | risk–coverage vs B1; compare to ~41–47% human rate | T1, F2 |
| RQ2 source-aware routing (novelty) | O6 | learned head vs fixed thresholds; 3- vs 2-action | **T6** |
| RQ3 degradation → correct channel | O2, O7 | action mix & safety across QF; retake recovery; held-out degradations | F2, F3 |
| RQ4 cross-region shift | O4, O8 | LOCO folds; ECE/coverage per fold | F4, T3 |
| RQ5 impetiginization safety gate | O9 | precision/recall/AUROC of impetig head | T5 |
| RQ6 equity | O10 | referral-burden disparity across Fitzpatrick & country | T4 |
| efficiency | O11 | INT8 size/latency on 2 GB phone | T1 |

---

## 7. Risk register & mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| **Triage head doesn't beat thresholds (T6 flat)** | Medium | Report honestly; **cost rule becomes the method** — still a full contribution (action space + safety gate + benchmark). Fall back to abstract_draft §D framing. |
| **Tanzania fold too small (23 subjects)** | Certain (data fact) | Decision in §3.1: LOCO over 3 large countries for the headline; Tanzania reported with wide CIs. |
| **Quality head trivially learns QF, not unreadability** | Medium | `1 − SSIM` target + **held-out blur/lighting** generalisation test (Phase 2.5). |
| **Retake value marginal** | Medium | Lead with impetiginization safety + degradation robustness; retake becomes secondary. |
| **Impetig too rare (191) for stable recall** | Medium | Up-weighted/asymmetric BCE; bootstrap CIs; report precision-recall, not just F1. |
| **"It's just multi-task learning"** | Low–Med | Frame contribution as *cost-aware action fusion incl. retake* + RCS degradation/equity eval on an ignored population — not multi-head per se. |
| **Compute slips** | Low | ~20–50 GPU-h total; fits Kaggle (30 GPU-h/wk) / Colab. Apply to MIRASOL grant as insurance (deadline-sensitive — see §11). |
| **Calibration breaks under shift** | Expected | That's a *finding*, not a failure — report it (Snoek/Ovadia 2019). |
| **Timeline (5 weeks to 15 Jul)** | High | Critical path = Phases 1→7. Start Phase 0 now; F2+F3 early as a go/no-go gate (Phase 12.4). |

---

## 8. Timeline (today = 2026-06-11 → 15 Jul submission)

| Window | Phases | Deliverable / gate |
|---|---|---|
| **Jun 11–15** (Wk 1) | 0, 1, 2 | Data module + split-leakage test pass; degradation suite + SSIM target working |
| **Jun 16–22** (Wk 2) | 3, 4, 6 (B1) | 3 heads forward; **B1 baseline ≈ PASSION 0.70** (sanity gate); calibration fitted |
| **Jun 23–29** (Wk 3) | 5, 6 (full), 7 (start) | Cost rule + learned head; full training; **F2 + F3 early** ← go/no-go on the retake thesis |
| **Jun 30–Jul 6** (Wk 4) | 7, 9 | Full eval suite (clean/QF/LOCO); INT8 export + latency |
| **Jul 7–11** (Wk 5) | 8, 10 | All figures/tables; paper draft complete |
| **Jul 12–15** (Wk 6) | 10 | LNCS formatting, final review, **submit** |

**Critical path:** Phases 1→7. **Go/no-go gate:** end of Wk 3 — if degradation does *not* shift action mass toward *retake* (F3), rethink the quality head before investing further (per [concept_v2 §12](concept_v2_triage_head.md)).

---

## 9. Ethics & data governance (non-negotiable)

- PASSION is sensitive **pediatric** imaging. Although anonymised, handle in good faith per the access agreement.
- **Never commit data.** `PASSION_MICCAI_2024/` (images **and** `label.csv`) is gitignored ✅. Don't move data into any cloud-synced/indexed folder. Keep it off this repo entirely.
- Verify the exact PASSION **licence/terms** in `PASSION_project/` before any redistribution (incl. derived/degraded images).
- LASUTH (Nigeria) data, **if pursued**, requires LUTH HREC approval, full anonymisation, encrypted local storage, no cloud upload — and stands as **future work** if the timeline slips. The paper is complete without it (LOCO provides the shift test).

---

## 10. Known limitations (state plainly in the paper)

- Degradation is **simulated**, not real WhatsApp traffic; cross-region shift is **within-PASSION** (LOCO), not true West-African data.
- Impetiginization label is binary and imbalanced (191) — report CIs.
- No human-CHW comparison labels → this is **selective classification**, not full learning-to-defer (future work).
- Quality target depends on a reference image that exists only at train time (acknowledged; the head is no-reference at deployment).

---

## 11. Open decisions & immediate next actions

**Decisions needed from you (Feranmi):**
- [ ] **LOCO scope** (§3.1): 3-country LOCO for the headline + Tanzania as a caveat fold *(recommended)*, or force all 4?
- [ ] **MIRASOL compute grant** (Digital Research Alliance, deadline-sensitive, ~Jun 15): apply as insurance, or rely on Kaggle/Colab? Methodology says the grant **isn't strictly required**.
- [ ] **Reconcile `guide.md`:** it still describes the older *dual-head classifier* (and a "5-class"/"background" error). Update it to the TRIDENT v2 framing, or archive it and point to this plan?
- [ ] **LASUTH:** pursue now (start HREC) or explicitly defer to future work?
- [ ] **System name:** keep **TRIDENT** (vs SafeRefer/DermTriage/RouteDerm) — lock it for F1 and the title.

**Immediate next action (no decision required):** **Phase 0** — read `Working_with_PASSION_Dataset.ipynb`, extract the official split + label conventions into `docs/passion_conventions.md`, then start `src/data/`. I can do this on your go.

---

*Last updated: 2026-06-11. Owner: Oladepo Oluwaferanmi (FUTA). Supervisor endorsement (Dr. W. Lawal) pending per `guide.md`.*
