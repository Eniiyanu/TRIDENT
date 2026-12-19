# TRIDENT

**TRIDENT: Safety-Gated, On-Device Triage for Paediatric Teledermatology on Pigmented Skin**
Oluwaferanmi Oladepo, Nunsi Shiaki. Federal University of Technology, Akure, Nigeria.

Research code and paper sources for TRIDENT, a lightweight multi-task model that triages
smartphone photos of paediatric skin disease into **retake**, **treat** or **refer**. A
dedicated **safety gate** forces referral when secondary bacterial infection is suspected.

---

## Research problem

Sub-Saharan Africa has fewer than one dermatologist per million people. Community health
workers photograph lesions and send them over WhatsApp, which recompresses the images
before any model sees them. Standard classifiers are *forced-choice*: every image gets a
diagnosis. They cannot tell apart two failures that need different actions:

* an **unreadable photo**, which needs a **retake**;
* a **readable but ambiguous case**, which needs **specialist referral**.

There is a third risk. **Secondary bacterial infection (impetiginization)** is common in
paediatric patients in the region, and treating an infected lesion with topical steroids
causes harm.

TRIDENT is a ~4M-parameter EfficientNet-B0. It has heads for disease, image quality and
impetiginization risk, and it routes each image on the *source* of its uncertainty, not
just the amount. It is evaluated on the PASSION paediatric dermatology dataset
(Fitzpatrick III–VI, four SSA countries) and exported to an FP16 ONNX model for
low-end Android phones. Results are reported in the papers under `paper/` and
`paper_globalsouth/`.

## Method, as implemented

| Component | Code | Summary |
|---|---|---|
| Model | `src/trident/model.py` | `TridentNet`: EfficientNet-B0 (timm) → pooled feature *z* → disease logits (Eczema, Fungal, Scabies, Others), quality scalar, impetiginization logit. `TridentNetDual` feeds the quality head from a shallow backbone stage. `TridentLoss`: class-weighted CE (+ optional label smoothing) + BCE-with-pos_weight or focal loss (impetig) + MSE (quality). |
| Quality supervision | `src/trident/degrade.py`, `src/trident/data.py` | On-the-fly degradation provides free labels. WhatsApp-style JPEG (QF 100…30, optional downscale) gives `q = 1 − QF/100`. "Retake-correctable" blur / under- / over-exposure gives `q = severity`. A `mixed` mode draws from both. |
| Uncertainty | `src/trident/calibrate.py` | Temperature scaling fit on validation; split-conformal prediction (LAC). Diagnostic uncertainty is `u = 1 − max p`. |
| Triage + safety gate | `src/trident/triage.py` | Cost-sensitive decision rule (below), confidence-only baseline, threshold search under a safety floor, oracle-action labels, optional learnable triage head. |
| Cost matrix | `src/trident/config.py` | retake 0.10 · correct treat 0.00 · refer 0.30 · wrong treat 1.00 · treating an impetiginized case 5.00. |
| Data | `src/trident/data.py` | PASSION label/split loading; patient-level train/val/test with leakage assertions; leave-one-country-out folds. |
| Metrics | `src/trident/metrics.py` | Macro-F1, balanced accuracy, ECE, Brier, risk–coverage/AURC, impetig precision/recall/F1/AUROC, referral burden per group. |

### The safety gate (`triage.cost_rule`)

Actions are assigned in order, and **each later step overrides the earlier ones**:

```
action = refer                         # default: uncertain -> specialist
if u     <= tau_u   : action = treat   # confident -> treat locally
if q     >= tau_q   : action = retake  # unreadable -> new photo (overrides treat)
if p_imp >= tau_imp : action = refer   # SAFETY GATE (overrides everything)
```

* A suspected infection is **never** sent to *treat*, even when the photo is also flagged
  for retake.
* *Retake* comes only from the quality signal. Low confidence alone leads to *refer*.
* Defaults are `tau_imp = 0.5, tau_q = 0.5, tau_u = 0.3`. `scripts/hpc/eval_hpc.py`
  also searches thresholds on the validation split under a safety floor, and sweeps
  `tau_imp` from 0.1 to 0.7 to trade infection sensitivity against referral load.
* Temperature scaling applies to the disease logits only. `q` and `p_imp` are raw
  sigmoid outputs.

## Repository structure

```
src/trident/            core library (model, losses, degradation, data, calibration, triage, metrics, train, export)
scripts/
  hpc/train_hpc.py      main training driver: multi-seed, AMP, early stopping, temperature fit
  hpc/eval_hpc.py       main evaluation: every table in the paper (classification, QF sweep,
                        equity, ablation, impetig detection, clinical-utility sweep, risk-coverage)
  hpc/eval_*.py         diagnostics: ablations, bootstrap CIs, blur generalisation, q/u
                        disentanglement, QF-vs-accuracy, retake-supervised quality head
  hpc/qualitative_figure.py   qualitative triage figure
  hpc/setup_env.sh, hpc/submit_*.sh   cluster environment + SLURM jobs for each experiment
  export_int8.py        ONNX FP32 -> FP16 export + onnxruntime evaluation (INT8 was rejected for accuracy loss)
  export_tflite.py      alternative ONNX -> TF -> TFLite path
  local_eval.py, clinical_utility_table.py, source_separation_figure.py,
  fitzpatrick17k_quality_probe.py     local evaluation, paper table/figure helpers, external probe
notebooks/
  01–04_*.ipynb         local pipeline: data & degradation, training + triage head, calibration & eval, export
  05–06_kaggle_*.ipynb  Kaggle GPU versions of training and evaluation
  build_*.py            generators for the notebooks above
paper/                  MIRASOL @ MICCAI 2026 manuscript (LNCS): main.tex, supplement, rebuttal,
                        arxiv_submission/, trident_arxiv.zip (source bundle incl. figures)
paper_globalsouth/      GlobalSouthAI @ NeurIPS 2026 workshop version
docs/                   abstract draft, methodology, project plan, concept notes, literature reviews, workshop guide
eval_summary.json       aggregate test-set metrics (no per-patient data)
requirements.txt
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install        # strips notebook outputs on commit (see .gitattributes)
```

`requirements.txt` includes the TensorFlow / onnx-tf chain, which is needed only for the
TFLite path. On an Alliance Canada style cluster, run `bash scripts/hpc/setup_env.sh` once.

## Data and weights (not included)

* **PASSION** is a restricted paediatric clinical dataset and is not in this repository.
  Request access from its providers. The code expects `label.csv`, the official
  `PASSION_split.csv` and an `images/` folder of `<subject_id>_<k>.jpg` files. Point the
  scripts at them with:

  ```bash
  export PASSION_LABEL_CSV=/path/to/label.csv
  export PASSION_SPLIT_CSV=/path/to/PASSION_split.csv
  export PASSION_IMAGES_DIR=/path/to/images
  ```

* **Trained checkpoints are not distributed**, because they are derived from patient data.
  Model artefacts (`results/`, `*.pt`, `*.onnx`, `*.tflite`) are git-ignored.
* **Fitzpatrick17k** (used only by `scripts/fitzpatrick17k_quality_probe.py`) is a public
  third-party dataset. Download its CSV from
  <https://github.com/mattgroh/fitzpatrick17k> into `fitzpatrick17k/`, as the script's
  docstring describes.

## Running

```bash
# Train (3 seeds) and evaluate the single-branch model
python scripts/hpc/train_hpc.py --arch single --seeds 42 1 2 --epochs 60 --patience 15 --out_dir results/hpc_single
python scripts/hpc/eval_hpc.py  --ckpt_dir results/hpc_single --best_seed 42 --arch single --ensemble

# Variants
python scripts/hpc/train_hpc.py --focal_gamma 2.0 ...             # focal loss for the impetig head
python scripts/hpc/train_hpc.py --quality_corruption retake ...   # retake-correctable quality supervision
python scripts/hpc/train_hpc.py --w_imp 0 --w_q 0 ...             # single-task baseline

# On-device export (reads results/hpc_single/best_model_single_seed42.pt)
python scripts/export_int8.py

# On a SLURM cluster
sbatch scripts/hpc/submit_train.sh
```

The `submit_*.sh` scripts contain cluster-specific settings (allocation, module versions,
paths, notification email). Adjust these for your own cluster.

## Contributions

All commits in this repository were made from the GitHub account of Oluwaferanmi Oladepo
(`Eniiyanu`). The research code, meaning the `src/trident` library and the training,
evaluation and export scripts, was designed and implemented by Oluwaferanmi Oladepo. The
manuscripts are co-authored with Nunsi Shiaki.

## Citation

No arXiv identifier, DOI or proceedings details are available yet. Update this entry
once they are.

```bibtex
@inproceedings{oladepo2026trident,
  title  = {{TRIDENT}: Safety-Gated, On-Device Triage for Paediatric Teledermatology on Pigmented Skin},
  author = {Oladepo, Oluwaferanmi and Shiaki, Nunsi},
  year   = {2026},
  note   = {MIRASOL Workshop at MICCAI 2026. Publication details to be added.}
}
```

## Licence

No licence has been granted yet; all rights are reserved by the authors. The PASSION and
Fitzpatrick17k datasets are subject to their own terms.
