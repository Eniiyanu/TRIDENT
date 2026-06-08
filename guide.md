# Nigeria-Ready Teledermatology: Lightweight Skin Disease AI on the PASSION Dataset
## MIRASOL 2026 — Research Project Workbook

---

## Project at a Glance

| Field | Detail |
|---|---|
| **Target venue** | MIRASOL 2026 Workshop @ MICCAI 2026, Strasbourg, France (per official MIRASOL site; MIRASOL = *Medical Image Computing in Resource-Constrained Settings*) |
| **Submission deadline** | 15 July 2026 (23:59 AoE) |
| **Camera-ready deadline** | 3 September 2026 |
| **Paper format** | 8 pages content + 2 pages references, Springer LNCS |
| **Track** | Methodological Advances + Resource-efficient Clinical Outcome Prediction |
| **Dataset** | PASSION (open-source, passionderm.github.io) + LASUTH Nigerian validation set (in progress) |
| **Compute** | Google Colab Pro / MIRASOL Digital Research Alliance compute grant |

---

## Proposed Title

> **"Towards Nigeria-Ready Teledermatology: A Lightweight, Degradation-Robust Skin Disease Classifier for Pigmented Paediatric Skin with Impetiginization Detection"**

---

## Core Research Contributions

1. **Fine-tuned lightweight classifier** — EfficientNet-B0 and MobileNetV3 trained on PASSION, quantized to INT8 via TFLite for deployment on budget Nigerian Android devices (2GB RAM, ARM CPU).
2. **WhatsApp degradation benchmark** — First evaluation of AI dermatology accuracy under real-world messaging-app JPEG compression (QF 90 → 30), establishing the minimum image quality threshold for reliable teledermatology.
3. **Two-head impetiginization-aware architecture** — A secondary binary output head that flags secondary bacterial infection, directly addressing a critical prescribing-safety gap in Nigerian primary care (impetiginized eczema must NOT receive corticosteroids alone).
4. **Nigerian external validation** — Small prospective test set from LASUTH (Lagos) assessing cross-regional generalization from East/Southern Africa (PASSION) to West Africa.

---

## The Research Gap (Why This Is Novel)

The PASSION dataset (Gottfrois et al., MICCAI 2024) is the first open-source dermatology dataset for Sub-Saharan Africa — 4,901 images, 1,653 patients, Fitzpatrick Types III–VI, four disease categories (eczema, fungal, scabies, impetiginized). However:

- **No West African data** — PASSION covers Madagascar, Guinea, Malawi, Tanzania. Nigeria is absent.
- **No quantized mobile model published** — PASSION's baseline runs on research hardware, not budget Android phones.
- **No WhatsApp-robustness evaluation** — Nigerian teledermatology happens over WhatsApp; JPEG compression effects on AI accuracy are uncharacterised.
- **Impetiginization underexplored** — PASSION includes the label but does not build a dedicated detection head.
- **No CHW-facing output design** — Existing models output class labels; a referral recommendation is what community health workers actually need.

Nigeria has ~100 dermatologists for 200+ million people (1 per ~2M), and infectious/eczematous skin disease accounts for 34–57% of all paediatric presentations across Nigerian clinic studies.

---

## Dataset: PASSION

### Key Statistics
- **Total images:** 4,901
- **Patients:** 1,653
- **Conditions:** 44 (grouped into 4 categories)
- **Countries:** Madagascar (985 cases), Guinea (384), Malawi + Tanzania/EAS (284)
- **Skin phototypes:** Fitzpatrick III–VI
- **Split:** Pre-defined 80/20 stratified at patient level (use this exact split for reproducibility)
- **Access:** [passionderm.github.io](https://passionderm.github.io)
- **GitHub:** [github.com/Digital-Dermatology/PASSION_project](https://github.com/Digital-Dermatology/PASSION_project)
- **License:** Open-source (check repo for exact terms)

### Disease Categories and Case Counts

| Category | Cases | Key body sites | Nigeria relevance |
|---|---|---|---|
| Fungal infections | 579 | Hair/scalp, torso, foot | Tinea capitis is #1 paediatric infection in Lagos children's clinic (16.3% of all diagnoses) |
| Scabies | 471 | Back, torso, pelvic, hand | Significant in overcrowded schools; drug-resistant variants emerging |
| Eczema | 414 | Face, torso, arm | 14–35% of Nigerian clinic presentations; rising with urbanisation |
| Impetiginized (binary flag) | 191 (11.5% of all) | Overlaps all categories | Clinically critical — steroid misuse worsens bacterial co-infection |
| Others | 189 | Various | Varies |

### What the PASSION Baseline Provides
The paper includes a baseline CNN model with performance metrics on the pre-defined test split, broken down by country subpopulation. **Your models must be evaluated on this same split** to be directly comparable. The baseline is intentionally simple — room for improvement with transfer learning and modern architectures is explicitly noted.

---

## Nigeria Disease Context

### Epidemiological Justification (from published Nigerian clinic studies)

| Study | Setting | Top finding |
|---|---|---|
| Lagos University Teaching Hospital (paediatric clinic) | Lagos, southwest | Fungal infections 16.3% of all paediatric cases; tinea capitis dominant |
| Enugu multi-decade comparison | Southeast Nigeria | Infections/infestations 34.5%; eczematous dermatitis 23.3% |
| Benin City Teaching Hospital | South-south Nigeria | Eczematous dermatitis 20.9% most common single category |
| Kano State primary care study | Northwest Nigeria | Fungal + bacterial infections dominant; first-line workers undertrained |
| Port Harcourt Teaching Hospital | Rivers State | Infectious disorders consistently top category across all age groups |

### Why West African Data Differs from PASSION's East African Data
- **Dominant fungal pathogen differs:** *Trichophyton soudanense* dominates West Africa (tinea capitis); *Trichophyton tonsurans* dominates East Africa — different morphological presentation on skin
- **Climate:** Nigeria's humid tropical south creates heavier fungal/parasitic burden than East African highland settings
- **HIV co-presentation:** prevalence and pattern differ significantly by region, affecting secondary infections
- **Skin phototype distribution:** Nigeria skews more uniformly Fitzpatrick V–VI vs PASSION's III–VI mix

---

## Methodology

### Phase 1: Environment Setup and Dataset Preparation

```bash
# Clone PASSION project
git clone https://github.com/Digital-Dermatology/PASSION_project.git
cd PASSION_project/MICCAI_2024

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install timm albumentations opencv-python pandas scikit-learn matplotlib seaborn
pip install tensorflow  # for TFLite quantization
```

**Preprocessing pipeline:**
```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Training transforms — skin-tone-preserving augmentation
# NOTE: avoid aggressive hue/saturation shifts that alter perceived skin tone
train_transforms = A.Compose([
    A.RandomResizedCrop(224, 224, scale=(0.8, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=15, p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0, p=0.3),
    A.GaussNoise(var_limit=(10, 50), p=0.2),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

# Validation/test transforms
val_transforms = A.Compose([
    A.Resize(256, 256),
    A.CenterCrop(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])
```

### Phase 2: WhatsApp Degradation Simulation Pipeline

This is a key novelty. WhatsApp applies automatic JPEG compression when photos are sent. Build a degradation test pipeline:

```python
import cv2
import numpy as np
from pathlib import Path

def simulate_whatsapp_degradation(image_path: str, quality_factor: int, 
                                   resize_factor: float = 1.0) -> np.ndarray:
    """
    Simulate WhatsApp-style image degradation.
    
    Args:
        image_path: Path to original image
        quality_factor: JPEG quality (100=lossless, 1=maximum compression)
                        WhatsApp typically applies QF ~70-85 for photos
        resize_factor: Downscale factor (1.0 = no resize, 0.5 = half resolution)
    """
    img = cv2.imread(image_path)
    
    # Optional resolution downscaling
    if resize_factor < 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * resize_factor), int(h * resize_factor)))
    
    # JPEG encode then decode (simulates compression artefacts)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality_factor]
    _, encoded = cv2.imencode('.jpg', img, encode_param)
    degraded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    
    return degraded

# Degradation levels to test
QUALITY_FACTORS = [100, 90, 80, 70, 60, 50, 40, 30]
# QF 100 = no compression (baseline)
# QF 70-85 = typical WhatsApp photo
# QF 40-60 = poor connection / small file size mode
# QF 30 = severe degradation

def build_degradation_benchmark(test_images: list, model, quality_factors: list) -> dict:
    """Evaluate model accuracy across degradation levels."""
    results = {}
    for qf in quality_factors:
        degraded_preds = []
        for img_path, label in test_images:
            degraded = simulate_whatsapp_degradation(img_path, qf)
            pred = model.predict(degraded)
            degraded_preds.append((pred, label))
        results[qf] = compute_metrics(degraded_preds)
    return results
```

### Phase 3: Model Architecture

#### Primary Model — EfficientNet-B0 with Two-Head Design

```python
import torch
import torch.nn as nn
import timm

class DualHeadDermClassifier(nn.Module):
    """
    EfficientNet-B0 with two output heads:
    - Head 1: 5-class disease category (eczema, fungal, scabies, others, background)
    - Head 2: Binary impetiginization flag (impetiginized: yes/no)
    
    The impetiginization head is clinically critical in Nigeria:
    impetiginized eczema must NOT receive corticosteroids alone.
    """
    def __init__(self, num_classes: int = 5, pretrained: bool = True):
        super().__init__()
        
        # EfficientNet-B0 backbone (~5.3M params, ~20MB FP32)
        self.backbone = timm.create_model(
            'efficientnet_b0', 
            pretrained=pretrained,
            num_classes=0,  # remove original classifier head
            global_pool='avg'
        )
        
        feature_dim = self.backbone.num_features  # 1280 for EfficientNet-B0
        
        self.dropout = nn.Dropout(p=0.3)
        
        # Head 1: Disease category classification
        self.disease_head = nn.Linear(feature_dim, num_classes)
        
        # Head 2: Impetiginization binary detection
        self.impetiginization_head = nn.Linear(feature_dim, 1)
    
    def forward(self, x):
        features = self.backbone(x)
        features = self.dropout(features)
        
        disease_logits = self.disease_head(features)
        impetiginization_logit = self.impetiginization_head(features)
        
        return disease_logits, impetiginization_logit


class DualHeadLoss(nn.Module):
    """Combined loss for both heads with configurable weighting."""
    def __init__(self, class_weights=None, impetig_weight: float = 0.3):
        super().__init__()
        self.disease_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.impetig_loss = nn.BCEWithLogitsLoss()
        self.impetig_weight = impetig_weight  # tune this
    
    def forward(self, disease_logits, impetig_logit, disease_labels, impetig_labels):
        l_disease = self.disease_loss(disease_logits, disease_labels)
        l_impetig = self.impetig_loss(impetig_logit.squeeze(), impetig_labels.float())
        return l_disease + self.impetig_weight * l_impetig, l_disease, l_impetig
```

#### Comparison Models

```python
# MobileNetV3-Large (~5.4M params, balanced accuracy vs speed)
mobilenet_large = timm.create_model('mobilenetv3_large_100', pretrained=True, num_classes=5)

# MobileNetV3-Small (~2.5M params, ultra-lite for lowest-end devices)
mobilenet_small = timm.create_model('mobilenetv3_small_100', pretrained=True, num_classes=5)
```

### Phase 4: Training Setup

```python
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

def train_model(model, train_loader, val_loader, num_epochs=50):
    
    # Compute class weights for imbalanced dataset
    # Fungal (579) >> Eczema (414) >> Scabies (471) >> Others (189)
    class_counts = torch.tensor([414, 579, 471, 189, 0], dtype=torch.float)  # adjust
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum()
    
    criterion = DualHeadLoss(class_weights=class_weights.to(device))
    
    # AdamW with weight decay for regularisation
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    
    # Cosine annealing — smoothly reduces LR to near-zero
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    
    best_val_f1 = 0.0
    patience = 10  # early stopping
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # ... training loop
        
        val_f1 = validate(model, val_loader)
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), 'best_model.pth')
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
        
        scheduler.step()
```

### Phase 5: TFLite INT8 Quantization

```python
import tensorflow as tf
import numpy as np

def quantize_to_tflite_int8(pytorch_model, representative_dataset_path: str,
                              output_path: str = 'skin_classifier_int8.tflite'):
    """
    Convert PyTorch model to TFLite INT8 for deployment on budget Android devices.
    
    Steps:
    1. Export PyTorch → ONNX
    2. Convert ONNX → TensorFlow SavedModel (via onnx-tf)
    3. Apply TFLite post-training INT8 quantization
    """
    
    # Step 1: Export to ONNX
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        pytorch_model, dummy_input, 'model.onnx',
        input_names=['input'], output_names=['disease_logits', 'impetig_logit'],
        dynamic_axes={'input': {0: 'batch_size'}}
    )
    
    # Step 2: Convert ONNX → TF SavedModel
    # pip install onnx-tf
    # onnx-tf convert -i model.onnx -o tf_model/
    
    # Step 3: TFLite INT8 quantization
    converter = tf.lite.TFLiteConverter.from_saved_model('tf_model/')
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    # Representative dataset for calibration (use ~100-200 training images)
    def representative_dataset():
        for img in load_representative_images(representative_dataset_path):
            yield [img.astype(np.float32)]
    
    converter.representative_dataset = representative_dataset
    
    tflite_model = converter.convert()
    
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = len(tflite_model) / (1024 * 1024)
    print(f"INT8 model saved: {output_path} ({size_mb:.2f} MB)")
    
    return output_path
```

### Phase 6: Evaluation Metrics

```python
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    f1_score, roc_auc_score, average_precision_score
)

def full_evaluation(model, test_loader, class_names, device):
    """
    Full evaluation suite for the paper's results tables.
    """
    model.eval()
    all_disease_preds, all_disease_labels = [], []
    all_impetig_preds, all_impetig_labels = [], []
    
    with torch.no_grad():
        for images, disease_labels, impetig_labels in test_loader:
            images = images.to(device)
            disease_logits, impetig_logit = model(images)
            
            disease_preds = disease_logits.argmax(dim=1).cpu().numpy()
            impetig_preds = (torch.sigmoid(impetig_logit) > 0.5).squeeze().cpu().numpy()
            
            all_disease_preds.extend(disease_preds)
            all_disease_labels.extend(disease_labels.numpy())
            all_impetig_preds.extend(impetig_preds)
            all_impetig_labels.extend(impetig_labels.numpy())
    
    # Table 1: Disease classification
    print("=== Disease Classification (Table 1) ===")
    print(classification_report(all_disease_labels, all_disease_preds, 
                                 target_names=class_names))
    
    # Table 2: Impetiginization detection
    print("=== Impetiginization Detection (Table 2) ===")
    print(classification_report(all_impetig_labels, all_impetig_preds,
                                 target_names=['Not impetiginized', 'Impetiginized']))
    
    macro_f1 = f1_score(all_disease_labels, all_disease_preds, average='macro')
    return macro_f1
```

---

## Results Tables (Template — Fill In After Experiments)

### Table 1: Disease Classification on PASSION Test Set

| Model | Eczema F1 | Fungal F1 | Scabies F1 | Others F1 | Macro F1 | Model size | Latency (budget Android) |
|---|---|---|---|---|---|---|---|
| PASSION baseline (Gottfrois et al.) | TBC | TBC | TBC | TBC | TBC | — | — |
| MobileNetV3-Small (ours) | — | — | — | — | — | ~2.5 MB INT8 | ~25 ms |
| MobileNetV3-Large (ours) | — | — | — | — | — | ~5.5 MB INT8 | ~55 ms |
| EfficientNet-B0 (ours) | — | — | — | — | — | ~5 MB INT8 | ~90 ms |
| EfficientNet-B0 + dual head (ours) | — | — | — | — | — | ~5 MB INT8 | ~90 ms |

### Table 2: Impetiginization Detection (EfficientNet-B0 Dual Head)

| Metric | Value |
|---|---|
| Precision | — |
| Recall | — |
| F1 Score | — |
| AUROC | — |

### Table 3: Degradation Robustness (EfficientNet-B0, Macro F1 vs JPEG QF)

| JPEG Quality Factor | 100 | 90 | 80 | 70 | 60 | 50 | 40 | 30 |
|---|---|---|---|---|---|---|---|---|
| Macro F1 | — | — | — | — | — | — | — | — |
| Typical scenario | Lossless | High | Good | WhatsApp photo | Medium | Low | Poor | Severe |

### Table 4: Cross-Regional Generalization (if LASUTH data obtained)

| Test set | Macro F1 | Notes |
|---|---|---|
| PASSION test set (East/Southern Africa) | — | In-distribution |
| LASUTH Nigerian validation set | — | Out-of-distribution — key finding |

---

## LASUTH Data Collection (In Progress)

### Contact: Cousin at Lagos University Teaching Hospital

**What to request:**
- Retrospective anonymised smartphone photos from the dermatology outpatient clinic
- Conditions: fungal infections, eczema, scabies, secondary bacterial infections — exactly PASSION's four categories
- Patient age: prefer under-18 for paediatric alignment with PASSION
- Image capture: standard smartphone camera (no dermoscope needed — telemedicine simulation)
- Minimum useful set: 50–80 images for a held-out Nigeria test set
- Labels: board-certified dermatologist diagnosis (ICD-10 code if possible)

**Ethics pathway:**
- LUTH Health Research Ethics Committee (HREC) approval needed
- Timeline: typically 4–6 weeks for expedited review of retrospective anonymised image studies
- Key argument for expedited review: fully anonymised, retrospective, no intervention, open-source academic use only

**What to prepare for the ethics application:**
- Study protocol (brief — this is a retrospective image classification study)
- Data handling agreement (images stored only on encrypted drive, not uploaded to any cloud)
- Anonymisation procedure (no patient identifiers in filenames or metadata)
- Intended publication (MIRASOL 2026 workshop proceedings)

---

## Timeline to July 15 Submission

| Week | Dates | Tasks |
|---|---|---|
| Week 1 | June 9–15 | Download PASSION, set up environment, reproduce baseline, submit PASSION data request form |
| Week 2 | June 16–22 | WhatsApp degradation pipeline built and tested; begin EfficientNet-B0 fine-tuning |
| Week 3 | June 23–29 | Complete training of all 4 model variants; begin TFLite INT8 quantization |
| Week 4 | June 30–July 6 | Full evaluation suite; generate all results tables and degradation curve figure; LASUTH data in parallel |
| Week 5 | July 7–11 | Write paper draft; incorporate LASUTH results if available |
| Week 6 | July 12–15 | Final review, formatting to Springer LNCS, submit |

**Critical path:** The training experiments (Week 2–3) are on the critical path. Start Phase 1 setup today so you can begin training by end of Week 1.

---

## Compute Resources

### Option 1: Google Colab Pro
- A100 GPU, ~80GB RAM
- EfficientNet-B0 training on PASSION: ~2–3 hours per run
- Cost: ~$10/month

### Option 2: MIRASOL Digital Research Alliance of Canada (Free)
- Free compute for LMIC researchers
- Apply at: https://forms.gle/ZafJjQdRMXouB3Nq9
- Available May 1 – August 15 2026
- **Apply immediately** — first-come first-served

### Option 3: Kaggle (Free)
- 30 GPU hours/week
- Sufficient for initial experiments

---

## Key References to Cite

```bibtex
@inproceedings{gottfrois2024passion,
  title     = {PASSION for Dermatology: Bridging the Diversity Gap with Pigmented Skin Images from Sub-Saharan Africa},
  author    = {Gottfrois, Philippe and others},
  booktitle = {MICCAI 2024},
  year      = {2024},
  doi       = {10.1007/978-3-031-72384-1_66}
}

% Nigerian paediatric skin disease epidemiology
@article{pediatric_lagos_skin,
  title  = {Pattern of skin diseases amongst children attending a dermatology clinic in Lagos, Nigeria},
  journal = {Pan African Medical Journal},
  year   = {2018}
}

% AI equity in dermatology (systematic review)
@article{tjiu2025equity,
  title   = {Equity and Generalizability of AI for Skin-Lesion Diagnosis},
  author  = {Tjiu, Jeng-Wei and Lu, Chia-Fang},
  journal = {Medicina},
  year    = {2025},
  doi     = {10.3390/medicina61122186}
}

% EfficientNet
@inproceedings{tan2019efficientnet,
  title     = {EfficientNet: Rethinking Model Scaling for CNNs},
  author    = {Tan, Mingxing and Le, Quoc V.},
  booktitle = {ICML 2019},
  year      = {2019}
}

% TFLite quantization
@misc{tflite_quant,
  title  = {Post-Training Quantization — TensorFlow Lite},
  author = {{Google}},
  url    = {https://www.tensorflow.org/lite/performance/post_training_quantization}
}
```

---

## PASSION Dataset Request Form — Completed Responses

*See separate section below*

---

## Notes and Open Questions

- [ ] Check exact PASSION license terms before planning any redistribution
- [ ] Confirm LASUTH ethics committee timeline with cousin — if >4 weeks, LASUTH data becomes "future work" but the paper still stands
- [ ] Decide: submit to the MIRASOL computing resource grant (Digital Research Alliance of Canada) before June 15
- [ ] Check if PASSION authors (Gottfrois et al., University of Basel) welcome collaborations — potential acknowledgement or co-authorship if LASUTH data leads to a follow-up PASSION expansion paper
- [ ] Confirm FUTA supervisor (Dr. W. Lawal) endorsement for the paper — needed for submission author list