# Model Training Plan

| | |
|---|---|
| **Project** | Multimodal Deep Learning for Multi-Class Cardiovascular Abnormality Classification Using ECG Images and Patient Attributes |
| **Dataset** | PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (PhysioNet, free, CC BY 4.0) |
| **Goal** | Predict one of 4 classes – AH, MI, HMI, NP – from an ECG image together with basic patient details |

---

## Index

- [1. Model Architecture – Multimodal Fusion](#1-model-architecture--multimodal-fusion)
- [2. Selected Models](#2-selected-models)
- [3. Training Pipeline](#3-training-pipeline)
  - [3.1 Data Preparation](#31-data-preparation)
  - [3.2 Data Split (Patient-Wise)](#32-data-split-patient-wise)
  - [3.3 Training Configuration](#33-training-configuration)
  - [3.4 Image Only vs Image + Patient Details](#34-image-only-vs-image--patient-details)
  - [3.5 Evaluation Metrics](#35-evaluation-metrics)
- [4. Deliverables](#4-deliverables)
- [5. Open Points](#5-open-points)
- [Summary](#summary)

---

## 1. Model Architecture – Multimodal Fusion

```
ECG image  ---> Image model (CNN / ResNet / EfficientNet / ConvNeXt) --+
                                                                      +--> Combine --> AH / MI / HMI / NP
Patient details ---> Small network -----------------------------------+
(age, sex, height, weight, heart rate, intervals)
```

- The image part learns the shape of the ECG waves.
- The small network learns from the patient details.
- Both parts are combined and trained **together, at the same time**, on the same answer.

[↑ Back to index](#index)

---

## 2. Selected Models

| Model | Type | Size | Why include it |
|---|---|---|---|
| Baseline CNN | Built from scratch | ~0.4M parameters | Shows what a simple model can do |
| ResNet-18 | Pretrained (transfer learning) | ~11.2M parameters | Modern standard, strong and reliable |
| EfficientNet-B0 | Pretrained (transfer learning) | ~4.2M parameters | Accurate and light – strengthens the "modest hardware" argument |
| ConvNeXt-Tiny (added later) | Pretrained (transfer learning) | ~27.9M parameters | Newer (2022) and larger design, to compare with ResNet-18 |

> AlexNet and SqueezeNet (in the Review-0 slides) were dropped – see [02_Model_Research_and_Selection.md](02_Model_Research_and_Selection.md).

> **Pretrained** = the model already learned general image features from millions of photos (ImageNet); we adapt it to ECG images.

**Hardware:** training runs on Google Colab (free T4 GPU, 16 GB). See [02_Model_Research_and_Selection.md](02_Model_Research_and_Selection.md) for the full model selection and Colab setup.

[↑ Back to index](#index)

---

## 3. Training Pipeline

### 3.1 Data Preparation
- **Image:** draw the ECG signal as a 12-lead report image (1000 × 500 px; 3 rows of 4 leads + lead II rhythm strip), given to the models at 512 × 256 px – keeps the report's 2:1 shape so small waves stay visible.
- **Details (12):** age, sex, height, weight + the values printed on every ECG report: heart rate, PR, QRS, QT, QTc, P / R / T axes (PTB-XL+, GE 12SL). Converted to numbers on a similar scale.
- **Missing values:** many patients have no height/weight recorded. Fill with a typical value (median) and add a yes/no "was missing" flag so the model knows it was guessed.
- **Label:** AH, MI, HMI or NP.
- **NOT used as input** (they give away the answer, so the model would just copy them):
  - Medical history ("previous heart attack") – the answer for HMI
  - Doctor's diagnosis codes, report text and infarction stage – these are the labels themselves
  - Extra-beats column – gives away AH

### 3.2 Data Split (Patient-Wise)

| Split | Folds | Share | Purpose |
|---|---|---|---|
| Train | 1–8 | ~80% | The model learns from these |
| Validation | 9 | ~10% | Picks the best version during training |
| Test | 10 | ~10% | Used **once** at the end for the final score |

A person never appears in two groups, so the test is fair.

### 3.3 Training Configuration
- **Class balance:** NP has ~7,250 ECGs but MI only 238. Mistakes on rare classes are given more weight (class-weighted loss), so the model does not just learn to say "Normal".
- **Light image augmentation** on training images only (small shifts, zoom, brightness and contrast changes; no flipping – ECG time runs left to right).
- **Early stopping:** keep the version with the best validation score.

### 3.4 Image Only vs Image + Patient Details

| Version | Input |
|---|---|
| A | Image only |
| B | Image + patient details |

If **B scores higher than A**, the patient details improve prediction.

**Extra baseline:** a simple model (logistic regression) on patient details only – shows how much the ECG image itself adds.

### 3.5 Evaluation Metrics
- **Macro F1-score** – main score; treats all 4 classes equally, so rare MI counts as much as common NP.
- **Accuracy, Precision, Recall, F1-score** – per class, especially MI.
- **Confusion matrix** – shows which classes get mixed up (most likely MI vs HMI).
- **Model size and prediction speed** – supports the "low-cost hardware" point.

[↑ Back to index](#index)

---

## 4. Deliverables
- Data preparation notebook (download, labels, images, split)
- One training notebook per model (version A and B)
- Model comparison notebook (all metrics side by side)
- Streamlit app: upload ECG image + enter patient details → predicted class with confidence
- Updated PPT and Word report ✅ (`project_submission_docs/`)

[↑ Back to index](#index)

---

## 5. Open Points

| # | Point | Why it matters |
|---|---|---|
| 1 | Meaning of infarction stages (PTB-XL paper) | Decides which ECGs are MI and which are HMI |
| 2 | ~~PTB-XL+ feature coverage~~ ✅ | Done: heart rate, QRS, QT, QTc, R/T axes ~100%; PR and P axis ~89% (missing mostly in arrhythmias) |
| 3 | ~~Final list of patient details~~ ✅ | Done: 12 report-level details (see 3.1), so the app asks for exactly the same inputs |
| 4 | ~~Image size~~ ✅ | Done: 512 × 256 px instead of 224 × 224, so small details like Q waves are kept |
| 5 | Uploaded images in the app | Real scanned/photographed ECGs look different from our drawn images; the app should use the same report style |

[↑ Back to index](#index)

---

## Summary
Each model learns from the ECG image and the patient details together; an image-only version is also trained to show how much the details help.

**Status:** training finished on Google Colab. Best: ConvNeXt-Tiny, image + details (test macro F1 0.755, accuracy 91.6%), practically tied with ResNet-18, image only (0.754, 91.1%). Version B (with details) gave no clear gain over version A: better for 2 of 4 models, +0.007 on average. Full results: [README](../README.md#results).

[↑ Back to index](#index)
