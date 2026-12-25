# Model Research and Selection

| | |
|---|---|
| **Project** | Multimodal Deep Learning for Multi-Class Cardiovascular Abnormality Classification Using ECG Images and Patient Attributes |
| **Task** | ECG image + patient details → AH / MI / HMI / NP |
| **Dataset** | PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (10,336 ECGs used; MI only 238 ECGs from 205 patients) |
| **Training** | Google Colab (free T4 GPU, 16 GB) |

**Approach:** first list all possible models, then filter them with clear rules, then select the models to train.

> Model sizes are standard published figures (with the 1,000-class ImageNet output). As used in this project, without that output: ConvNeXt-Tiny 27.9M, ResNet-18 11.2M, EfficientNet-B0 4.2M, Baseline CNN 0.4M.

---

## Index

- [Step 1 – Candidate Models](#step-1--candidate-models)
  - [A. Classic CNNs](#a-classic-cnns)
  - [B. Lightweight CNNs](#b-lightweight-cnns-built-for-phones--low-cost-hardware)
  - [C. Transformers and Modern CNNs](#c-transformers-and-modern-cnns)
  - [D. Non-Image and Hybrid Models](#d-non-image-and-hybrid-models-comparison-only)
- [Step 2 – Selection Criteria](#step-2--selection-criteria)
- [Step 3 – Selected Models](#step-3--selected-models)
- [Step 4 – Training Environment (Google Colab)](#step-4--training-environment-google-colab)
- [Summary](#summary)

---

## Step 1 – Candidate Models

### A. Classic CNNs

| Model | Year | Parameters | Notes |
|---|---|---|---|
| Baseline CNN (our own) | – | ~0.4M | Built and trained from scratch |
| AlexNet | 2012 | 61M | First famous deep CNN |
| VGG-16 | 2014 | 138M | Very large and slow |
| GoogLeNet / Inception-v3 | 2014–15 | 7M / 27M | Inception-v3 needs 299 px images |
| ResNet-18 / ResNet-50 | 2015 | 11.7M / 26M | Modern standard, very reliable |
| DenseNet-121 | 2017 | 8M | Accurate, uses a lot of memory |

### B. Lightweight CNNs (built for phones / low-cost hardware)

| Model | Year | Parameters | Notes |
|---|---|---|---|
| SqueezeNet 1.1 | 2016 | 1.2M | Tiny |
| MobileNetV2 / V3 | 2018–19 | 2.5–5.5M | Designed for mobile phones |
| ShuffleNetV2 | 2018 | 2.3M | Very fast |
| EfficientNet-B0 | 2019 | 5.3M | Best accuracy for its size |

### C. Transformers and Modern CNNs

| Model | Year | Parameters | Notes |
|---|---|---|---|
| Vision Transformer B/16 | 2020 | 86M | Needs very large datasets |
| Swin Transformer (Tiny) | 2021 | 28M | Heavy; needs lots of data |
| ConvNeXt-Tiny | 2022 | 29M | Modern CNN built with transformer ideas |

### D. Non-Image and Hybrid Models (comparison only)

| Model | Input | Notes |
|---|---|---|
| Logistic Regression / Random Forest / XGBoost | Patient details only | Shows what details alone can achieve |
| 1D CNN / ResNet1D / InceptionTime | Raw ECG signal (not image) | Strong on PTB-XL, but title says "ECG images" |
| Deep features + SVM / KNN / Random Forest | Features taken from a trained image model | Idea from the Word report |

[↑ Back to index](#index)

---

## Step 2 – Selection Criteria

| # | Rule | Why it matters |
|---|---|---|
| 1 | Light enough | Trains within Colab's free limits (T4 GPU, 16 GB) and can run on modest hardware |
| 2 | Learns well from limited data | MI has only ~200 patients; pretrained models are preferred, very large models overfit (memorise instead of learn) |
| 3 | Takes ECG images as input | Matches the project title; signal-only models stay as reference |

[↑ Back to index](#index)

---

## Step 3 – Selected Models

| Decision | Models | Reason |
|---|---|---|
| ✅ **Train** | Baseline CNN | Built from scratch; shows what a simple model can learn from our images alone |
| ✅ **Train** | ResNet-18, EfficientNet-B0 | Pass all 3 rules; modern, accurate and light – the strongest choices |
| 🆕 **Added later** | ConvNeXt-Tiny | Modern (2022) model, added on 2026-12-25 to compare with a newer design. It is heavy (27.9M; rules 1 and 2). Result: highest score (0.755), but practically tied with the much smaller ResNet-18 (0.754) |
| 📊 **Comparison baseline** | Patient details only (Logistic Regression) | Not an image model (rule 3), but shows how much the ECG image adds |
| 🟡 **Optional** | MobileNetV2 / V3, ShuffleNetV2 | Pass all 3 rules, but EfficientNet-B0 already covers the "light model" point |
| 🟡 **Optional** | DenseNet-121 | Passes rules 2 and 3; uses a lot of GPU memory (rule 1) |
| 🟡 **Optional** | Deep features + SVM / KNN / Random Forest | Idea from the Word report; can be tried later on features from the trained models |
| ❌ **Dropped** | AlexNet, SqueezeNet | Were in the Review-0 slides; dropped to keep the project small. AlexNet is large (61M) and older; SqueezeNet is tiny but less accurate – ResNet-18 and EfficientNet-B0 do both jobs better |
| ❌ **Dropped** | VGG-16 | Fails rules 1 and 2: very large (138M), overfits on our data size |
| ❌ **Dropped** | Inception-v3 | Fails rule 1: needs larger 299 px images, slower to train |
| ❌ **Dropped** | GoogLeNet | Passes the rules, but older and no gain over ResNet-18 |
| ❌ **Dropped** | ViT / Swin | Fail rules 1 and 2: heavy, need much more data |
| ❌ **Dropped** | ResNet-50 | Fails rule 2: more overfitting risk, no real gain over ResNet-18 with this little data |
| ❌ **Out of scope** | 1D CNN / ResNet1D / InceptionTime | Fail rule 3: use the raw signal, not ECG images |

**Order of work:** Baseline CNN → ResNet-18 → EfficientNet-B0 → ConvNeXt-Tiny (added later)
(start simple and fast, so any data or code problem shows up early)

**Each selected model is trained twice:**
- **Version A** – image only
- **Version B** – image + patient details

4 models × 2 versions = **8 training runs** (all done).

[↑ Back to index](#index)

---

## Step 4 – Training Environment (Google Colab)

**What Colab gives:**
- Free NVIDIA T4 GPU (16 GB) – usually; not guaranteed at busy times
- Sessions disconnect after some hours or when idle, and all files in the session are deleted when it ends

**Good practices we follow:**

| # | Practice | Benefit |
|---|---|---|
| 1 | Store the dataset, images and trained models in Google Drive | Nothing is lost when a session ends |
| 2 | Save progress after every epoch and resume from the last save | Training continues safely even after a disconnect |
| 3 | Prepare the data once (2–3 min download + 1 min drawing) and keep only the small result (~100 MB) in Drive | Fast start for every session, little Drive space used |
| 4 | Draw the ECG images once and store them in Drive as one zip | Images load in seconds instead of being redrawn |
| 5 | Keep all code inside the notebooks (section 2 of each notebook) | Each notebook can be read and run on its own |

**Every notebook starts the same way:**
1. Connect Google Drive
2. Install required packages
3. Load data from Drive
4. Train, saving progress to Drive

**Streamlit app:** runs on the laptop (not Colab); it uses the trained models downloaded from Drive. Prediction needs very little computing power.

[↑ Back to index](#index)

---

## Summary
15+ candidate models were reviewed against 3 rules; we trained 4 models – a Baseline CNN built from scratch, the 2 strongest light ones (ResNet-18, EfficientNet-B0) and the newer, larger ConvNeXt-Tiny – each with and without patient details, on Google Colab.

**Outcome:** ConvNeXt-Tiny with patient details scored highest (test macro F1 0.755, accuracy 91.6%), but ResNet-18 with the image only is practically equal (0.754, 91.1%), 2.5× smaller and about 3× faster. EfficientNet-B0 reached 0.734 with only 4.2M parameters; the Baseline CNN reached 0.660. Full results: [README](../README.md#results).

[↑ Back to index](#index)
