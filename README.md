# ECG-cardioAI

### Multimodal Deep Learning for Multi-Class Cardiovascular Abnormality Classification Using ECG Images and Patient Attributes

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-torchvision-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Colab](https://img.shields.io/badge/Trained%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Data](https://img.shields.io/badge/Data-PTB--XL%20(CC%20BY%204.0)-2E7D32)

ECG-cardioAI classifies a **12-lead ECG report image** into one of four cardiac classes. The image can be used alone or together with **12 patient attributes**. Three convolutional backbones are trained and compared in two configurations each, and an interactive **Streamlit** web application serves the trained models.

| Class | Description |
|---|---|
| **AH** | Abnormal heartbeat: arrhythmia or ectopic beats |
| **MI** | Myocardial infarction: recent (acute) heart attack |
| **HMI** | History of MI: old, healed infarction |
| **NP** | Normal: no abnormality |

> **Disclaimer:** This project is for research and education only. It is not a medical device and must not be used for diagnosis.

---

## Contents

- [Highlights](#highlights)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Web application](#web-application)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Design decisions](#design-decisions)
- [Limitations and future work](#limitations-and-future-work)
- [References](#references)

---

## Highlights

| | |
|---|---|
| **Best model** | ResNet-18, image only |
| **Test accuracy** | **91.1 %** on 1,002 ECGs from patients never seen in training |
| **Macro F1** | **0.754** (all 4 classes weighted equally) |
| **Inference** | 34–45 ms per ECG on a laptop CPU, no GPU required |
| **Data** | 10,336 ECGs from PTB-XL + PTB-XL+, open data only |

---

## Dataset

The project uses **PTB-XL v1.0.3** and **PTB-XL+ v1.0.1** from PhysioNet (CC BY 4.0). PTB-XL contains 21,799 clinical 12-lead ECGs annotated by cardiologists. PTB-XL+ adds machine-measured ECG features.

Nine public ECG datasets were reviewed before this choice. An earlier candidate, the Mendeley ECG image dataset, was rejected: 47 % of its images are duplicates and it contains only 30 MI cases.

| Step | Description |
|---|---|
| Download | `download_dataset.py` fetches only the required files and verifies each one with SHA-256. |
| Labelling | Rule-based mapping of diagnostic codes to the 4 classes, applied in priority order MI → HMI → AH → NP. The recorded infarction stage separates MI from HMI. MI-coded ECGs with an unknown or ambiguous stage are excluded. **10,336 ECGs** remain. |
| Split | Official patient-wise folds: 1–8 train, 9 validation, 10 test. No patient appears in two splits. |
| Images | Each signal is rendered as a standard ECG report: a 3 × 4 lead grid plus a 10 s lead-II rhythm strip on calibrated grid paper (25 mm/s, 10 mm/mV). |

![Example ECG report image](project_submission_docs/figures/fig_ecg_example.png)

See [dataset/README.md](dataset/README.md) for file-level details.

---

## Method

```
ECG image ──► CNN backbone (Baseline CNN / ResNet-18 / EfficientNet-B0) ──► image features ───┐
                                                                                              ├─► classifier ─► AH · MI · HMI · NP
12 patient attributes ──► MLP (version B only) ─────────────────────────► attribute features ─┘
```

Each backbone is trained in two versions:

- **Version A:** image only.
- **Version B:** image plus 12 patient attributes (age, sex, height, weight, heart rate, PR, QRS, QT, QTc, P/R/T axes). A standard ECG report prints all of these values.

A logistic-regression model trained on the attributes alone is the reference baseline.

| Backbone | Initialisation | Parameters |
|---|---|---|
| Baseline CNN | Trained from scratch | 0.4 M |
| ResNet-18 | ImageNet-pretrained | 11.2 M |
| EfficientNet-B0 | ImageNet-pretrained | 4.2 M |

**Training configuration**

| Setting | Value |
|---|---|
| Input size | 512 × 256 px (keeps the 2 : 1 report aspect ratio) |
| Loss | Class-weighted cross-entropy |
| Optimiser | AdamW with cosine learning-rate schedule; lower learning rate for pretrained backbones |
| Model selection | Best validation macro F1; early stopping after 6–8 epochs without improvement |
| Augmentation | Small shifts, zoom and brightness changes; no flips (ECG time runs left to right) |
| Hardware | Google Colab, NVIDIA T4 GPU, mixed precision |

---

## Results

Each model was evaluated once on the held-out test set (fold 10, 1,002 ECGs).

| Model | Version | Accuracy | Macro F1 | F1 (MI) | Parameters | CPU time / ECG |
|---|---|---|---|---|---|---|
| **ResNet-18** | **A: image** | **91.1 %** | **0.754** | 0.49 | 11.2 M | 38 ms |
| ResNet-18 | B: image + attributes | 90.6 % | 0.752 | 0.50 | 11.3 M | 36 ms |
| EfficientNet-B0 | B: image + attributes | 90.4 % | 0.734 | 0.47 | 4.2 M | 45 ms |
| EfficientNet-B0 | A: image | 89.5 % | 0.718 | 0.45 | 4.2 M | 44 ms |
| Baseline CNN | A: image | 86.4 % | 0.660 | 0.39 | 0.4 M | 34 ms |
| Baseline CNN | B: image + attributes | 85.9 % | 0.659 | 0.41 | 0.4 M | 35 ms |
| Logistic regression | attributes only | 68.5 % | 0.461 | 0.09 | – | – |

<p align="center">
  <img src="project_submission_docs/figures/fig_macro_f1.png" width="48%" alt="Macro F1 per model">
  <img src="project_submission_docs/figures/fig_confusion_best.png" width="48%" alt="Confusion matrix of the best model">
</p>

**Key findings**

1. **The ECG image carries most of the information.** Every image model clearly outperforms the attributes-only baseline (macro F1 0.46).
2. **ResNet-18 performs best.** EfficientNet-B0 comes close with less than half the parameters.
3. **Patient attributes add no clear gain** (B ≈ A). Heart rate, intervals and axes are already visible in the image.
4. **Recent MI is the hardest class** (F1 ≈ 0.4–0.5). It has only 21 test cases, and the models often confuse it with old infarction (HMI).
5. **All models run well on a CPU:** 34–45 ms per ECG on a standard laptop.

---

## Web application

The Streamlit app in [project_web_app/](project_web_app/) runs all six trained models on a CPU.

- **Predict:** select a model and version (the app preselects the best model). Upload an ECG image or load a random test example, then enter the patient attributes. The app shows the predicted class and the probability of each class. For test examples, it also shows whether the prediction matches the cardiologists' label.
- **Model performance:** headline metrics, version A vs B comparison, per-class scores, accuracy vs model size, a full results table, and each model's confusion matrix and training curve.

![Web app – Predict tab](project_submission_docs/figures/fig_app_predict.png)

The app reads trained models from `runs/`. To use another location, set the `ECG_RUNS_DIR` environment variable. The app listens on localhost only.

---

## Getting started

### Requirements

Python 3 with `torch`, `torchvision`, `pandas`, `numpy`, `pillow`, `scikit-learn` and `matplotlib` (all preinstalled on Google Colab). The app also needs `streamlit`.

```bash
pip install torch torchvision pandas numpy pillow scikit-learn matplotlib jupyter streamlit
```

### Option 1: Google Colab (recommended for training)

1. In [Colab](https://colab.research.google.com), open **File → Open notebook → GitHub** and enter `Rahul-Talari/ECG-cardioAI`.
2. Run `00_data_preparation.ipynb` once (CPU, about 5 min). It downloads, labels and renders the data, and stores the result in Google Drive under `MyDrive/ECG-cardioAI/prepared/`.
3. Select **Runtime → Change runtime type → T4 GPU** and run the model notebooks `01`–`03`. A checkpoint is saved to Drive after every epoch. If the session disconnects, run all cells again to resume.
4. Run `04_model_comparison.ipynb` to compare all models.

| Notebook | Purpose |
|---|---|
| `00_data_preparation` | Download, labelling, split, patient attributes, image rendering |
| `01_baseline_cnn` | Baseline CNN trained from scratch |
| `02_resnet18` | Pretrained ResNet-18 |
| `03_efficientnet_b0` | Pretrained EfficientNet-B0 |
| `04_model_comparison` | Side-by-side comparison and attributes-only baseline |

### Option 2: Local machine

```bash
python3 download_dataset.py                    # PTB-XL + PTB-XL+ into ./dataset
jupyter notebook project_trained_notebooks/    # run 00, 01–03, 04 in order
```

Outside Colab, the notebooks use `dataset/prepared/` and `runs/` in the repository. Training on a CPU takes several hours per model, so an NVIDIA GPU is recommended.

### Run the web application

```bash
streamlit run project_web_app/app.py           # http://localhost:8501
```

---

## Repository structure

```
ECG-cardioAI/
├── download_dataset.py                 Dataset download with SHA-256 verification (standard library only)
├── dataset/                            PTB-XL + PTB-XL+ files and the prepared table (see dataset/README.md)
├── src/ecg_cardioai/                   Shared package: labels, image rendering, data loading, models, training, evaluation
├── project_trained_notebooks/          00 data preparation · 01–03 model training · 04 comparison (with Colab outputs)
├── project_web_app/                    Streamlit application
├── runs/                               Trained models and metrics (not tracked by git)
├── project_notes_for_understanding/    Planning notes: domain background, model selection, training plan
└── project_submission_docs/            Project report, presentation and figures
```

---

## Design decisions

- **No label leakage.** Diagnostic codes, report text, infarction stage and medical history are never model inputs. Recording device, site and date are also excluded, so the models cannot learn shortcuts from them.
- **Report-level inputs only.** The 12 patient attributes are values printed on a standard ECG report, so the app asks for exactly the same inputs.
- **Class imbalance.** MI has only 238 ECGs in total. Training uses a class-weighted loss, and models are ranked by macro F1 instead of accuracy.
- **Patient-wise evaluation.** The official PTB-XL folds keep every patient in a single split.

Further background is in [project_notes_for_understanding/](project_notes_for_understanding/).

---

## Limitations and future work

- **Small MI class.** With only 21 test cases, MI scores vary a lot. More acute-MI data would make them more reliable.
- **Rendered images.** The models are trained on cleanly rendered reports. Scanned or photographed paper ECGs look different and may need extra preprocessing or training data.
- **Single data source.** All ECGs come from one German source (PTB-XL). The models still need validation on an external dataset.

---

## References

- Wagner, P., Strodthoff, N., Bousseljot, R.-D., et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154. https://doi.org/10.1038/s41597-020-0495-6
- Strodthoff, N., Mehari, T., Nagel, C., et al. (2023). PTB-XL+, a comprehensive electrocardiographic feature dataset. *Scientific Data*, 10, 279. https://doi.org/10.1038/s41597-023-02153-8
- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.
