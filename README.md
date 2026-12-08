# ECG-cardioAI

**Multimodal Deep Learning for Multi-Class Cardiovascular Abnormality Classification Using ECG Images and Patient Attributes**

An AI model looks at a **12-lead ECG image** together with basic **patient details** and predicts one of 4 classes:

| Class | Meaning |
|---|---|
| **AH** | Abnormal Heartbeat – irregular rhythm or extra beats |
| **MI** | Myocardial Infarction – recent heart attack |
| **HMI** | History of MI – old, healed heart attack |
| **NP** | Normal Person |

**Dataset:** PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (PhysioNet, free, CC BY 4.0) – 10,336 ECGs used.
**Models:** Baseline CNN, SqueezeNet, AlexNet, ResNet-18, EfficientNet-B0 – each trained twice:
**A** = image only, **B** = image + patient details (to show whether the details help).
**Training:** Google Colab (free T4 GPU).

---

## Folder structure

```
ECG-cardioAI/
├── README.md              this file
├── download_dataset.py    step 1: download the dataset (no extra packages needed)
├── data/                  dataset – not in git (see data/README.md)
├── notebooks/             00 data prep → 01–05 one notebook per model → 06 comparison
├── src/ecg_cardioai/      shared code used by the notebooks, train_local.py and the app
├── app/                   Streamlit app: ECG image + patient details → predicted class
├── train_local.py         train all models on this computer, one by one
├── runs/                  trained models and results – created by training, not in git
├── project_notes/         planning notes: domain basics, model selection, training plan
└── docs/                  Word report and Review-0 slides
```

---

## How to run (Google Colab)

1. Open [Colab](https://colab.research.google.com) → **File → Open notebook → GitHub** → `Rahul-Talari/ECG-cardioAI`.
2. Run **`00_data_preparation.ipynb`** once (no GPU needed, ~5 min). It downloads the data, labels it,
   draws the ECG images and saves them to Google Drive (`MyDrive/ECG-cardioAI/prepared/`).
3. Run the model notebooks **`01` – `05`** with **Runtime → Change runtime type → T4 GPU**.
   Progress is saved to Drive every epoch – if Colab disconnects, run all cells again to continue.
4. Run **`06_model_comparison.ipynb`** to compare all models.

| Notebook | What it does |
|---|---|
| `00_data_preparation` | Download, labels, split, patient details, ECG images |
| `01_baseline_cnn` | Small CNN trained from scratch |
| `02_squeezenet` | Tiny pretrained CNN (low-cost hardware) |
| `03_alexnet` | Classic pretrained CNN |
| `04_resnet18` | Modern standard pretrained CNN |
| `05_efficientnet_b0` | Accurate and light pretrained CNN |
| `06_model_comparison` | All results side by side + patient-details-only baseline |

## How to run (on a laptop)

```bash
python3 download_dataset.py                     # dataset into ./data
pip install torch torchvision pandas scikit-learn matplotlib pillow jupyter
jupyter notebook notebooks/                     # then run 00, 01-05, 06 as above
```

The notebooks detect they are not in Colab and use `data/prepared/` and `runs/` in this folder.
Instead of the model notebooks you can also run `python train_local.py` (all models, one by one).
Training on a CPU is slow (hours per model); an NVIDIA GPU is recommended.

## Streamlit app

```bash
pip install streamlit
streamlit run app/app.py          # opens http://localhost:8501
```

Choose a trained model, upload an ECG image (or load a test-set example) and enter the patient details –
the app shows the predicted class with the confidence for all 4 classes. It reads trained models from `runs/`
(set `ECG_RUNS_DIR` to use a copy of the `runs` folder downloaded from Google Drive).
Research and education only – not a medical device.

---

## Main project decisions

- **Split:** official PTB-XL patient-wise folds – train 1–8, validation 9, test 10 (a patient is never in two splits).
- **Patient details (12):** age, sex, height, weight, heart rate, PR, QRS, QT, QTc, P/R/T axes –
  all printed on a normal ECG report, so the app can ask for the same values.
- **Never used as input:** diagnosis codes, report text, infarction stage, medical history – they give away the answer.
- **Rare classes:** class-weighted loss; main score is **macro F1** (all 4 classes count equally).

More detail: [project_notes/](project_notes/).

---

## Data sources

- Wagner, P., et al. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154. https://doi.org/10.1038/s41597-020-0495-6
- Strodthoff, N., et al. (2023). PTB-XL+, a comprehensive electrocardiographic feature dataset. *Scientific Data*, 10, 279. https://doi.org/10.1038/s41597-023-02153-8
