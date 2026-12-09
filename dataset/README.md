# Dataset Folder

This folder holds the dataset used in the project. It is stored in git, except
`prepared/ecg_images.zip` (over GitHub's 100 MB limit; the same images are in `prepared/ecg_images/`).
You can also re-create everything with two commands.

---

## Download the images zip (not on GitHub)

`prepared/ecg_images.zip` (~100 MB) is too large for GitHub. Download it from Google Drive
and put it in `dataset/prepared/`:

**[ecg_images.zip – Google Drive](PASTE_DRIVE_LINK_HERE)**

You only need it for training in Google Colab. The same images are already in
`prepared/ecg_images/`, and notebook `00_data_preparation` can also make the zip again.

---

## How to get the data

```bash
python3 download_dataset.py          # 1. download PTB-XL + PTB-XL+  (~0.8 GB, 2–3 min)
```

Then run the notebook `project_trained_notebooks/00_data_preparation.ipynb` (step 2: labels + images, ~1 min).

- No account or payment needed – both datasets are **free and open** (PhysioNet, CC BY 4.0).
- Every file is checked against PhysioNet's official checksums.
- If the download stops, just run it again – it continues where it stopped.

---

## What is inside

```
dataset/
├── ptb-xl/                  raw ECG data (from PhysioNet)
│   ├── ptbxl_database.csv   one row per ECG: patient details, doctor's statements, split folds
│   ├── scp_statements.csv   meaning of every statement code (e.g. AFIB = atrial fibrillation)
│   ├── records100/          21,799 ECG recordings (12 leads, 10 seconds, 100 samples per second)
│   └── LICENSE.txt
│
├── ptb-xl-plus/             extra machine measurements for the same ECGs
│   ├── features/12sl_features.csv        measurements by the GE 12SL program (the one we use)
│   ├── features/unig_features.csv        measurements by the Philips Uni-G program
│   ├── features/ecgdeli_features.csv     measurements by the open-source ECGDeli program
│   ├── features/feature_description.csv  meaning of every measurement column
│   └── LICENSE.txt
│
└── prepared/                ready for training (made by notebook 00)
    ├── ecg_table.csv        one row per ECG used in the project (10,336 rows)
    ├── ecg_images/          one report image per ECG (e.g. 00042.png)
    └── ecg_images.zip       the same images in one file (~100 MB) – this is what goes to Google Drive
```

---

## The prepared table – `ecg_table.csv`

One row = one ECG. Columns:

| Column | Meaning |
|---|---|
| `ecg_id` | ECG number (image file is `ecg_images/<ecg_id>.png`, e.g. `00042.png`) |
| `patient_id` | Patient number (one patient can have more than one ECG) |
| `filename` | Where the raw signal is in `ptb-xl/` |
| `strat_fold`, `split` | Official PTB-XL fold (1–10) → `train` (1–8), `val` (9), `test` (10) |
| `label`, `label_idx` | Class: AH = 0, MI = 1, HMI = 2, NP = 3 |
| `age`, `sex` | Age in years (above 89 shown as 90), sex (0 = male, 1 = female) |
| `height`, `weight` | cm and kg – often missing (left empty) |
| `heart_rate` | Heart beats per minute |
| `pr`, `qrs`, `qt`, `qtc` | Time intervals of the heartbeat in milliseconds |
| `p_axis`, `r_axis`, `t_axis` | Direction of the heart's electrical activity in degrees |

All of these details are printed on a normal ECG report, so the app can ask for the same values.

---

## The 4 classes

| Class | Meaning | ECGs | Patients |
|---|---|---|---|
| **NP** | Normal Person – normal ECG and normal heart rhythm | 7,252 | 6,836 |
| **AH** | Abnormal Heartbeat – irregular rhythm or extra beats | 1,897 | 1,663 |
| **HMI** | History of MI – old, healed heart attack | 949 | 910 |
| **MI** | Myocardial Infarction – recent heart attack | 238 | 205 |

ECGs that fit none of these (other heart diseases, unclear heart-attack stage) are not used.

**Split** (fixed by PTB-XL, so results are fair and comparable):

| Split | Purpose | NP | AH | HMI | MI |
|---|---|---|---|---|---|
| train | the model learns from these | 5,872 | 1,539 | 749 | 197 |
| val | picks the best model during training | 679 | 176 | 102 | 20 |
| test | used once at the end for the final score | 701 | 182 | 98 | 21 |

A patient is never in two splits.

---

## Sources and citation

Please cite both datasets when using them:

- **PTB-XL v1.0.3** – Wagner, P., et al. (2020). *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data, 7, 154. https://doi.org/10.1038/s41597-020-0495-6 – https://physionet.org/content/ptb-xl/1.0.3/
- **PTB-XL+ v1.0.1** – Strodthoff, N., et al. (2023). *PTB-XL+, a comprehensive electrocardiographic feature dataset.* Scientific Data, 10, 279. https://doi.org/10.1038/s41597-023-02153-8 – https://physionet.org/content/ptb-xl-plus/1.0.1/

Licence: Creative Commons Attribution 4.0 (CC BY 4.0) – free to use and share, with credit to the authors.
