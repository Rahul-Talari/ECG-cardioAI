#!/usr/bin/env python3
"""Generate the project notebooks (run again after editing this file):

    python3 notebooks/build_notebooks.py

All model notebooks share the same structure, so they are written from one template here.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))
from ecg_cardioai.config import MODEL_SETTINGS  # noqa: E402  (single source of the per-model settings)
REPO = "Rahul-Talari/ECG-cardioAI"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def save(name, cells):
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    (HERE / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("wrote", name)


def colab_badge(name):
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name})")


SETUP = '''
# ---- Setup: Google Drive + project code (same in every notebook) ----
DRIVE_DIR = "/content/drive/MyDrive/ECG-cardioAI"   # project folder in your Google Drive
REPO_URL = "https://github.com/Rahul-Talari/ECG-cardioAI.git"

USE_DRIVE = True   # set to False if Google Drive cannot be mounted (e.g. some VS Code + Colab setups)

import os, subprocess, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if USE_DRIVE:
        try:
            from google.colab import drive
            drive.mount("/content/drive")
        except Exception as err:
            USE_DRIVE = False
            print(f"Google Drive could not be mounted ({err}).")
    if not USE_DRIVE:  # fall back to the runtime's own disk - files are LOST when the runtime stops
        DRIVE_DIR = "/content/ECG-cardioAI-files"
        print("Using the runtime disk instead of Drive: download the runs/ folder before closing!")
    if os.path.exists(f"{DRIVE_DIR}/code/src"):        # option 1: code copied into Drive
        CODE_DIR = f"{DRIVE_DIR}/code"
    else:                                              # option 2: code from GitHub
        CODE_DIR = "/content/ECG-cardioAI"
        if os.path.exists(CODE_DIR):
            subprocess.run(["git", "-C", CODE_DIR, "pull", "-q"], check=True)
        else:
            subprocess.run(["git", "clone", "-q", REPO_URL, CODE_DIR], check=True)
    LOCAL_DIR = "/content/work"                        # fast local disk (deleted when session ends)
else:                                                  # running on the laptop
    CODE_DIR = os.path.abspath("..")
    DRIVE_DIR = CODE_DIR
    LOCAL_DIR = f"{CODE_DIR}/data"

sys.path.insert(0, f"{CODE_DIR}/src")
PREPARED_DIR = f"{DRIVE_DIR}/prepared" if IN_COLAB else f"{CODE_DIR}/data/prepared"
RUNS_DIR = f"{DRIVE_DIR}/runs"                         # trained models and results
os.makedirs(RUNS_DIR, exist_ok=True)
print("code:", CODE_DIR, "| prepared data:", PREPARED_DIR, "| runs:", RUNS_DIR)
'''

LOAD_DATA = '''
# ---- Load the prepared data (made by 00_data_preparation) ----
import pandas as pd
from ecg_cardioai import config, labels
from ecg_cardioai.prepare import TABLE_FILE, unpack_images

if IN_COLAB and not os.path.exists(f"{PREPARED_DIR}/{TABLE_FILE}"):
    # Prepared data not found (notebook 00 not run, or no Drive): prepare it now, ~5 minutes
    import shutil
    from ecg_cardioai.prepare import IMAGES_ZIP, prepare
    print("Prepared data not found - downloading and preparing it now (about 5 minutes) ...")
    subprocess.run([sys.executable, f"{CODE_DIR}/download_dataset.py", "--output", f"{LOCAL_DIR}/raw"], check=True)
    prepare(f"{LOCAL_DIR}/raw", LOCAL_DIR)             # images go to the fast local disk
    os.makedirs(PREPARED_DIR, exist_ok=True)
    for name in [TABLE_FILE, IMAGES_ZIP]:              # keep a copy for the next session
        shutil.copy(f"{LOCAL_DIR}/{name}", f"{PREPARED_DIR}/{name}")

table = pd.read_csv(f"{PREPARED_DIR}/{TABLE_FILE}", index_col="ecg_id")
IMAGE_DIR = unpack_images(PREPARED_DIR, LOCAL_DIR) if IN_COLAB else f"{PREPARED_DIR}/ecg_images"
print(f"{len(table):,} ECGs | images in {IMAGE_DIR}")
labels.summary(table)
'''

# --------------------------------------------------------------------------- 00 data preparation

DATA_PREP = [
    md(f"""
# 00 – Data Preparation
{colab_badge("00_data_preparation.ipynb")}

**Run this notebook once.** It prepares everything the model notebooks need:

1. Downloads PTB-XL + PTB-XL+ (free, PhysioNet) – about 2–3 minutes.
2. Gives every ECG one of the 4 classes (**AH, MI, HMI, NP**) and its split (train / validation / test).
3. Collects the patient details (age, sex, height, weight, heart rate, intervals, axes).
4. Draws every ECG as a 12-lead report image.
5. Saves the table and one images zip to Google Drive (`ECG-cardioAI/prepared/`).

> Colab: no GPU is needed for this notebook (Runtime → Change runtime type → CPU is fine).
"""),
    md("## 1. Setup"),
    code(SETUP),
    md("""
## 2. Download the dataset
Downloads only the parts we use (about 0.8 GB) and checks every file against PhysioNet's checksums.
On Colab it goes to the fast local disk; only the small prepared files are kept in Drive.
"""),
    code('''
RAW_DIR = "/content/raw" if IN_COLAB else f"{CODE_DIR}/data"
!python "{CODE_DIR}/download_dataset.py" --output "{RAW_DIR}"
'''),
    md("""
## 3. Labels, split and patient details
**Class rules** (from the cardiologists' statements in PTB-XL):

| Class | Rule |
|---|---|
| MI | heart-attack statement + infarction stage I, I-II or II (recent) |
| HMI | heart-attack statement + infarction stage III (old, healed) |
| AH | arrhythmia statement (e.g. atrial fibrillation, flutter, extra beats) and no heart attack |
| NP | only "normal ECG" + "normal sinus rhythm" |

ECGs that fit none of these (other diseases, unclear stage) are not used.
**Split:** official PTB-XL folds – train 1–8, validation 9, test 10 (a patient is never in two splits).
"""),
    code('''
from ecg_cardioai import config, labels

table = labels.build_table(f"{RAW_DIR}/ptb-xl", f"{RAW_DIR}/ptb-xl-plus")
labels.summary(table)
'''),
    md("**Patient details** – share of ECGs where each value is missing (filled in later, with a \"was missing\" flag):"),
    code('''
import pandas as pd

details = pd.DataFrame({
    "description": [v[3] for v in config.PATIENT_FEATURES.values()],
    "unit": [v[2] for v in config.PATIENT_FEATURES.values()],
    "missing %": (table[config.FEATURE_NAMES].isna().mean() * 100).round(1).values,
}, index=config.FEATURE_NAMES)
details
'''),
    md("Average patient details per class (a first look at what the details can tell):"),
    code('''
table.groupby("label")[config.FEATURE_NAMES].mean().reindex(config.CLASSES).round(1)
'''),
    md("""
## 4. Draw the ECG images and save to Drive
Each ECG becomes one report image (1000 × 500 px): 3 rows of 4 leads (2.5 s each) plus a 10 s
rhythm strip of lead II, on standard ECG grid paper (25 mm/s, 10 mm/mV).
Takes about 1–5 minutes. Safe to re-run: images already drawn are kept.
"""),
    code('''
import shutil
from ecg_cardioai.prepare import IMAGES_ZIP, TABLE_FILE, prepare

work_dir = f"{LOCAL_DIR}/prepared" if IN_COLAB else PREPARED_DIR
table = prepare(RAW_DIR, work_dir)

if IN_COLAB:  # keep only the small prepared files in Drive
    os.makedirs(PREPARED_DIR, exist_ok=True)
    for name in [TABLE_FILE, IMAGES_ZIP]:
        shutil.copy(f"{work_dir}/{name}", f"{PREPARED_DIR}/{name}")
print("Saved to", PREPARED_DIR, os.listdir(PREPARED_DIR))
'''),
    md("## 5. One example image per class"),
    code('''
import matplotlib.pyplot as plt
from PIL import Image
from ecg_cardioai.ecg_image import image_path

fig, axes = plt.subplots(4, 1, figsize=(14, 28))
for ax, label in zip(axes, config.CLASSES):
    ecg_id = table[(table["label"] == label) & (table["split"] == "train")].index[0]
    ax.imshow(Image.open(image_path(f"{work_dir}/ecg_images", ecg_id)).convert("RGB"))
    ax.set_title(f"{label} – {config.CLASS_NAMES[label]} (ECG {ecg_id})", fontsize=14)
    ax.axis("off")
plt.tight_layout()
'''),
    md("""
## Done
`ECG-cardioAI/prepared/` in Google Drive now holds:
- `ecg_table.csv` – one row per ECG: class, split, patient details
- `ecg_images.zip` – all report images (about 100 MB)

Next: open the model notebooks `01` – `05`.
"""),
]

# --------------------------------------------------------------------------- model notebooks

MODELS = [
    {
        "file": "01_baseline_cnn.ipynb", "key": "baseline_cnn", "title": "Baseline CNN",
        "about": """
**Baseline CNN** – a small CNN built and trained **from scratch** (~0.4M parameters):
4 blocks of *convolution → batch normalisation → ReLU → max-pooling*, then global average pooling.
It has no pretrained knowledge, so it shows what a simple model can learn from our ECG images alone.
Required by the project slides.
""",
    },
    {
        "file": "02_squeezenet.ipynb", "key": "squeezenet", "title": "SqueezeNet 1.1",
        "about": """
**SqueezeNet 1.1** – a tiny pretrained CNN (~0.8M parameters, about 3 MB).
Its "fire modules" first squeeze the channels with 1×1 filters and then expand them again,
giving AlexNet-level accuracy with about 50× fewer parameters.
Required by the project slides – supports the **low-cost hardware** point.
""",
    },
    {
        "file": "03_alexnet.ipynb", "key": "alexnet", "title": "AlexNet",
        "about": """
**AlexNet** (2012) – the first famous deep CNN, pretrained on ImageNet (~57M parameters).
5 convolution layers and 3 large fully connected layers. It is large for our data size,
so it uses a small learning rate for the pretrained part.
Required by the project slides – the classic reference model.
""",
    },
    {
        "file": "04_resnet18.ipynb", "key": "resnet18", "title": "ResNet-18",
        "about": """
**ResNet-18** – a modern standard CNN, pretrained on ImageNet (~11M parameters).
Its "skip connections" let the signal jump over layers, which makes deeper networks easy to train.
Recommended model – usually much more accurate than AlexNet while being 5× smaller.
""",
    },
    {
        "file": "05_efficientnet_b0.ipynb", "key": "efficientnet_b0", "title": "EfficientNet-B0",
        "about": """
**EfficientNet-B0** – an accurate and light pretrained CNN (~4M parameters).
It balances network depth, width and image resolution together, giving top accuracy for its size.
Recommended model – strengthens the **modest hardware** argument.
""",
    },
]


def model_notebook(m):
    m = {**m, **MODEL_SETTINGS[m["key"]]}
    m["batch"] = m["batch_size"]
    return [
        md(f"""
# {m["file"][:2]} – {m["title"]}
{colab_badge(m["file"])}
{m["about"]}
**This notebook trains two versions and compares them on the test set:**

| Version | Input |
|---|---|
| A | ECG image only |
| B | ECG image + patient details (fusion model) |

If **B scores higher than A**, the patient details improve prediction.

**Before running:** run `00_data_preparation` once, and choose
*Runtime → Change runtime type → T4 GPU*. Progress is saved to Drive after every epoch:
if Colab disconnects, just run all cells again – training continues where it stopped.
"""),
        md("## 1. Setup"),
        code(SETUP),
        md("## 2. Load the prepared data"),
        code(LOAD_DATA),
        md("""
## 3. Training settings
- **Main score: macro F1** – the average F1 of the 4 classes, so rare MI counts as much as common NP.
- **Class-weighted loss** – mistakes on rare classes (MI) cost more, so the model doesn't just say "Normal".
- **Early stopping** – keeps the epoch with the best validation macro F1 and stops when it no longer improves.
"""),
        code(f'''
from ecg_cardioai.training import TrainConfig, get_device

MODEL = "{m["key"]}"
SETTINGS = dict(
    epochs={m["epochs"]},          # maximum number of passes over the training data
    batch_size={m["batch"]},       # images per training step
    lr={m["lr"]:g},             # learning rate of the new layers
    backbone_lr={m["backbone_lr"]:g},    # learning rate of the image model{" (trained from scratch)" if m["key"] == "baseline_cnn" else " (pretrained: smaller)"}
    patience={m["patience"]},         # early stopping: epochs without improvement
    image_size=config.IMAGE_SIZE,  # (height, width) given to the model
    num_workers=2,
)
print("Device:", get_device(), "| image size:", config.IMAGE_SIZE)
'''),
        md("## 4. Version A – image only"),
        code('''
from ecg_cardioai.training import train

run_a = train(TrainConfig(MODEL, use_features=False, **SETTINGS), table, IMAGE_DIR, RUNS_DIR)
'''),
        md("## 5. Version B – image + patient details"),
        code('''
run_b = train(TrainConfig(MODEL, use_features=True, **SETTINGS), table, IMAGE_DIR, RUNS_DIR)
'''),
        md("""
## 6. Training curves
Validation macro F1 per epoch. A big gap between train and validation means the model is memorising
(overfitting) instead of learning.
"""),
        code('''
import matplotlib.pyplot as plt
from ecg_cardioai import evaluation

fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, run, title in zip(axes, [run_a, run_b], ["A – image only", "B – image + details"]):
    evaluation.plot_history(run, ax)
    ax.set_title(title)
plt.tight_layout()
'''),
        md("""
## 7. Final test (used once)
The test split (fold 10) was never used during training. Scores per class, confusion matrix,
model size and prediction speed on a normal CPU.
"""),
        code('''
results = [evaluation.evaluate_run(run, table, IMAGE_DIR) for run in [run_a, run_b]]
for r in results:
    evaluation.print_result(r)
    print()

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, r in zip(axes, results):
    evaluation.plot_confusion(r, ax)
plt.tight_layout()
'''),
        md("## 8. Summary – do the patient details help?"),
        code('''
summary = evaluation.compare_runs(RUNS_DIR)
summary = summary[summary["Model"] == evaluation.DISPLAY_NAMES[MODEL]].set_index("Version")
display(summary.round(3))

a, b = (r["macro_f1"] for r in results)
change = "improved" if b > a else "did not improve"
print(f"Patient details {change} macro F1: A = {a:.3f}  ->  B = {b:.3f}  ({b - a:+.3f})")
'''),
        md("""
**Saved in Drive** (`ECG-cardioAI/runs/`): one folder per version with the best model weights,
training history, settings, feature scaler (version B) and test scores. The comparison notebook
`06` and the Streamlit app read them from there.
"""),
    ]


# --------------------------------------------------------------------------- comparison notebook

COMPARISON = [
    md(f"""
# 06 – Model Comparison
{colab_badge("06_model_comparison.ipynb")}

Compares every trained model side by side on the same test set:
- 5 image models × 2 versions (A: image only, B: image + patient details)
- 1 extra baseline: **patient details only** (logistic regression, no image) – shows how much the ECG image adds

Run it after the model notebooks `01` – `05` (it shows whatever has finished so far). No GPU needed.
"""),
    md("## 1. Setup"),
    code(SETUP),
    code('''
import pandas as pd
from ecg_cardioai import config, evaluation
from ecg_cardioai.prepare import TABLE_FILE

table = pd.read_csv(f"{PREPARED_DIR}/{TABLE_FILE}", index_col="ecg_id")
'''),
    md("## 2. Baseline – patient details only (no image)"),
    code('''
baseline = evaluation.details_only_baseline(table, RUNS_DIR)
evaluation.print_result(baseline)
'''),
    md("## 3. All results (test set, sorted by macro F1)"),
    code('''
results = evaluation.compare_runs(RUNS_DIR).sort_values("Macro F1", ascending=False)
results.to_csv(f"{RUNS_DIR}/comparison.csv", index=False)
results.reset_index(drop=True).style.format(precision=3).background_gradient(
    subset=["Macro F1", "F1 MI"], cmap="Greens")
'''),
    md("## 4. Image only (A) vs image + patient details (B)"),
    code('''
import matplotlib.pyplot as plt

image_runs = results[results["Version"].str.startswith(("A", "B"))]
pivot = image_runs.pivot(index="Model", columns="Version", values="Macro F1")
ax = pivot.plot.bar(figsize=(9, 4.5), rot=0)
base = results.loc[results["Version"].str.startswith("Details"), "Macro F1"]
if len(base):
    ax.axhline(base.iloc[0], color="gray", ls="--", label="Details only (no image)")
ax.set_ylabel("Test macro F1")
ax.set_title("Do the patient details help?")
ax.legend(loc="lower right")
plt.tight_layout()
'''),
    md("## 5. The hardest class – MI (recent heart attack)"),
    code('''
pivot_mi = image_runs.pivot(index="Model", columns="Version", values="F1 MI")
ax = pivot_mi.plot.bar(figsize=(9, 4.5), rot=0, color=["#c9a227", "#b5452f"])
ax.set_ylabel("Test F1 – MI")
ax.set_title("MI detection per model")
plt.tight_layout()
'''),
    md("## 6. Accuracy vs model size (low-cost hardware)"),
    code('''
fig, ax = plt.subplots(figsize=(8, 5))
for version, marker in [("A (image only)", "o"), ("B (image + details)", "s")]:
    part = image_runs[image_runs["Version"] == version]
    ax.scatter(part["Params (M)"], part["Macro F1"], marker=marker, s=70, label=version)
    for _, row in part.iterrows():
        ax.annotate(row["Model"], (row["Params (M)"], row["Macro F1"]), fontsize=8,
                    xytext=(5, 3), textcoords="offset points")
ax.set_xscale("log")
ax.set_xlabel("Parameters (millions, log scale)")
ax.set_ylabel("Test macro F1")
ax.legend()
plt.tight_layout()
'''),
    md("## 7. Confusion matrix of the best model"),
    code('''
import json
from pathlib import Path

best = image_runs.iloc[0]
best_result = max((json.loads(p.read_text()) for p in Path(RUNS_DIR).glob("*/test_metrics.json")
                   if not p.parent.name.startswith("details_only")), key=lambda r: r["macro_f1"])
evaluation.print_result(best_result)
evaluation.plot_confusion(best_result)
plt.title(f"Best: {best['Model']} – {best['Version']}", fontsize=10)
plt.tight_layout()
'''),
    md("""
## 8. Conclusions
*(fill in after all runs are finished)*
- Best model:
- Did the patient details help (B vs A)?
- Which classes are confused most (expected: MI vs HMI)?
- Smallest model with good accuracy (low-cost hardware):
"""),
]


if __name__ == "__main__":
    save("00_data_preparation.ipynb", DATA_PREP)
    for m in MODELS:
        save(m["file"], model_notebook(m))
    save("06_model_comparison.ipynb", COMPARISON)
