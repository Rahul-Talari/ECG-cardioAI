# ECG CardioAI

This project is a learning and research project about reading ECG heart signals with
computer models. It uses the public PTB-XL ECG dataset and includes five trained models,
five training notebooks, and a small web app for trying the models.

> **Important:** This project is for learning and research only. Its results are not
> checked for medical use. Do not use them to diagnose or make treatment decisions.

## What is included

- **A web app** to view an ECG signal, see model scores, and compare model results.
- **Five models:** 1D CNN, BiLSTM, ResNet1D, InceptionTime, and CNN-BiLSTM.
- **Five notebooks** that show how each model is trained and evaluated.
- **Saved model files and evaluation results** in `outputs/`.
- **A downloader** for getting PTB-XL from PhysioNet.

The models look for five broad ECG label groups: NORM, MI, STTC, CD, and HYP. These are
experimental predictions, not medical diagnoses.

For a simple explanation of the models, data sources, input files, and saved results,
see the [Project Guide](PROJECT_GUIDE.md).

## Start the web app

You need [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer.

From this project folder, install the project packages:

```bash
uv sync
```

Then start the app:

```bash
uv run streamlit run app.py
```

The app opens in your web browser. It needs the trained model files and metric files in
`outputs/`. Those files are included in this project folder.

## Try an ECG

In the left side of the app, choose either:

1. **PTB-XL test-fold record** to view an example from the dataset, or
2. **Upload waveform CSV** to try your own ECG data.

An uploaded CSV must contain exactly 1,000 rows and these 12 columns:

```text
I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
```

That is a 10-second recording sampled 100 times per second. The app processes uploaded
files in memory; it does not save them in the project folder. Results are scores from
the selected model and are not calibrated medical probabilities.

## Get the PTB-XL dataset

The dataset is only needed to browse PTB-XL records or train the models. If it is not
already on your computer, download it from the project folder with:

```bash
uv run python download_ptbxl.py
```

This downloads PTB-XL version 1.0.3 into `data/ptb-xl/1.0.3/`. The dataset is large, so
the download can take a while. The `data/` folder is kept on your computer and is
excluded from Git so the large dataset is not accidentally added to version control.

## Train the models again

Open the notebooks in `notebooks/` with VS Code's Jupyter support, select this project's
Python environment, and run a notebook's cells from top to bottom. The notebooks use
the shared helper file `notebooks/ptbxl_common.py`.

The notebooks use the official PTB-XL patient-level folds: folds 1-8 for training,
fold 9 for validation, and fold 10 for testing. They save the trained model files and
evaluation results in `outputs/`.

## Project files

```text
app.py                       Streamlit web app
download_ptbxl.py            Downloads the PTB-XL dataset
notebooks/                   Five model training notebooks and shared helper
outputs/                     Trained models and evaluation results
data/                         Downloaded dataset (kept local)
pyproject.toml               Project packages and Python requirement
uv.lock                      Exact package versions used by uv
```

## How results are compared

The app shows Macro F1, Macro AUROC, and Macro AUPRC for the selected model, and lets
you compare all five models. These numbers summarize performance on the held-out PTB-XL
test fold; they do not guarantee how a model will perform on other ECGs.

## Dataset reference

Wagner et al. (2020), [PTB-XL: A Large Publicly Available ECG Dataset](https://doi.org/10.1038/s41597-020-0495-6).
