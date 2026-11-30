# Project Guide

This guide explains the project in everyday language: where the ECG data comes from,
what each model does, what you can give the app, and what files it creates.

## The basic idea

An ECG is a recording of the heart's electrical activity. This project gives a 10-second,
12-lead ECG to a computer model. The model returns a score for each of five label groups.
The app shows those scores and can compare how the five models performed on the PTB-XL
test records.

The label groups are:

- **NORM** - an ECG marked as normal in the dataset
- **MI** - myocardial infarction, commonly called a heart attack
- **STTC** - changes involving parts of the ECG called the ST segment and T wave
- **CD** - conduction disturbance, a change in how electrical signals travel through
  the heart
- **HYP** - hypertrophy, increased thickness or size of the heart muscle

These are broad labels used by the dataset, not diagnoses from the app. A single ECG can
have more than one label, so the models give a separate score for each group instead of
choosing only one answer.

## A few ECG basics

- **Leads are different views.** A 12-lead ECG records the heart's electrical activity
  from 12 viewpoints. They are not 12 separate heartbeats.
- **Samples are measurements over time.** At 100 Hz, each lead is measured 100 times
  every second. A 10-second recording therefore has 1,000 measurements for each lead.
- **The signal has strength as well as shape.** The app's waveform plot shows time in
  seconds and signal strength in millivolts (mV).
- **A label is not a diagnosis.** Dataset labels are used to teach and test models.
  A trained model can make mistakes and is not a substitute for clinical assessment.

## Where the data comes from

The project uses **PTB-XL version 1.0.3**, a public ECG research dataset available from
[PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/). The download script saves it
under `data/ptb-xl/1.0.3/`.

The main dataset files are:

- `ptbxl_database.csv` - information about each ECG record, including its dataset fold.
- `scp_statements.csv` - information used to group ECG findings into the five labels.
- WFDB `.hea` and `.dat` files - the ECG signal itself and information about that signal.

The dataset folder stays on your computer and is excluded from Git because it is large.
Use `uv run python download_ptbxl.py` if it is not already there.

## Where app inputs come from

The app has two input choices:

1. **A PTB-XL example:** choose an ECG record from the official test fold (fold 10).
   The app reads its signal from the downloaded dataset.
2. **Your own CSV:** upload one 10-second ECG recording with exactly 1,000 rows and
   these 12 columns: `I`, `II`, `III`, `aVR`, `aVL`, `aVF`, `V1`, `V2`, `V3`, `V4`,
   `V5`, and `V6`. The signal must be sampled at 100 Hz, and the values must be numbers.

The app prepares each lead in the same way before giving it to a model. Uploaded files
are processed in memory and are not saved to the project folder. Uploaded recordings
do not have known PTB-XL labels, so the app cannot show reference labels for them.

## The five models

All five models receive the same 12 ECG leads and learn to recognize patterns linked to
the five label groups. They look for patterns in different ways:

- **1D CNN** - looks for useful shapes in nearby parts of the ECG signal.
- **BiLSTM** - looks at how the signal changes over time, in both directions.
- **ResNet1D** - uses connected layers to learn signal patterns at different stages.
- **InceptionTime** - looks for signal patterns using several window sizes.
- **CNN-BiLSTM** - uses a CNN to find signal shapes, then a BiLSTM to study how they
  change over time.

The training notebooks are in `notebooks/`. Each numbered notebook trains one model.
They share data loading and training code from `notebooks/ptbxl_common.py`.

To keep the evaluation fair, the notebooks use PTB-XL's official patient-level folds:
folds 1-8 for training, fold 9 for choosing a decision threshold, and fold 10 for the
final test results.

## Understanding the app's results

For each label, the app shows a score from 0% to 100%. These scores help compare model
outputs, but they are **not calibrated medical probabilities**. For example, an 80%
score does not mean there is an established 80% chance that a person has that condition.
The app also shows labels that pass a cutoff chosen using the validation fold.

The comparison page shows these measures:

- **Macro F1** - summarizes correct and incorrect label choices while giving each label
  equal importance.
- **Macro AUROC** - summarizes how well the model ranks records with a label above
  records without it.
- **Macro AUPRC** - summarizes how well the model finds records with a label, especially
  when that label is less common.
- **Micro F1** - summarizes all label choices together.

Higher scores generally indicate better results on the tested data. They do not promise
the same performance on a different ECG or on a real patient.

## What is saved in `outputs/`

Each model has two files:

- `*_best.pt` - the model's learned settings. The app needs this file to make predictions.
- `*_metrics.json` - the model's evaluation results and its validation-selected
  threshold. The app needs this file to show scores and comparisons.

The filename prefix tells you which model the file belongs to: `1d_cnn`, `bilstm`,
`resnet1d`, `inceptiontime`, or `cnn_bilstm`. The notebooks create or update these files
when training and evaluating a model.

## Which project files do what

| File or folder | What it is for |
| --- | --- |
| `app.py` | The Streamlit web app you use in a browser. |
| `download_ptbxl.py` | Downloads the PTB-XL dataset from PhysioNet. |
| `notebooks/01_1d_cnn_ptbxl.ipynb` | Training steps for the 1D CNN model. |
| `notebooks/02_bilstm_ptbxl.ipynb` | Training steps for the BiLSTM model. |
| `notebooks/03_resnet1d_ptbxl.ipynb` | Training steps for the ResNet1D model. |
| `notebooks/04_inceptiontime_ptbxl.ipynb` | Training steps for the InceptionTime model. |
| `notebooks/05_cnn_bilstm_ptbxl.ipynb` | Training steps for the CNN-BiLSTM model. |
| `notebooks/ptbxl_common.py` | Shared data preparation, training, and evaluation code. |
| `data/` | The downloaded PTB-XL data, stored locally. |
| `outputs/` | Saved model settings and evaluation results. |
| `pyproject.toml` and `uv.lock` | The package list and exact package versions for the project. |

## Important note

This is a learning and research project, not a medical tool. Do not use the app's output
to diagnose, treat, or make decisions about anyone's health.
