# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Multimodal classification of 12-lead ECGs into 4 classes – **AH** (abnormal heartbeat), **MI** (recent infarction), **HMI** (old infarction), **NP** (normal) – from a rendered ECG report image plus 12 patient details. Dataset: PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (PhysioNet, free; the user insists on free/open data only). Three image backbones (Baseline CNN, ResNet-18, EfficientNet-B0; AlexNet and SqueezeNet were dropped on 2026-12-08 to keep 3 models), each trained as version **A** (image only) and **B** (image + details). Training happens on Google Colab (free T4); the user also trains locally with `train_local.py` on a GTX 1650 4 GB (CUDA torch installed in `.venv` via `uv pip`, not in `pyproject.toml`; no Tensor Cores, so mixed precision is auto-disabled there and EfficientNet uses batch 12). The Streamlit app is `app/app.py`. The Word report and Review-0 slides in `docs/` are updated only after development is finished.

## Project Status (last updated 2026-12-07)

**Done**
- Planning notes `project_notes/01`–`04`: domain basics, problem statement, final title, dataset research and choice (PTB-XL + PTB-XL+), model selection (3 criteria), training plan, model explainer.
- `download_dataset.py` (PTB-XL + PTB-XL+); data downloaded and verified in `data/`.
- Shared code `src/ecg_cardioai/`: labels, image rendering, data loading, 3 models + fusion, training with resume, evaluation.
- Data prepared locally: `data/prepared/` – 10,336 ECGs (NP 7,252, AH 1,897, HMI 949, MI 238), images zip 106 MB.
- Notebooks `00`–`04` generated and smoke-tested locally (tiny subset, CPU).
- First real result: patient-details-only logistic regression, test macro F1 = 0.46 (the bar the image models must beat).
- `README.md`, `data/README.md`, folder cleanup (`docs/`).

- Streamlit app `app/app.py`: **Predict** tab (model + version picker, upload or test-set example, 12 detail inputs, class confidences) and **Model performance** tab (`app/performance.py`: headline tiles, auto-written findings, A-vs-B bars, per-class F1 heatmap, size-vs-accuracy, results table, per-model confusion matrix + training curve). Light and dark themes in `.streamlit/config.toml` (localhost only). Class/version colours were validated with the dataviz palette checker (colour-blind safe, both themes) – keep them.

**In progress**
- Local training with `train_local.py`, one model at a time (logs in `runs/train_log_<model>.txt`); started with `baseline_cnn`. Order: baseline_cnn → resnet18 → efficientnet_b0.
- Code is **not yet committed or pushed** to GitHub (Colab notebooks clone it from there) – needs the user's go-ahead.

**Next**
1. Finish training of all 3 models (A + B); run `04_model_comparison` for the final table and charts.
2. Review results; tune settings if needed.
3. Commit + push to GitHub (optionally also train on Colab).
4. Update the Word report and PPT in `docs/` with the new title, dataset, models and results.

**Open items**
- Delete the old Mendeley files in `data/raw/` (waiting for the user's confirmation); then remove the "Old files" note in `data/README.md`.
- Optional additions to `data/README.md` offered (class rules, image description, columns never used as input).
- Confirm the infarction-stage meanings (I/II = recent, III = old) against the PTB-XL paper.
- App inputs: uploaded real scans/photos look different from our rendered images – decide how the app handles this.

## Commands

```bash
python3 download_dataset.py [--output DIR]      # PTB-XL + PTB-XL+ into ./data (stdlib only, resumable, SHA-256 verified)
python3 notebooks/build_notebooks.py            # regenerate ALL notebooks from the template
.venv/bin/python train_local.py [model ...]     # train + test models locally, one by one (resumable)
.venv/bin/streamlit run app/app.py              # the app, http://localhost:8501
PYTHONPATH=src python -c "from ecg_cardioai.prepare import prepare; prepare('data', 'data/prepared')"   # table + images + zip (~1 min)
```

`pyproject.toml` declares no dependencies; code needs torch, torchvision, pandas, numpy, pillow, scikit-learn, matplotlib (all preinstalled on Colab). There is no test suite. To smoke-test code changes, train on a tiny per-class subset with small images and `num_workers=0`:

```python
import pandas as pd
from ecg_cardioai.training import TrainConfig, train
from ecg_cardioai.evaluation import evaluate_run
t = pd.read_csv("data/prepared/ecg_table.csv", index_col="ecg_id")
small = pd.concat([g.groupby("label").head(10) for _, g in t.groupby("split")])
run = train(TrainConfig("resnet18", True, epochs=1, num_workers=0, image_size=(128, 256)), small, "data/prepared/ecg_images", "/tmp/runs")
evaluate_run(run, small, "data/prepared/ecg_images", num_workers=0)
```

## Architecture

Pipeline (package `src/ecg_cardioai/`, imported by notebooks via `sys.path.insert(0, f"{CODE_DIR}/src")`):

1. `download_dataset.py` reads only the `records100/` byte range of the remote PTB-XL zip (range requests via `RemoteZipFile`) and verifies against PhysioNet's `SHA256SUMS.txt`; PTB-XL+ feature hashes are hard-coded.
2. `labels.build_table` → one row per ECG with `label`, `label_idx`, `split` and raw patient details. Rules live in `config.py` and are applied in priority order MI → HMI → AH → NP; MI-coded ECGs with unknown or "Stadium II-III" stage are excluded. Split = official `strat_fold` (1–8 train, 9 val, 10 test).
3. `ecg_image.render` draws a 1000×500 palette PNG (3×4 lead grid of 2.5 s + 10 s lead-II strip, 25 mm/s, 10 mm/mV). `prepare.prepare` renders all 10,336 images and zips them; in Colab, only `ecg_table.csv` + `ecg_images.zip` are stored in Drive and `unpack_images` extracts them to local disk each session.
4. `data.FeatureScaler` (median fill + `_missing` flags + standardisation, fitted on train only, saved as `feature_scaler.json` per run) and `ECGDataset` → `(image, features, label)`. Models get `config.IMAGE_SIZE = (256, 512)` (keeps the report's 1:2 shape).
5. `models.FusionModel(model_name, n_features)` – `n_features=0` is version A. Backbones have their ImageNet heads replaced by `Identity`; `parameter_groups` gives the pretrained backbone a smaller LR.
6. `training.train` writes `runs/<model>__A_image_only|B_image_details/` with `last.pt` (resume state, deleted when done), `best_model.pt` (best val macro F1), `history.csv`, `config.json`, and a `DONE` marker that makes re-runs skip the run.
7. `evaluation.evaluate_run` writes `<split>_metrics.json`; `compare_runs` aggregates all runs; `details_only_baseline` is a logistic-regression reference stored as a run of its own.

Key invariants:
- **Never use as model input**: `scp_codes`, `report`, `infarction_stadium*`, `extra_beats`, medical history (label leakage), or `device`/`site`/`nurse`/`recording_date` (shortcuts).
- `config.PATIENT_FEATURES` is the contract with the future Streamlit app – only report-level values a user can type. Changing it changes `n_features`, so existing runs no longer match the code.
- `config.CLASSES` order defines `label_idx`; don't reorder it.
- Main metric is macro F1 (MI has only 238 ECGs, 21 in test); loss is class-weighted.

## Notebooks

`notebooks/*.ipynb` are **generated** – edit `notebooks/build_notebooks.py` and re-run it rather than editing the `.ipynb` files. All notebooks share one setup cell: in Colab it mounts Drive (`/content/drive/MyDrive/ECG-cardioAI`), uses code from `DRIVE_DIR/code` if present or else clones the GitHub repo (so code changes must be pushed before Colab sees them); locally it uses the repo, `data/prepared/` and `runs/`. Order: `00` data preparation → `01`–`03` one per model (A and B) → `04` comparison.

## Working with this user

- The user has no medical/ML background: explanations must be simple and short, step by step, confirming each step before moving on.
- Planning notes live in `project_notes/*.md` (numbered, each with an `## Index` of GitHub-style anchors and `[↑ Back to index](#index)` after each section); keep them consistent with the code when decisions change.
- `data/` is git-ignored except `data/README.md`; `runs/` is git-ignored.
