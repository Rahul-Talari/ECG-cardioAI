# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Multimodal classification of 12-lead ECGs into 4 classes – **AH** (abnormal heartbeat), **MI** (recent infarction), **HMI** (old infarction), **NP** (normal) – from a rendered ECG report image plus 12 patient details. Dataset: PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (PhysioNet, free; the user insists on free/open data only). Three image backbones (Baseline CNN, ResNet-18, EfficientNet-B0; AlexNet and SqueezeNet were dropped on 2026-12-08 to keep 3 models), each trained as version **A** (image only) and **B** (image + details). Training was done on Google Colab (free T4) and is finished. The laptop has a GTX 1650 4 GB (CUDA torch in `.venv` via `uv pip`, not in `pyproject.toml`), currently switched off by the user (`prime-select`). The Streamlit app is `project_web_app/app.py`. The project report, slides and figures are in `project_submission_docs/`.

## Project Status (last updated 2026-12-09)

**Done**
- Planning notes `project_notes_for_understanding/01`–`04`; `download_dataset.py`; data in `dataset/` (also pushed to GitHub, except the images zip).
- Shared code `src/ecg_cardioai/`; notebooks `00`–`04` in `project_trained_notebooks/`; Streamlit app in `project_web_app/`.
- Folders renamed by the user on 2026-12-09: data→dataset, app→project_web_app, notebooks→project_trained_notebooks, project_notes→project_notes_for_understanding, docs→project_submission_docs.
- **All 3 models trained on Colab** (user will not train more). Runs copied from Drive into `runs/`. Final test macro F1 (`runs/comparison.csv`):
  ResNet-18 A 0.754, B 0.752 · EfficientNet-B0 B 0.734, A 0.718 · Baseline CNN A 0.660, B 0.659 · details-only 0.461.
  Patient details give no clear gain; MI is the weakest class (F1 ≈ 0.4–0.5, 21 test cases).
- EfficientNet-B0 B was cut off at epoch 10 (early-stop counter 5/6); its best checkpoint (epoch 5) was used as-is. EfficientNet A/B were tested locally on CPU. All "CPU ms/image" values were re-measured on the laptop CPU (34–45 ms per ECG), so they are comparable.

- Streamlit app checked with the final runs (starts on the best model, ResNet-18 A).
- `project_submission_docs/` rebuilt on 2026-12-09: `ECG_CVD_Review0_Slides.pptx` (19 slides) and `ECG_CVD_Report.docx` (33-page project book), plus `figures/`. The book has no college certificate/declaration/acknowledgement pages (college details unknown). This folder is not yet committed to git, so README images don't show on GitHub until it is.
- Version B detail network input = 17 (12 features + 5 `_missing` flags: height, weight, pr, p_axis, t_axis).

**Next**
1. User to commit and push (including `project_submission_docs/`).

**Open items**
- Optional additions to `dataset/README.md` offered (class rules, image description, columns never used as input).
- Confirm the infarction-stage meanings (I/II = recent, III = old) against the PTB-XL paper.
- App inputs: uploaded real scans/photos look different from our rendered images – decide how the app handles this.

## Commands

```bash
python3 download_dataset.py [--output DIR]      # PTB-XL + PTB-XL+ into ./dataset (stdlib only, resumable, SHA-256 verified)
.venv/bin/streamlit run project_web_app/app.py   # the app, http://localhost:8501
PYTHONPATH=src python -c "from ecg_cardioai.prepare import prepare; prepare('dataset', 'dataset/prepared')"   # table + images + zip (~1 min)
```

`pyproject.toml` declares no dependencies; code needs torch, torchvision, pandas, numpy, pillow, scikit-learn, matplotlib (all preinstalled on Colab). There is no test suite. To smoke-test code changes, train on a tiny per-class subset with small images and `num_workers=0`:

```python
import pandas as pd
from ecg_cardioai.training import TrainConfig, train
from ecg_cardioai.evaluation import evaluate_run
t = pd.read_csv("dataset/prepared/ecg_table.csv", index_col="ecg_id")
small = pd.concat([g.groupby("label").head(10) for _, g in t.groupby("split")])
run = train(TrainConfig("resnet18", True, epochs=1, num_workers=0, image_size=(128, 256)), small, "dataset/prepared/ecg_images", "/tmp/runs")
evaluate_run(run, small, "dataset/prepared/ecg_images", num_workers=0)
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

The notebooks were first generated by a builder script (removed 2026-12-09); they now hold the Colab training outputs, so edit them directly. All notebooks share one setup cell: in Colab it mounts Drive (`/content/drive/MyDrive/ECG-cardioAI`), uses code from `DRIVE_DIR/code` if present or else clones the GitHub repo (so code changes must be pushed before Colab sees them); locally it uses the repo, `dataset/prepared/` and `runs/`. Order: `00` data preparation → `01`–`03` one per model (A and B) → `04` comparison.

## Working with this user

- The user has no medical/ML background: explanations must be simple and short, step by step, confirming each step before moving on.
- Planning notes live in `project_notes_for_understanding/*.md` (numbered, each with an `## Index` of GitHub-style anchors and `[↑ Back to index](#index)` after each section); keep them consistent with the code when decisions change.
- `dataset/` is in git except `dataset/prepared/ecg_images.zip`; `runs/` is git-ignored.
