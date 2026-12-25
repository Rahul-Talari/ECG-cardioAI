# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Multimodal classification of 12-lead ECGs into 4 classes – **AH** (abnormal heartbeat), **MI** (recent infarction), **HMI** (old infarction), **NP** (normal) – from a rendered ECG report image plus 12 patient details. Dataset: PTB-XL v1.0.3 + PTB-XL+ v1.0.1 (PhysioNet, free; the user insists on free/open data only). Four image backbones (Baseline CNN, ResNet-18, EfficientNet-B0, and ConvNeXt-Tiny added 2026-12-25; AlexNet and SqueezeNet were dropped on 2026-12-08), each trained as version **A** (image only) and **B** (image + details). Training was done on Google Colab (free T4) and is finished. The laptop has a GTX 1650 4 GB (CUDA torch in `.venv` via `uv pip`, not in `pyproject.toml`), currently switched off by the user (`prime-select`). The Streamlit app is `project_web_app/app.py`. The project report, slides and figures are in `project_submission_docs/`.

## Project Status (last updated 2026-12-25)

**Done**
- Planning notes `project_notes_for_understanding/01`–`04`; `download_dataset.py`; data in `dataset/` (also pushed to GitHub, except the images zip).
- All code is inside the notebooks (`src/ecg_cardioai/` was moved into them and deleted on 2026-12-25, at the user's request); notebooks `00`–`05` in `project_trained_notebooks/` (the user renumbered on 2026-12-25: `04` = ConvNeXt-Tiny, `05` = comparison); Streamlit app in `project_web_app/`.
- Folders renamed by the user on 2026-12-09: data→dataset, app→project_web_app, notebooks→project_trained_notebooks, project_notes→project_notes_for_understanding, docs→project_submission_docs.
- **All 4 models trained on Colab.** Final test macro F1 (also in `project_submission_docs/figures/results.csv`):
  ConvNeXt-Tiny B 0.755, A 0.741 · ResNet-18 A 0.754, B 0.752 · EfficientNet-B0 B 0.734, A 0.718 · Baseline CNN A 0.660, B 0.659 · details-only 0.461.
  ConvNeXt-Tiny B and ResNet-18 A are practically tied (0.001). Patient details give no clear gain (better for 2 of 4 models, mean +0.007); MI is the weakest class (F1 ≈ 0.4–0.5, 21 test cases).
- EfficientNet-B0 B was cut off at epoch 10 (early-stop counter 5/6); its best checkpoint (epoch 5) was used as-is. EfficientNet A/B were tested locally on CPU. All "CPU ms/image" values were re-measured on the laptop CPU (34–45 ms per ECG), so they are comparable. ConvNeXt-Tiny takes about 110 ms (timed on the laptop with untrained weights).
- The EfficientNet scores in the output of notebook `03` (0.736 / 0.705) are from an earlier run that never reached Drive; the saved runs score 0.718 / 0.734, which is what all documents use.

- Streamlit app checked with the final runs of all 4 models (starts on ConvNeXt-Tiny B). `project_web_app/download_models.py` downloads missing runs from the public Drive folder on first start; `extra_test_scores/` holds the EfficientNet-B0 scores, which are not in Drive.
- `project_submission_docs/` rebuilt on 2026-12-09, updated with the ConvNeXt-Tiny results on 2026-12-25: `ECG_CVD_Review0_Slides.pptx` (19 slides) and `ECG_CVD_Report.docx` (100-page project book), plus `figures/`. The book has no college certificate/declaration/acknowledgement pages (college details unknown).
- Version B detail network input = 17 (12 features + 5 `_missing` flags: height, weight, pr, p_axis, t_axis).

**Next**
1. User to re-run the comparison notebook (`05`): its saved output has no ConvNeXt-Tiny or EfficientNet-B0.
2. User to commit and push.

**Open items**
- Optional additions to `dataset/README.md` offered (class rules, image description, columns never used as input).
- Confirm the infarction-stage meanings (I/II = recent, III = old) against the PTB-XL paper.
- App inputs: uploaded real scans/photos look different from our rendered images – decide how the app handles this.

## Commands

```bash
python3 download_dataset.py [--output DIR]      # PTB-XL + PTB-XL+ into ./dataset (stdlib only, resumable, SHA-256 verified)
.venv/bin/streamlit run project_web_app/app.py   # the app, http://localhost:8501
```

`pyproject.toml` declares no dependencies; code needs torch, torchvision, pandas, numpy, pillow, scikit-learn, matplotlib (all preinstalled on Colab). There is no test suite. To smoke-test a notebook, run a copy of it on a tiny per-class subset of `ecg_table.csv` with `epochs=1` and a small `image_size`.

## Architecture

The code lives in section 2 ("Project code") of each notebook. `01`–`04` each hold the full code; `00` and `05` hold only the parts they use. `project_web_app/ecg_model.py` is the app's own copy (settings, `FeatureScaler`, `image_transform`, `FusionModel`, `load_run`). **There is no shared package: a code change must be repeated in every copy.**

Pipeline:

1. `download_dataset.py` reads only the `records100/` byte range of the remote PTB-XL zip (range requests via `RemoteZipFile`) and verifies against PhysioNet's `SHA256SUMS.txt`; PTB-XL+ feature hashes are hard-coded.
2. `build_table` → one row per ECG with `label`, `label_idx`, `split` and raw patient details. Rules live in the settings cell (2.1) and are applied in priority order MI → HMI → AH → NP; MI-coded ECGs with unknown or "Stadium II-III" stage are excluded. Split = official `strat_fold` (1–8 train, 9 val, 10 test).
3. `render` draws a 1000×500 palette PNG (3×4 lead grid of 2.5 s + 10 s lead-II strip, 25 mm/s, 10 mm/mV). `prepare` renders all 10,336 images and zips them; in Colab, only `ecg_table.csv` + `ecg_images.zip` are stored in Drive and `unpack_images` extracts them to local disk each session.
4. `FeatureScaler` (median fill + `_missing` flags + standardisation, fitted on train only, saved as `feature_scaler.json` per run) and `ECGDataset` → `(image, features, label)`. Models get `IMAGE_SIZE = (256, 512)` (keeps the report's 1:2 shape).
5. `FusionModel(model_name, n_features)` – `n_features=0` is version A. Backbones have their ImageNet heads replaced by `Identity`; `parameter_groups` gives the pretrained backbone a smaller LR.
6. `train` writes `runs/<model>__A_image_only|B_image_details/` with `last.pt` (resume state, deleted when done), `best_model.pt` (best val macro F1), `history.csv`, `config.json`, and a `DONE` marker that makes re-runs skip the run.
7. `evaluate_run` writes `<split>_metrics.json`; `compare_runs` aggregates all runs; `details_only_baseline` is a logistic-regression reference stored as a run of its own.

Key invariants:
- **Never use as model input**: `scp_codes`, `report`, `infarction_stadium*`, `extra_beats`, medical history (label leakage), or `device`/`site`/`nurse`/`recording_date` (shortcuts).
- `PATIENT_FEATURES` is the contract with the Streamlit app – only report-level values a user can type. Changing it changes `n_features`, so existing runs no longer match the code.
- `CLASSES` order defines `label_idx`; don't reorder it.
- Main metric is macro F1 (MI has only 238 ECGs, 21 in test); loss is class-weighted.

## Notebooks

The notebooks were first generated by a builder script (removed 2026-12-09); they now hold the Colab training outputs, so edit them directly. All notebooks share one setup cell: in Colab it mounts Drive (`/content/drive/MyDrive/ECG-cardioAI`), uses `DRIVE_DIR/code` if present or else clones the GitHub repo (only needed for `download_dataset.py`); locally it uses the repo, `dataset/prepared/` and `runs/`. Order: `00` data preparation → `01`–`04` one per model (A and B) → `05` comparison (run last).

## Working with this user

- The user has no medical/ML background: explanations must be simple and short, step by step, confirming each step before moving on.
- Planning notes live in `project_notes_for_understanding/*.md` (numbered, each with an `## Index` of GitHub-style anchors and `[↑ Back to index](#index)` after each section); keep them consistent with the code when decisions change.
- `dataset/` is in git except `dataset/prepared/ecg_images.zip`; `runs/` is git-ignored.
