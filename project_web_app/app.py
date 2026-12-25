"""ECG-cardioAI – Streamlit app.

Upload a 12-lead ECG image (or load a test-set example), enter the patient details, choose a
trained model, and get the predicted class (AH / MI / HMI / NP) with the confidence for each class.

Run from the project folder:
    streamlit run project_web_app/app.py

Trained models are read from runs/. Missing models are downloaded from Google Drive when the app
starts (download_models.py). To use another folder, set the ECG_RUNS_DIR environment variable;
nothing is downloaded then.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

import download_models  # gets missing models, project_web_app/download_models.py
import performance  # the "Model performance" tab, project_web_app/performance.py
from ecg_model import (CLASSES, DISPLAY_NAMES, MODEL_NAMES, PATIENT_FEATURES, image_path,
                       image_transform, load_run)  # project_web_app/ecg_model.py

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get("ECG_RUNS_DIR", ROOT / "runs"))
PREPARED_DIR = ROOT / "dataset" / "prepared"
DEVICE = torch.device("cpu")  # prediction needs very little computing power

CLASS_INFO = {
    "AH": ("Abnormal Heartbeat", "The heart rhythm is irregular or has extra beats "
           "(for example atrial fibrillation, flutter or premature beats)."),
    "MI": ("Myocardial Infarction", "Signs of a recent heart attack – part of the heart muscle "
           "is not getting enough blood."),
    "HMI": ("History of MI", "Signs of an old, healed heart attack that left a lasting mark on the ECG."),
    "NP": ("Normal", "Normal ECG with a normal heart rhythm."),
}
VERSIONS = {"A": "Image only", "B": "Image + patient details"}

# Short labels and input limits (min, max, step) for the patient details
FIELDS = {
    "age": ("Age (years)", 1, 90, 1),
    "height": ("Height (cm)", 100, 230, 1),
    "weight": ("Weight (kg)", 20, 250, 1),
    "heart_rate": ("Heart rate (bpm)", 20, 250, 1),
    "pr": ("PR (ms)", 40, 600, 2),
    "qrs": ("QRS (ms)", 30, 250, 2),
    "qt": ("QT (ms)", 150, 750, 2),
    "qtc": ("QTc (ms)", 150, 850, 2),
    "p_axis": ("P axis (°)", -180, 360, 1),
    "r_axis": ("R axis (°)", -180, 360, 1),
    "t_axis": ("T axis (°)", -180, 360, 1),
}

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1320px;}
[data-testid="stSidebar"] .block-container {padding-top: 1.2rem;}
h1 {font-size: 1.75rem !important; margin-bottom: 0 !important;}
.subtitle {opacity: 0.72; font-size: 0.95rem; margin-top: 0.15rem;}
.disclaimer {color: #c08f1a; font-size: 0.82rem; text-align: right; padding-top: 1.5rem;}
.section {font-size: 0.78rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
          opacity: 0.65; margin: 0 0 0.4rem 0;}
.pred-class {font-size: 1.5rem; font-weight: 750; line-height: 1.15; margin: 0.1rem 0 0.2rem 0;}
.pred-conf {font-size: 1rem;}
.swatch {display: inline-block; width: 0.8rem; height: 1.5rem; border-radius: 3px; margin-right: 0.55rem; vertical-align: -0.2rem;}
.pred-meaning {font-size: 0.92rem; opacity: 0.8; margin: 0.5rem 0 0.9rem 0;}
.bar-row {display: flex; align-items: center; gap: 0.6rem; margin: 0.42rem 0;}
.bar-name {width: 9.5rem; font-size: 0.88rem; white-space: nowrap;}
.bar-track {flex: 1; background: rgba(128, 128, 128, 0.18); border-radius: 6px; height: 12px; overflow: hidden;}
.bar-fill {height: 100%; border-radius: 6px;}
.bar-pct {width: 3.4rem; text-align: right; font-size: 0.88rem; font-variant-numeric: tabular-nums;}
.pill {display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600;}
.empty {opacity: 0.65; font-size: 0.95rem; padding: 3.5rem 0.5rem; text-align: center;}
</style>
"""


# ----------------------------------------------------------------------------- loading

def find_runs():
    """{model_name: {"A"/"B": run folder}} for every trained model version."""
    runs = {}
    for path in RUNS_DIR.glob("*/best_model.pt"):
        cfg = json.loads((path.parent / "config.json").read_text())
        runs.setdefault(cfg["model_name"], {})["B" if cfg["use_features"] else "A"] = path.parent
    return {m: runs[m] for m in MODEL_NAMES if m in runs}


def test_macro_f1(run_dir):
    """Test macro F1 of a run, or -1 if it has not been tested."""
    metrics = run_dir / "test_metrics.json"
    return json.loads(metrics.read_text())["macro_f1"] if metrics.exists() else -1.0


def best_run(runs):
    """(model, version) with the highest test macro F1 – the app starts with this one."""
    return max(((m, v) for m, versions in runs.items() for v in versions),
               key=lambda mv: test_macro_f1(runs[mv[0]][mv[1]]))


def run_status(run_dir):
    metrics = run_dir / "test_metrics.json"
    if metrics.exists():
        return f"Test macro F1: **{json.loads(metrics.read_text())['macro_f1']:.2f}**"
    if not (run_dir / "DONE").exists():
        return "Still training – results may change"
    return "Trained (not tested yet)"


@st.cache_resource(show_spinner=False)
def get_missing_models():
    """Download the models that are not in runs/ yet. Tried once per app start. Returns an error text or None."""
    try:
        with st.status("Downloading the trained models from Google Drive (about 350 MB, first start only) ...") as box:
            download_models.download_missing(RUNS_DIR, progress=lambda text: box.update(label=text))
            box.update(label="All models are ready.", state="complete")
    except OSError as error:   # no internet, or the Drive folder is not shared any more
        return str(error)


@st.cache_resource
def get_model(run_dir, mtime):  # mtime: load again if the saved model file changes
    return load_run(run_dir, DEVICE)


@st.cache_data
def get_table():
    path = PREPARED_DIR / "ecg_table.csv"
    return pd.read_csv(path, index_col="ecg_id") if path.exists() else None


def predict(model, cfg, scaler, image, details):
    x = image_transform(train=False, image_size=tuple(cfg["image_size"]))(image.convert("RGB")).unsqueeze(0)
    if scaler is not None:
        features = torch.from_numpy(scaler.transform(pd.DataFrame([details])))
    else:
        features = torch.zeros(1, 0)
    with torch.inference_mode():
        return torch.softmax(model(x, features), dim=1)[0].numpy()


def load_example(table, label):
    row_id = int(table[(table["split"] == "test") & (table["label"] == label)].sample(1).index[0])
    row = table.loc[row_id]
    st.session_state["example_id"] = row_id
    st.session_state["sex"] = "Female" if row["sex"] == 1 else "Male"
    for name in FIELDS:
        st.session_state[f"f_{name}"] = None if pd.isna(row[name]) else int(round(row[name]))


# ----------------------------------------------------------------------------- page

st.set_page_config(page_title="ECG-cardioAI", page_icon="🫀", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

head_l, head_r = st.columns([3, 2])
head_l.title("🫀 ECG-cardioAI")
head_l.markdown("<div class='subtitle'>12-lead ECG image + patient details → AH · MI · HMI · NP</div>",
                unsafe_allow_html=True)
head_r.markdown("<div class='disclaimer'>⚠️ Research and education project only – not a medical device.<br>"
                "Never use it to diagnose or treat a real patient.</div>", unsafe_allow_html=True)

runs = find_runs()
if "ECG_RUNS_DIR" not in os.environ and sum(len(v) for v in runs.values()) < len(MODEL_NAMES) * len(VERSIONS):
    problem = get_missing_models()
    if problem:
        st.warning(f"Some models could not be downloaded from Google Drive: {problem}. "
                   "Check the internet connection and start the app again.")
    runs = find_runs()
if not runs:
    st.error(f"No trained models found in `{RUNS_DIR}`. Start the app with an internet connection, "
             "or train a model first (notebooks 01–04).")
    st.stop()
table = get_table()

# ---- Sidebar: model + examples
with st.sidebar:
    st.markdown("<div class='section'>Model</div>", unsafe_allow_html=True)
    best_model, best_version = best_run(runs)          # start with the best tested model
    model_name = st.selectbox("Image model", list(runs), index=list(runs).index(best_model),
                              format_func=lambda m: DISPLAY_NAMES[m])
    versions = [v for v in VERSIONS if v in runs[model_name]]
    start = versions.index(best_version) if best_version in versions else len(versions) - 1
    version = st.radio("Version", versions, format_func=lambda v: f"{v} · {VERSIONS[v]}", index=start)
    run_dir = runs[model_name][version]
    st.caption(run_status(run_dir))
    model, scaler, cfg = get_model(run_dir, (run_dir / "best_model.pt").stat().st_mtime)

    st.divider()
    st.markdown("<div class='section'>Try an example</div>", unsafe_allow_html=True)
    if table is not None:
        example_class = st.segmented_control("Class", CLASSES, default="MI",
                                             label_visibility="collapsed") or "MI"
        st.caption(f"{example_class} – {CLASS_INFO[example_class][0]}. Test-set ECGs: "
                   "patients the models never saw during training.")
        st.button("Load random example", type="primary", width="stretch",
                  on_click=load_example, args=(table, example_class))
    else:
        st.caption("Examples need `dataset/prepared/` (made by notebook 00).")

CLASS_COLORS = performance.palette()["classes"]  # same colour per class in both tabs, per theme
tab_predict, tab_perf = st.tabs(["🔍 Predict", "📊 Model performance"])

with tab_predict:
    # ---- Top row: ECG image | result
    img_col, res_col = st.columns([3, 2], gap="large")

    with img_col:
        with st.container(border=True):
            st.markdown("<div class='section'>ECG image</div>", unsafe_allow_html=True)
            uploaded = st.file_uploader("Upload a 12-lead ECG image", type=["png", "jpg", "jpeg"],
                                        label_visibility="collapsed")
            image, true_label, example_id = None, None, st.session_state.get("example_id")
            if uploaded is not None:
                image = Image.open(uploaded)
                caption = f"{uploaded.name} – best results with the training layout: 3 rows of 4 leads + lead II strip"
            elif example_id is not None:
                image = Image.open(image_path(PREPARED_DIR / "ecg_images", example_id))
                true_label = table.loc[example_id, "label"]
                caption = f"Example ECG {example_id} from the test set"
            if image is not None:
                st.image(image.convert("RGB"), width="stretch", caption=caption)
            else:
                st.markdown("<div class='empty'>Upload an ECG image above,<br>or load an example from the sidebar.</div>",
                            unsafe_allow_html=True)

    result_box = res_col.container(border=True)

    # ---- Patient details
    uses_details = scaler is not None
    with st.container(border=True):
        st.markdown("<div class='section'>Patient details</div>", unsafe_allow_html=True)
        if uses_details:
            st.caption("Values printed on the ECG report. Leave a box empty if unknown – the model then uses a typical value.")
        else:
            st.caption("This model version uses the **image only** – choose version **B** in the sidebar to include these details.")
        details = {}

        def number(col, name):
            label, lo, hi, step = FIELDS[name]
            key = f"f_{name}"
            default = {} if key in st.session_state else {"value": None}
            value = col.number_input(label, min_value=lo, max_value=hi, step=step, key=key,
                                     placeholder="unknown", disabled=not uses_details,
                                     help=PATIENT_FEATURES[name][3], **default)
            details[name] = np.nan if value is None else float(value)

        c = st.columns(4)
        number(c[0], "age")
        sex = c[1].radio("Sex", ["Male", "Female"], key="sex", horizontal=True, disabled=not uses_details)
        details["sex"] = 1.0 if sex == "Female" else 0.0
        number(c[2], "height")
        number(c[3], "weight")
        for row in (["heart_rate", "pr", "qrs", "qt"], ["qtc", "p_axis", "r_axis", "t_axis"]):
            for col, name in zip(st.columns(4), row):
                number(col, name)

    # ---- Result (top right)
    with result_box:
        st.markdown("<div class='section'>Prediction</div>", unsafe_allow_html=True)
        if image is None:
            st.markdown("<div class='empty'>The prediction appears here<br>once an ECG image is added.</div>",
                        unsafe_allow_html=True)
        else:
            probs = predict(model, cfg, scaler, image, details)
            best = CLASSES[int(probs.argmax())]
            color = CLASS_COLORS[best]
            st.markdown(
                f"<div class='pred-class'><span class='swatch' style='background:{color}'></span>{best} · {CLASS_INFO[best][0]}</div>"
                f"<div class='pred-conf'>Confidence <b>{probs.max():.0%}</b></div>"
                f"<div class='pred-meaning'>{CLASS_INFO[best][1]}</div>",
                unsafe_allow_html=True)
            bars = "".join(
                f"<div class='bar-row'><div class='bar-name'>{cls} · {CLASS_INFO[cls][0]}</div>"
                f"<div class='bar-track'><div class='bar-fill' style='width:{p * 100:.1f}%;background:{CLASS_COLORS[cls]}'></div></div>"
                f"<div class='bar-pct'>{p:.1%}</div></div>"
                for cls, p in sorted(zip(CLASSES, probs), key=lambda t: -t[1]))
            st.markdown(bars, unsafe_allow_html=True)
            if true_label is not None:
                ok = true_label == best
                bg, fg = ("rgba(58,157,99,0.16)", "#3a9d63") if ok else ("rgba(208,83,60,0.16)", "#d0533c")
                text = "✓ Correct" if ok else "✗ Not correct"
                st.markdown(f"<div style='margin-top:0.9rem'><span class='pill' style='background:{bg};color:{fg}'>"
                            f"{text}</span>&nbsp; Cardiologists' label: <b>{true_label}</b></div>",
                            unsafe_allow_html=True)
            st.caption(f"Model: {DISPLAY_NAMES[model_name]} · version {version} ({VERSIONS[version].lower()})")

    with st.expander("How does this work?"):
        st.markdown(
            "- The **image model** looks at the shape of the ECG waves in all 12 leads.\n"
            "- In version **B**, a small network also reads the **patient details**; both are combined into one decision.\n"
            "- The model gives a probability for each class; the highest one is the prediction.\n"
            "- Missing details are filled with typical values from the training data, plus a \"was missing\" flag.\n"
            "- Trained on PTB-XL + PTB-XL+ (PhysioNet): 10,336 ECGs labelled by cardiologists.\n"
            f"- Models are read from `{RUNS_DIR}`."
        )

with tab_perf:
    performance.render(RUNS_DIR)
