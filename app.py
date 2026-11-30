"""Research-only Streamlit dashboard for the PTB-XL model experiments."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import wfdb
from torch import nn

st.set_page_config(page_title="PTB-XL ECG Model Explorer", layout="wide")


PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
sys.path.insert(0, str(NOTEBOOKS_DIR))
from ptbxl_common import CLASS_NAMES, DATA_DIR, _label_vector


class ECGCNN(nn.Module):
    def __init__(self, num_classes=len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(12, 32, 7, padding=3, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, signal):
        return self.classifier(self.features(signal).squeeze(-1))


class ECGBiLSTM(nn.Module):
    def __init__(self, num_classes=len(CLASS_NAMES), hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=12, hidden_size=hidden_size, num_layers=1,
            batch_first=True, bidirectional=True
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(hidden_size * 2, num_classes)
        )

    def forward(self, signal):
        sequence = nn.functional.avg_pool1d(signal, kernel_size=8).transpose(1, 2)
        _, (hidden, _) = self.lstm(sequence)
        summary = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(summary)


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, 7, stride=stride, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = (
            nn.Identity() if stride == 1 and in_channels == out_channels else
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        )

    def forward(self, signal):
        residual = self.shortcut(signal)
        signal = torch.relu(self.bn1(self.conv1(signal)))
        signal = self.bn2(self.conv2(signal))
        return torch.relu(signal + residual)


class ECGResNet1D(nn.Module):
    def __init__(self, num_classes=len(CLASS_NAMES)):
        super().__init__()
        self.network = nn.Sequential(
            ResidualBlock1D(12, 32, stride=2),
            ResidualBlock1D(32, 64, stride=2),
            ResidualBlock1D(64, 128, stride=2),
            ResidualBlock1D(128, 128),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, num_classes)
        )

    def forward(self, signal):
        return self.network(signal)


class InceptionModule1D(nn.Module):
    def __init__(self, in_channels, branch_channels=32):
        super().__init__()
        bottleneck_channels = 32 if in_channels > 1 else in_channels
        self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, 1, bias=False)
        self.convolutions = nn.ModuleList([
            nn.Conv1d(
                bottleneck_channels, branch_channels, kernel_size=kernel,
                padding=kernel // 2, bias=False
            )
            for kernel in (31, 15, 7)
        ])
        self.pool_conv = nn.Conv1d(in_channels, branch_channels, 1, bias=False)
        self.pool = nn.MaxPool1d(3, stride=1, padding=1)
        self.bn = nn.BatchNorm1d(branch_channels * 4)

    def forward(self, signal):
        reduced = self.bottleneck(signal)
        branches = [conv(reduced) for conv in self.convolutions]
        branches.append(self.pool_conv(self.pool(signal)))
        return torch.relu(self.bn(torch.cat(branches, dim=1)))


class InceptionResidualBlock1D(nn.Module):
    def __init__(self, in_channels, branch_channels=32):
        super().__init__()
        out_channels = branch_channels * 4
        self.layers = nn.Sequential(
            InceptionModule1D(in_channels, branch_channels),
            InceptionModule1D(out_channels, branch_channels),
            InceptionModule1D(out_channels, branch_channels),
        )
        self.shortcut = (
            nn.Identity() if in_channels == out_channels else
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        )

    def forward(self, signal):
        return torch.relu(self.layers(signal) + self.shortcut(signal))


class ECGInceptionTime(nn.Module):
    def __init__(self, num_classes=len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            InceptionResidualBlock1D(12),
            InceptionResidualBlock1D(128),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, num_classes)
        )

    def forward(self, signal):
        return self.features(signal)


class ECGBiLSTMHybrid(nn.Module):
    def __init__(self, num_classes=len(CLASS_NAMES), hidden_size=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(12, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2)
        )
        self.lstm = nn.LSTM(
            input_size=64, hidden_size=hidden_size, num_layers=1,
            batch_first=True, bidirectional=True
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(hidden_size * 2, num_classes)
        )

    def forward(self, signal):
        sequence = self.cnn(signal).transpose(1, 2)
        _, (hidden, _) = self.lstm(sequence)
        summary = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(summary)


MODEL_SPECS = {
    "1D CNN": ("1d_cnn", ECGCNN),
    "BiLSTM": ("bilstm", ECGBiLSTM),
    "ResNet1D": ("resnet1d", ECGResNet1D),
    "InceptionTime": ("inceptiontime", ECGInceptionTime),
    "CNN-BiLSTM": ("cnn_bilstm", ECGBiLSTMHybrid),
}
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_KEYS = [name.upper() for name in LEAD_NAMES]


@st.cache_data
def load_metadata():
    metadata = pd.read_csv(
        DATA_DIR / "ptbxl_database.csv",
        usecols=["ecg_id", "strat_fold", "filename_lr", "scp_codes"],
    )
    statements = pd.read_csv(DATA_DIR / "scp_statements.csv", index_col=0)
    diagnostic_map = statements.loc[
        statements["diagnostic"].astype(bool), "diagnostic_class"
    ].to_dict()
    metadata["targets"] = metadata["scp_codes"].map(
        lambda value: _label_vector(value, diagnostic_map)
    )
    return metadata


@st.cache_data
def load_signal(record_path):
    signal, fields = wfdb.rdsamp(str(DATA_DIR / record_path))
    signal = np.nan_to_num(signal).astype(np.float32)
    mean = signal.mean(axis=0, keepdims=True)
    std = signal.std(axis=0, keepdims=True)
    normalized = (signal - mean) / np.maximum(std, 1e-6)
    return signal, normalized.T.copy(), fields["sig_name"]


def preprocess_uploaded_csv(uploaded_file):
    """Validate a 100 Hz, 12-lead CSV and normalize it like the training records."""
    try:
        frame = pd.read_csv(uploaded_file)
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as error:
        raise ValueError("The uploaded file could not be parsed as a CSV.") from error

    original_columns = [str(column).strip() for column in frame.columns]
    normalized_columns = [column.upper() for column in original_columns]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise ValueError("CSV column names must be unique.")

    columns_by_key = dict(zip(normalized_columns, original_columns))
    missing = [lead for lead in LEAD_KEYS if lead not in columns_by_key]
    extra = [column for column in original_columns if column.upper() not in LEAD_KEYS]
    if missing or extra:
        problems = []
        if missing:
            problems.append("missing leads: " + ", ".join(missing))
        if extra:
            problems.append("unexpected columns: " + ", ".join(extra))
        raise ValueError(
            "CSV must contain exactly the 12 ECG lead columns "
            "(I, II, III, aVR, aVL, aVF, V1-V6); " + "; ".join(problems) + "."
        )
    if len(frame) != 1000:
        raise ValueError(
            f"CSV must contain exactly 1,000 samples at 100 Hz; found {len(frame)} rows."
        )

    ordered_columns = [columns_by_key[key] for key in LEAD_KEYS]
    values = frame[ordered_columns].apply(pd.to_numeric, errors="coerce").to_numpy(
        dtype=np.float32
    )
    if not np.isfinite(values).all():
        raise ValueError("CSV lead values must all be finite numeric values.")

    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    normalized = (values - mean) / np.maximum(std, 1e-6)
    return values, normalized.T.copy(), LEAD_NAMES


@st.cache_data
def load_metric_reports():
    rows = []
    for model_name, (model_key, _) in MODEL_SPECS.items():
        metrics_path = PROJECT_ROOT / "outputs" / f"{model_key}_metrics.json"
        if not metrics_path.is_file():
            continue
        with metrics_path.open() as file:
            metrics = json.load(file)
        rows.append({
            "Model": model_name,
            "Macro F1": metrics.get("macro_f1"),
            "Micro F1": metrics.get("micro_f1"),
            "Macro AUROC": metrics.get("macro_auroc_defined_classes"),
            "Macro AUPRC": metrics.get("macro_auprc_defined_classes"),
        })
    return pd.DataFrame(rows)


@st.cache_resource
def load_model(model_name, checkpoint_mtime):
    del checkpoint_mtime
    model_key, model_class = MODEL_SPECS[model_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class().to(device)
    checkpoint_path = PROJECT_ROOT / "outputs" / f"{model_key}_best.pt"
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, device


st.markdown(
    """
    <style>
    .block-container {max-width: 1320px; padding-top: 1.5rem; padding-bottom: 3rem;}
    [data-testid="stAppViewContainer"] {background: #f3f6fa; color: #193247;}
    [data-testid="stHeader"] {background: rgba(243, 246, 250, 0.94);}
    [data-testid="stSidebar"] {background: #10243a; width: 17rem !important;}
    [data-testid="stSidebar"] > div:first-child {width: 17rem !important;}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p {color: #e7eef6;}
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] p:not(.hero-copy),
    [data-testid="stMain"] label {color: #193247 !important;}
    .hero {
        background: linear-gradient(120deg, #10243a 0%, #174458 100%);
        border: 1px solid #244e61; border-radius: 20px;
        color: #f4fbff; padding: 1.6rem 2rem; margin-bottom: 1rem;
    }
    .hero-kicker {color: #78d5ce; font-size: .75rem; font-weight: 700;
        letter-spacing: .12em; text-transform: uppercase; margin-bottom: .45rem;}
    .hero-title {color: #ffffff; font-size: 2.15rem; font-weight: 750;
        line-height: 1.15; margin: 0;}
    .hero-copy {color: #c5d5e2 !important; font-size: 1rem; margin: .55rem 0 0 0;}
    .safety-note {
        background: #fff8e9; border: 1px solid #f1d9a8;
        border-left: 4px solid #d59a2a; border-radius: 10px;
        color: #624815 !important; padding: .7rem 1rem; margin: .8rem 0 1.2rem 0;
        font-size: .9rem;
    }
    [data-testid="stMain"] [data-testid="stMetricLabel"],
    [data-testid="stMain"] [data-testid="stMetricLabel"] * {
        color: #435b70 !important; font-weight: 600;
    }
    [data-testid="stMain"] [data-testid="stMetricValue"],
    [data-testid="stMain"] [data-testid="stMetricValue"] * {color: #13334a !important;}
    [data-testid="stTabs"] [role="tab"] {color: #52687d !important; font-weight: 650;}
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: #087f82 !important; border-bottom-color: #087f82 !important;
    }
    div[data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e0e7ef;
        border-radius: 14px; padding: .8rem 1rem;
        box-shadow: 0 2px 8px rgba(20, 42, 60, .04);
    }
    [data-testid="stFileUploader"] section {border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">CardioAI / Research workbench</div>
      <div class="hero-title">ECG model explorer</div>
      <p class="hero-copy">Inspect a 12-lead ECG and compare five trained PTB-XL models.</p>
    </div>
    <div class="safety-note">
      Research use only. Model scores are experimental, uncalibrated, and not for diagnosis
      or treatment decisions.
    </div>
    """,
    unsafe_allow_html=True,
)

metric_table = load_metric_reports()
if metric_table.empty:
    st.error("No trained model metrics found. Run the model notebooks first.")
    st.stop()

st.sidebar.markdown("## Analysis setup")
st.sidebar.caption("Choose a model and ECG input.")
input_mode = st.sidebar.radio(
    "ECG input",
    ["PTB-XL test-fold record", "Upload waveform CSV"],
)
reference_labels = None
if input_mode == "PTB-XL test-fold record":
    if not (DATA_DIR / "ptbxl_database.csv").is_file():
        st.error(
            f"PTB-XL metadata was not found at {DATA_DIR}. "
            "From the project root, run `uv run python download_ptbxl.py`."
        )
        st.stop()

    test_rows = load_metadata()
    test_rows = test_rows.loc[
        (test_rows["strat_fold"] == 10) & test_rows["targets"].map(any)
    ].copy()
    if test_rows.empty:
        st.error("No eligible records were found in official PTB-XL test fold 10.")
        st.stop()
    first_ecg_id = int(test_rows.iloc[0]["ecg_id"])
    record_id = st.sidebar.number_input(
        "PTB-XL test-fold ECG ID",
        min_value=1,
        max_value=int(test_rows["ecg_id"].max()),
        value=first_ecg_id,
        step=1,
    )
    selected = test_rows.loc[test_rows["ecg_id"] == record_id]
    if selected.empty:
        st.error("Enter an ECG ID that belongs to official fold 10 and has a diagnostic label.")
        st.stop()
    record = selected.iloc[0]
    try:
        signal, normalized_signal, lead_names = load_signal(record["filename_lr"])
    except (OSError, ValueError) as error:
        st.error(f"Could not read the selected WFDB record: {error}")
        st.stop()
    reference_labels = [
        CLASS_NAMES[index]
        for index, label in enumerate(record["targets"])
        if label
    ]
    input_title = f"PTB-XL ECG record {int(record_id)} - fold 10"
    is_uploaded = False
else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload a CSV waveform",
        type=["csv"],
        help=(
            "CSV must have exactly 1,000 rows and 12 named lead columns: "
            "I, II, III, aVR, aVL, aVF, V1-V6. No index or time column."
        ),
    )
    st.sidebar.caption(
        "Upload a 10-second waveform sampled at 100 Hz. The CSV is processed in memory "
        "and is not written to the project folder."
    )
    if uploaded_file is None:
        st.info("Upload a CSV from the sidebar to analyze a waveform.")
        st.stop()
    try:
        signal, normalized_signal, lead_names = preprocess_uploaded_csv(uploaded_file)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    input_title = uploaded_file.name
    is_uploaded = True

model_name = st.sidebar.selectbox("Model", list(MODEL_SPECS))
st.sidebar.markdown("---")
st.sidebar.caption("Input requirement: 12 leads, 1,000 samples, 100 Hz.")

model_key, _ = MODEL_SPECS[model_name]
metrics_path = PROJECT_ROOT / "outputs" / f"{model_key}_metrics.json"
checkpoint_path = PROJECT_ROOT / "outputs" / f"{model_key}_best.pt"
if not metrics_path.is_file() or not checkpoint_path.is_file():
    st.error(f"Missing trained files for {model_name}: checkpoint and metrics are required.")
    st.stop()
with metrics_path.open() as file:
    selected_metrics = json.load(file)
threshold = float(selected_metrics["threshold_from_validation"])

model, device = load_model(model_name, checkpoint_path.stat().st_mtime)
with torch.inference_mode():
    inputs = torch.from_numpy(normalized_signal).unsqueeze(0).to(device)
    probabilities = torch.sigmoid(model(inputs)).squeeze(0).cpu().numpy()
predicted_labels = [
    CLASS_NAMES[index]
    for index, probability in enumerate(probabilities)
    if probability >= threshold
]

st.subheader(input_title)
st.caption(f"Selected model: {model_name}  |  Decision threshold: {threshold:.2f}")
metric_columns = st.columns(3)
for column, label, key in zip(
    metric_columns,
    ["Macro AUROC", "Macro AUPRC", "Macro F1"],
    ["macro_auroc_defined_classes", "macro_auprc_defined_classes", "macro_f1"],
):
    value = selected_metrics.get(key)
    column.metric(label, f"{value:.3f}" if value is not None else "N/A")

analysis_tab, comparison_tab, about_tab = st.tabs(
    ["ECG analysis", "Model comparison", "About"]
)
with analysis_tab:
    signal_column, score_column = st.columns([1.3, 1], gap="large")
    with signal_column:
        st.markdown("### Waveform")
        lead = st.selectbox("Lead", list(lead_names), index=1)
        lead_index = list(lead_names).index(lead)
        time_axis = np.arange(signal.shape[0]) / 100.0
        figure, axis = plt.subplots(figsize=(9, 3.4))
        figure.patch.set_facecolor("#ffffff")
        axis.set_facecolor("#fbfdff")
        axis.plot(time_axis, signal[:, lead_index], color="#098b91", linewidth=1.1)
        axis.set(
            xlabel="Time (seconds)",
            ylabel="Amplitude (mV)",
            xlim=(0, 10),
        )
        axis.grid(color="#dce6ee", linestyle="--", linewidth=0.7)
        axis.tick_params(colors="#536779")
        for spine in axis.spines.values():
            spine.set_color("#d3dee8")
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    with score_column:
        st.markdown("#### Model scores")
        st.caption("Sigmoid scores; not calibrated clinical probabilities.")
        for index in np.argsort(probabilities)[::-1]:
            label_column, value_column = st.columns([3, 1])
            label_column.markdown(f"**{CLASS_NAMES[index]}**")
            value_column.markdown(f"{probabilities[index]:.0%}")
            st.progress(float(probabilities[index]))

        st.markdown("**Labels above validation threshold**")
        st.write(", ".join(predicted_labels) if predicted_labels else "None")
        if reference_labels is not None:
            st.markdown("**PTB-XL reference labels**")
            st.write(", ".join(reference_labels) if reference_labels else "None mapped")
        else:
            st.caption("Reference labels are unavailable for uploaded waveforms.")

with comparison_tab:
    st.markdown("### Held-out test-fold comparison")
    st.caption("All models use the same PTB-XL test fold and validation-selected thresholds.")
    st.dataframe(
        metric_table.style.format({
            column: "{:.3f}" for column in metric_table.columns if column != "Model"
        }),
        hide_index=True,
        width="stretch",
    )
    chart_data = metric_table.set_index("Model")[["Macro AUROC", "Macro AUPRC"]]
    st.bar_chart(chart_data, height=320, width="stretch")
    st.caption("Macro AUROC/AUPRC are averaged over classes with both positive and negative examples.")

with about_tab:
    st.markdown("### Input format")
    st.markdown(
        "- CSV uploads must have 1,000 samples and 12 named lead columns: "
        "`I`, `II`, `III`, `aVR`, `aVL`, `aVF`, `V1`-`V6`.\n"
        "- Signals are normalized per lead using the same procedure as training.\n"
        "- Uploaded files are processed in memory and are not written to the project folder."
    )
    st.markdown("### Dataset and limitations")
    st.markdown(
        "This demo uses PTB-XL v1.0.3, a research dataset. Results are not clinically "
        "validated and must not be used to diagnose or treat a person."
    )
    st.markdown(
        "Citation: Wagner et al. (2020), "
        "[PTB-XL: A Large Publicly Available ECG Dataset](https://doi.org/10.1038/s41597-020-0495-6)."
    )
