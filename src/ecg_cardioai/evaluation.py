"""Measure trained models: scores, confusion matrix, training curves, model size and speed."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from . import config
from .data import FeatureScaler, make_loaders
from .models import DISPLAY_NAMES as MODEL_DISPLAY_NAMES
from .models import FusionModel, count_parameters
from .training import get_device, run_epoch

# Names shown in tables and charts (the image models + the details-only reference).
DISPLAY_NAMES = {**MODEL_DISPLAY_NAMES, "details_only": "Logistic Regression"}


# ----------------------------------------------------------------------------- loading and scoring

def load_run(run_dir, device=None):
    """Load a trained model, its feature scaler (None for version A) and its settings."""
    run_dir = Path(run_dir)
    device = device or get_device()
    cfg = json.loads((run_dir / "config.json").read_text())
    model = FusionModel(cfg["model_name"], cfg["n_features"], pretrained=False)
    state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)  # numbers only, no code
    model.load_state_dict(state["model"])
    model.to(device).eval()
    scaler_path = run_dir / "feature_scaler.json"
    scaler = FeatureScaler.load(scaler_path) if scaler_path.exists() else None
    return model, scaler, cfg


def scores(y_true, probs):
    """All scores for one set of predictions.

    accuracy         share of ECGs classified correctly
    macro_f1         average F1 of the 4 classes (our main score: rare MI counts as much as NP)
    per_class        precision, recall, F1 and number of ECGs for each class
    confusion_matrix rows = true class, columns = predicted class
    """
    y_pred = probs.argmax(1)                           # the class with the highest probability
    labels = list(range(len(config.CLASSES)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=config.CLASSES,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "per_class": {c: {k: report[c][k] for k in ["precision", "recall", "f1-score", "support"]}
                      for c in config.CLASSES},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def speed_and_size(model, image_size, n_features, repeats=20):
    """Model size and how long one prediction takes on a normal CPU (the "low-cost hardware" point)."""
    cpu_model = FusionModel(model.model_name, n_features, pretrained=False)
    cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    cpu_model.eval()
    image = torch.randn(1, 3, *image_size)             # a random test input is enough for timing
    features = torch.randn(1, n_features)
    with torch.inference_mode():
        for _ in range(3):                             # warm up first
            cpu_model(image, features)
        started = time.perf_counter()
        for _ in range(repeats):
            cpu_model(image, features)
    params = count_parameters(cpu_model)
    return {
        "parameters_millions": params / 1e6,
        "size_mb": params * 4 / 1e6,                   # 4 bytes per number
        "cpu_ms_per_image": (time.perf_counter() - started) / repeats * 1000,
    }


def evaluate_run(run_dir, table, image_dir, split="test", batch_size=64, num_workers=2):
    """Score a finished run on one split and save <split>_metrics.json and <split>_probs.npy.

    The test split is used only once, at the very end.
    """
    run_dir = Path(run_dir)
    device = get_device()
    model, scaler, cfg = load_run(run_dir, device)
    image_size = tuple(cfg["image_size"])
    loaders, _ = make_loaders(table, image_dir, cfg["use_features"], batch_size, num_workers,
                              image_size, scaler=scaler)
    _, y_true, probs = run_epoch(model, loaders[split], device, torch.nn.CrossEntropyLoss())
    result = {
        "run": run_dir.name,
        "model": cfg["model_name"],
        "version": "B (image + details)" if cfg["use_features"] else "A (image only)",
        "split": split,
        **scores(y_true, probs),
        **speed_and_size(model, image_size, cfg["n_features"]),
    }
    (run_dir / f"{split}_metrics.json").write_text(json.dumps(result, indent=2))
    np.save(run_dir / f"{split}_probs.npy", probs)
    return result


def print_result(result):
    """Print the overall scores and a small table per class."""
    print(f"{result['run']} on {result['split']}: accuracy {result['accuracy']:.3f} | "
          f"macro F1 {result['macro_f1']:.3f}")
    rows = pd.DataFrame(result["per_class"]).T
    rows["support"] = rows["support"].astype(int)    # number of ECGs of that class
    print(rows.round(3).to_string())


# ----------------------------------------------------------------------------- charts

def plot_confusion(result, ax=None):
    """Confusion matrix: how often each true class (row) was predicted as each class (column)."""
    cm = np.array(result["confusion_matrix"])
    ax = ax or plt.subplots(figsize=(4.5, 4))[1]
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(config.CLASSES)), config.CLASSES)
    ax.set_yticks(range(len(config.CLASSES)), config.CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{result['version']}\nmacro F1 {result['macro_f1']:.3f}", fontsize=10)
    return ax


def plot_history(run_dir, ax=None, label=None):
    """Training curve: macro F1 per epoch on train (dashed) and validation (solid)."""
    history = pd.read_csv(Path(run_dir) / "history.csv")
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    ax.plot(history["epoch"], history["train_macro_f1"], "--", label=f"{label or ''} train".strip())
    ax.plot(history["epoch"], history["val_macro_f1"], label=f"{label or ''} validation".strip())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1")
    ax.legend()
    return ax


# ----------------------------------------------------------------------------- comparison

def details_only_baseline(table, runs_dir):
    """Reference model without any image: logistic regression on the patient details only.

    Shows how much the ECG image adds. Saved as a run of its own.
    """
    from sklearn.linear_model import LogisticRegression

    run_dir = Path(runs_dir) / "details_only__logistic_regression"
    run_dir.mkdir(parents=True, exist_ok=True)
    train_part = table[table["split"] == "train"]
    test_part = table[table["split"] == "test"]

    scaler = FeatureScaler().fit(train_part)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000)   # "balanced" = rare classes count more
    clf.fit(scaler.transform(train_part), train_part["label_idx"])
    probs = clf.predict_proba(scaler.transform(test_part))

    n_params = clf.coef_.size + clf.intercept_.size
    result = {
        "run": run_dir.name, "model": "details_only", "version": "Details only (no image)",
        "split": "test", **scores(test_part["label_idx"].to_numpy(), probs),
        "parameters_millions": n_params / 1e6, "size_mb": n_params * 8 / 1e6,
        "cpu_ms_per_image": None,
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(result, indent=2))
    scaler.save(run_dir / "feature_scaler.json")
    return result


def compare_runs(runs_dir, split="test"):
    """One table row per finished run, for the comparison notebook and the app."""
    rows = []
    for path in sorted(Path(runs_dir).glob(f"*/{split}_metrics.json")):
        r = json.loads(path.read_text())
        rows.append({
            "Model": DISPLAY_NAMES.get(r["model"], r["model"]),
            "Version": r["version"],
            "Accuracy": r["accuracy"],
            "Macro F1": r["macro_f1"],
            **{f"F1 {c}": r["per_class"][c]["f1-score"] for c in config.CLASSES},
            "Params (M)": r.get("parameters_millions"),
            "CPU ms/image": r.get("cpu_ms_per_image"),
        })
    return pd.DataFrame(rows)
