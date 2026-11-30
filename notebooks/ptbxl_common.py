"""Shared PTB-XL data, training, and evaluation utilities."""

import ast
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "ptb-xl" / "1.0.3"
CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _label_vector(scp_codes, code_to_class):
    labels = set()
    for code, likelihood in ast.literal_eval(scp_codes).items():
        superclass = code_to_class.get(code)
        if likelihood > 0 and superclass in CLASS_NAMES:
            labels.add(superclass)
    return [int(name in labels) for name in CLASS_NAMES]


def _select_split(frame, mask, limit, seed):
    rows = frame.loc[mask].copy()
    if limit is not None and len(rows) > limit:
        rows = rows.sample(n=limit, random_state=seed)
    return rows.reset_index(drop=True)


class PTBXLDataset(Dataset):
    """Load 100 Hz WFDB records lazily to keep signal arrays out of RAM."""

    def __init__(self, rows):
        self.rows = rows.reset_index(drop=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        signal, _ = wfdb.rdsamp(str(DATA_DIR / row["filename_lr"]))
        signal = np.nan_to_num(signal, copy=False).astype(np.float32, copy=False)
        mean = signal.mean(axis=0, keepdims=True)
        std = signal.std(axis=0, keepdims=True)
        signal = (signal - mean) / np.maximum(std, 1e-6)
        return (
            torch.from_numpy(signal.T.copy()),
            torch.tensor(row["targets"], dtype=torch.float32),
        )


def prepare_data(limit_per_split=3000, batch_size=64, seed=42):
    """Use PTB-XL's official patient-level folds: 1-8 train, 9 validation, 10 test."""
    metadata_path = DATA_DIR / "ptbxl_database.csv"
    statements_path = DATA_DIR / "scp_statements.csv"
    if not metadata_path.is_file() or not statements_path.is_file():
        raise FileNotFoundError(
            f"PTB-XL v1.0.3 metadata is missing under {DATA_DIR}. "
            "Run `uv run python download_ptbxl.py` from the project root."
        )

    metadata = pd.read_csv(metadata_path, index_col="ecg_id")
    statements = pd.read_csv(statements_path, index_col=0)
    diagnostic_statements = statements.loc[
        statements["diagnostic"].astype(bool), "diagnostic_class"
    ]
    code_to_class = diagnostic_statements.to_dict()
    metadata["targets"] = metadata["scp_codes"].map(
        lambda value: _label_vector(value, code_to_class)
    )
    metadata = metadata.loc[metadata["targets"].map(any)].copy()

    train_rows = _select_split(metadata, metadata["strat_fold"].between(1, 8), limit_per_split, seed)
    val_rows = _select_split(metadata, metadata["strat_fold"].eq(9), limit_per_split, seed + 1)
    test_rows = _select_split(metadata, metadata["strat_fold"].eq(10), limit_per_split, seed + 2)
    if min(len(train_rows), len(val_rows), len(test_rows)) == 0:
        raise ValueError("At least one official PTB-XL split has no eligible records.")

    missing = []
    for rows in (train_rows, val_rows, test_rows):
        for record_path in rows["filename_lr"]:
            for extension in (".hea", ".dat"):
                path = DATA_DIR / f"{record_path}{extension}"
                if not path.is_file():
                    missing.append(path)
                    if len(missing) == 5:
                        break
            if len(missing) == 5:
                break
        if len(missing) == 5:
            break
    if missing:
        missing_list = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Selected waveform files are missing:\n{missing_list}\n"
            "Run `uv run python download_ptbxl.py` from the project root."
        )

    train_targets = np.asarray(train_rows["targets"].tolist(), dtype=np.float32)
    positives = train_targets.sum(axis=0)
    negatives = len(train_targets) - positives
    pos_weight = torch.tensor(
        np.minimum(np.maximum(negatives, 1) / np.maximum(positives, 1), 20.0),
        dtype=torch.float32,
    )

    loaders = []
    for rows, shuffle in (
        (train_rows, True),
        (val_rows, False),
        (test_rows, False),
    ):
        loaders.append(
            DataLoader(
                PTBXLDataset(rows),
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
            )
        )
    print(
        f"Loaded metadata for {len(train_rows)} train, {len(val_rows)} validation, "
        f"and {len(test_rows)} test records; signals are read lazily."
    )
    return (*loaders, pos_weight)


def _collect_predictions(model, loader, device, criterion=None):
    targets_list, probabilities_list = [], []
    total_loss, total_items = 0.0, 0
    model.eval()
    with torch.no_grad():
        for signals, targets in loader:
            signals = signals.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(signals)
            if criterion is not None:
                total_loss += criterion(logits, targets).item() * len(targets)
                total_items += len(targets)
            targets_list.append(targets.cpu().numpy())
            probabilities_list.append(torch.sigmoid(logits).cpu().numpy())
    targets = np.concatenate(targets_list)
    probabilities = np.concatenate(probabilities_list)
    loss = total_loss / total_items if total_items else None
    return targets, probabilities, loss


def _select_threshold(targets, probabilities):
    candidates = np.arange(0.10, 0.91, 0.05)
    scores = [
        f1_score(targets, probabilities >= value, average="macro", zero_division=0)
        for value in candidates
    ]
    index = int(np.argmax(scores))
    return float(candidates[index]), float(scores[index])


def fit_model(model, train_loader, val_loader, pos_weight, model_name, epochs=8, patience=3):
    """Train on folds 1-8; select checkpoint and threshold on fold 9 only."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{model_name}_best.pt"
    best_f1, best_threshold, stale_epochs = -1.0, 0.5, 0
    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, seen = 0.0, 0
        for signals, targets in train_loader:
            signals = signals.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(signals), targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(targets)
            seen += len(targets)

        val_targets, val_probabilities, val_loss = _collect_predictions(
            model, val_loader, device, criterion
        )
        threshold, val_f1 = _select_threshold(val_targets, val_probabilities)
        train_loss /= seen
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_f1)
        print(
            f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}, val_macro_f1={val_f1:.4f}, "
            f"val_threshold={threshold:.2f}"
        )

        if val_f1 > best_f1:
            best_f1, best_threshold, stale_epochs = val_f1, threshold, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print("Early stopping on validation macro F1.")
                break

    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    return model, device, best_threshold, history, checkpoint_path


def evaluate_test_once(model, test_loader, device, threshold, model_name):
    """Evaluate fold 10 once using the decision threshold selected on fold 9."""
    targets, probabilities, _ = _collect_predictions(model, test_loader, device)
    predictions = probabilities >= threshold
    per_class_f1 = f1_score(targets, predictions, average=None, zero_division=0)
    auroc, auprc = [], []
    for index in range(len(CLASS_NAMES)):
        if np.unique(targets[:, index]).size == 2:
            auroc.append(roc_auc_score(targets[:, index], probabilities[:, index]))
            auprc.append(average_precision_score(targets[:, index], probabilities[:, index]))

    metrics = {
        "threshold_from_validation": threshold,
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, predictions, average="micro", zero_division=0)),
        "per_class_f1": dict(zip(CLASS_NAMES, per_class_f1.astype(float).tolist())),
        "macro_auroc_defined_classes": float(np.mean(auroc)) if auroc else None,
        "macro_auprc_defined_classes": float(np.mean(auprc)) if auprc else None,
    }
    print(json.dumps(metrics, indent=2))
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{model_name}_metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2)
    return targets, probabilities, predictions, metrics
