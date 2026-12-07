"""Build the project table: one row per ECG with its class, split and patient details."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def _label(codes, stage, mi_codes):
    """Return AH / MI / HMI / NP for one ECG, or None if it does not fit a class."""
    has_mi = bool(codes & mi_codes)
    if has_mi and stage in config.MI_STAGES:
        return "MI"
    if has_mi and stage in config.HMI_STAGES:
        return "HMI"
    if has_mi:
        return None  # MI with unknown or in-between stage (II-III): not clearly MI or HMI
    if codes & config.AH_CODES:
        return "AH"
    if "NORM" in codes and codes <= config.NP_CODES:
        return "NP"
    return None


def _split(fold):
    if fold in config.TRAIN_FOLDS:
        return "train"
    if fold in config.VAL_FOLDS:
        return "val"
    return "test"


def build_table(ptbxl_dir, plus_dir):
    """Read PTB-XL + PTB-XL+ and return the labelled table (only ECGs of the 4 classes)."""
    ptbxl_dir, plus_dir = Path(ptbxl_dir), Path(plus_dir)
    db = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)
    mi_codes = set(statements.index[statements["diagnostic_class"] == "MI"])
    missing = config.AH_CODES - set(statements.index)
    if missing:
        raise ValueError(f"Unknown arrhythmia codes in config: {missing}")

    codes = db["scp_codes"].apply(lambda s: set(ast.literal_eval(s)))
    db["label"] = [_label(c, s, mi_codes) for c, s in zip(codes, db["infarction_stadium1"])]
    db = db[db["label"].notna()].copy()

    table = pd.DataFrame(index=db.index)
    table["patient_id"] = db["patient_id"].astype(int)
    table["filename"] = db["filename_lr"]
    table["strat_fold"] = db["strat_fold"]
    table["split"] = db["strat_fold"].map(_split)
    table["label"] = db["label"]
    table["label_idx"] = db["label"].map(config.CLASSES.index)

    twelve_sl = pd.read_csv(plus_dir / "features" / "12sl_features.csv", index_col="ecg_id")
    sources = {"ptbxl": db, "12sl": twelve_sl.reindex(db.index)}
    for name, (source, column, _, _) in config.PATIENT_FEATURES.items():
        table[name] = pd.to_numeric(sources[source][column], errors="coerce")
    table["age"] = table["age"].clip(upper=config.AGE_MAX)
    # Height/weight of 0 or impossible values mean "not recorded".
    table.loc[~table["height"].between(100, 230), "height"] = np.nan
    table.loc[~table["weight"].between(20, 250), "weight"] = np.nan
    table.index.name = "ecg_id"
    return table


def summary(table):
    """Counts of ECGs per class and split, plus number of patients."""
    counts = pd.crosstab(table["label"], table["split"]).reindex(config.CLASSES)
    counts = counts[["train", "val", "test"]]
    counts["total ECGs"] = counts.sum(axis=1)
    counts["patients"] = table.groupby("label")["patient_id"].nunique().reindex(config.CLASSES)
    return counts
