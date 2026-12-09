"""Build the project table: one row per ECG with its class, split and patient details.

The class rules themselves live in config.py. This file applies them to PTB-XL.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def class_of_ecg(codes, stage, mi_codes):
    """Return "AH", "MI", "HMI" or "NP" for one ECG, or None if it fits no class.

    codes    : the cardiologists' statements for this ECG, e.g. {"NORM", "SR"}
    stage    : infarction stage, e.g. "Stadium I" (empty if none)
    mi_codes : all statements that mean "heart attack"
    """
    has_mi = bool(codes & mi_codes)
    if has_mi:
        if stage in config.MI_STAGES:
            return "MI"       # recent heart attack
        if stage in config.HMI_STAGES:
            return "HMI"      # old heart attack
        return None           # stage unknown or in between (II-III): not clearly MI or HMI
    if codes & config.AH_CODES:
        return "AH"           # irregular heartbeat
    if "NORM" in codes and codes <= config.NP_CODES:
        return "NP"           # normal ECG and nothing else
    return None               # other problems: not one of our 4 classes


def split_of_fold(fold):
    """Fold number (1-10) -> "train", "val" or "test"."""
    if fold in config.TRAIN_FOLDS:
        return "train"
    if fold in config.VAL_FOLDS:
        return "val"
    return "test"


def build_table(ptbxl_dir, plus_dir):
    """Read PTB-XL + PTB-XL+ and return the labelled table (only ECGs of the 4 classes)."""
    ptbxl_dir = Path(ptbxl_dir)
    plus_dir = Path(plus_dir)

    # Step 1 – read the PTB-XL tables.
    ecgs = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)
    mi_codes = set(statements.index[statements["diagnostic_class"] == "MI"])
    unknown = config.AH_CODES - set(statements.index)
    if unknown:
        raise ValueError(f"Unknown arrhythmia codes in config: {unknown}")

    # Step 2 – give every ECG its class, and drop the ECGs that fit no class.
    # "scp_codes" is stored as text like "{'NORM': 100.0, 'SR': 0.0}"; we only need the names.
    codes = ecgs["scp_codes"].apply(lambda text: set(ast.literal_eval(text)))
    ecgs["label"] = [class_of_ecg(c, stage, mi_codes)
                     for c, stage in zip(codes, ecgs["infarction_stadium1"])]
    ecgs = ecgs[ecgs["label"].notna()].copy()

    # Step 3 – the columns we keep.
    table = pd.DataFrame(index=ecgs.index)
    table["patient_id"] = ecgs["patient_id"].astype(int)
    table["filename"] = ecgs["filename_lr"]          # the 100 Hz recording
    table["strat_fold"] = ecgs["strat_fold"]
    table["split"] = ecgs["strat_fold"].map(split_of_fold)
    table["label"] = ecgs["label"]
    table["label_idx"] = ecgs["label"].map(config.CLASSES.index)   # class as a number 0-3

    # Step 4 – the 12 patient details, from PTB-XL or from the PTB-XL+ "12SL" measurements.
    twelve_sl = pd.read_csv(plus_dir / "features" / "12sl_features.csv", index_col="ecg_id")
    sources = {"ptbxl": ecgs, "12sl": twelve_sl.reindex(ecgs.index)}
    for name, (source, column, _unit, _description) in config.PATIENT_FEATURES.items():
        table[name] = pd.to_numeric(sources[source][column], errors="coerce")

    # Step 5 – clean impossible values (0 or out of range means "not recorded").
    table["age"] = table["age"].clip(upper=config.AGE_MAX)
    table.loc[~table["height"].between(100, 230), "height"] = np.nan   # cm
    table.loc[~table["weight"].between(20, 250), "weight"] = np.nan    # kg

    table.index.name = "ecg_id"
    return table


def summary(table):
    """Count ECGs per class and split, plus the number of different patients."""
    counts = pd.crosstab(table["label"], table["split"]).reindex(config.CLASSES)
    counts = counts[["train", "val", "test"]]
    counts["total ECGs"] = counts.sum(axis=1)
    counts["patients"] = table.groupby("label")["patient_id"].nunique().reindex(config.CLASSES)
    return counts
