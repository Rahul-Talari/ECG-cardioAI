#!/usr/bin/env python3
"""Train and test the models on this computer, one after another (version A, then B).

Uses the same code and settings as the Colab notebooks. Needs the prepared data
(data/prepared/, made by notebook 00) and PyTorch; an NVIDIA GPU is strongly recommended.

    python train_local.py                          # all 3 models, in the planned order
    python train_local.py resnet18 efficientnet_b0 # only these models
    python train_local.py --batch-size 16 efficientnet_b0   # smaller batches if GPU memory runs out

Results go to runs/ (one folder per model version). Safe to stop and re-run: finished runs
are skipped and an unfinished run continues from its last saved epoch.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from ecg_cardioai import labels  # noqa: E402
from ecg_cardioai.evaluation import compare_runs, details_only_baseline, evaluate_run, print_result  # noqa: E402
from ecg_cardioai.models import MODEL_NAMES  # noqa: E402
from ecg_cardioai.prepare import TABLE_FILE  # noqa: E402
from ecg_cardioai.training import MODEL_SETTINGS, TrainConfig, get_device, train  # noqa: E402

# Batch sizes that fit a small GPU (< 6 GB, e.g. GTX 1650 4 GB, which trains in normal precision).
SMALL_GPU_BATCH = {"efficientnet_b0": 12}


def main():
    parser = argparse.ArgumentParser(description="Train the models locally, one by one.")
    parser.add_argument("models", nargs="*", default=MODEL_NAMES, help=f"any of {MODEL_NAMES}")
    parser.add_argument("--prepared", default=ROOT / "data" / "prepared", type=Path)
    parser.add_argument("--runs", default=ROOT / "runs", type=Path)
    parser.add_argument("--batch-size", type=int, help="override the batch size")
    parser.add_argument("--workers", type=int, default=6, help="image-loading processes")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    import torch

    small_gpu = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 6e9
    table = pd.read_csv(args.prepared / TABLE_FILE, index_col="ecg_id")
    image_dir = args.prepared / "ecg_images"
    print(f"Device: {get_device()} | {len(table):,} ECGs")
    print(labels.summary(table).to_string(), "\n")
    details_only_baseline(table, args.runs)

    for model in args.models:
        settings = dict(MODEL_SETTINGS[model], num_workers=args.workers)
        if args.batch_size:
            settings["batch_size"] = args.batch_size
        elif small_gpu and model in SMALL_GPU_BATCH:
            settings["batch_size"] = SMALL_GPU_BATCH[model]
            print(f"{model}: batch size {settings['batch_size']} (small GPU memory)")
        for use_features in (False, True):
            t0 = time.time()
            run = train(TrainConfig(model, use_features, **settings), table, image_dir, args.runs)
            if not (run / "test_metrics.json").exists():
                print_result(evaluate_run(run, table, image_dir, num_workers=args.workers))
            print(f"[{run.name}] total time {(time.time() - t0) / 60:.1f} min\n")

    print("All results so far (test set):")
    print(compare_runs(args.runs).sort_values("Macro F1", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
