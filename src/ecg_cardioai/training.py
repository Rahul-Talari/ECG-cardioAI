"""Train one model version.

Progress is saved after every epoch, so if Colab disconnects, running again simply continues.
What is saved in runs/<run name>/:
    last.pt               everything needed to continue (deleted when training is finished)
    best_model.pt         the model from the epoch with the best validation score
    history.csv           losses and scores per epoch
    config.json           the settings used
    feature_scaler.json   how patient details are turned into numbers (version B only)
    DONE                  marker: this run is finished, skip it next time
"""

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from . import config
from .data import class_weights, make_loaders
from .models import FusionModel


@dataclass
class TrainConfig:
    """All settings of one training run (see config.MODEL_SETTINGS for what each model uses)."""
    model_name: str
    use_features: bool                      # False = version A (image only), True = version B
    epochs: int = 25                        # most passes over the training data
    batch_size: int = 32                    # images per training step
    lr: float = 1e-3                        # learning rate of the new layers
    backbone_lr: float = 1e-4               # learning rate of the pretrained image model (smaller)
    weight_decay: float = 1e-4              # gently keeps the model's numbers small, against memorising
    patience: int = 6                       # stop after this many epochs without improvement
    image_size: tuple = config.IMAGE_SIZE
    num_workers: int = 2                    # background processes that load images
    seed: int = 42                          # fixed start for the random numbers, so runs repeat
    pretrained: bool = True

    @property
    def run_name(self):
        """Folder name, e.g. "resnet18__A_image_only"."""
        version = "B_image_details" if self.use_features else "A_image_only"
        return f"{self.model_name}__{version}"


# ----------------------------------------------------------------------------- helpers

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Use the GPU if there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def use_mixed_precision(device):
    """Half precision (float16) is only faster on GPUs with Tensor Cores (e.g. Colab T4).
    GTX 16xx cards have none, so there it is ~3x slower and normal precision is used."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 7 and "GTX 16" not in torch.cuda.get_device_name(device)


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only predicts.

    Returns (average loss, true classes, predicted probabilities per class).
    """
    training = optimizer is not None
    model.train(training)
    use_amp = use_mixed_precision(device)
    total_loss, all_labels, all_probs = 0.0, [], []

    with torch.set_grad_enabled(training):
        for images, features, labels in loader:
            images, features, labels = images.to(device), features.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                scores = model(images, features)
                loss = criterion(scores, labels)       # how wrong the model was
            if training:                               # learn from the mistakes
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(labels)
            all_labels.append(labels.cpu())
            all_probs.append(torch.softmax(scores.float(), dim=1).detach().cpu())

    labels = torch.cat(all_labels).numpy()
    probs = torch.cat(all_probs).numpy()
    return total_loss / len(labels), labels, probs


# ----------------------------------------------------------------------------- training

def train(cfg, table, image_dir, runs_dir):
    """Train (or continue) one run. Returns its folder."""
    run_dir = Path(runs_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "DONE").exists():
        print(f"{cfg.run_name}: already finished - delete {run_dir / 'DONE'} to train again.")
        return run_dir

    # --- Data, saved settings and the model
    set_seed(cfg.seed)
    device = get_device()
    loaders, feature_scaler = make_loaders(
        table, image_dir, cfg.use_features, cfg.batch_size, cfg.num_workers, cfg.image_size)
    n_features = len(feature_scaler.output_names) if feature_scaler else 0
    if feature_scaler:
        feature_scaler.save(run_dir / "feature_scaler.json")
    (run_dir / "config.json").write_text(json.dumps({**asdict(cfg), "n_features": n_features}, indent=2))

    pretrained = cfg.pretrained and cfg.model_name != "baseline_cnn"   # the Baseline CNN starts from zero
    model = FusionModel(cfg.model_name, n_features, pretrained=pretrained).to(device)

    # --- How the model learns
    backbone_lr = cfg.backbone_lr if pretrained else cfg.lr   # from scratch: one learning rate for all
    optimizer = torch.optim.AdamW(model.parameter_groups(cfg.lr, backbone_lr), weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)  # lr slowly goes down
    grad_scaler = torch.amp.GradScaler(device.type, enabled=use_mixed_precision(device))
    criterion = nn.CrossEntropyLoss(weight=class_weights(table).to(device))   # rare classes count more
    torch.backends.cudnn.benchmark = True      # let the GPU pick its fastest method for our image size

    # --- Continue from last time, if there is saved progress
    progress = {"epoch": 0, "best_f1": -1.0, "bad_epochs": 0, "history": []}
    last_path = run_dir / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        # The saved scaler is empty if mixed precision was off when it was saved (e.g. trained on
        # the laptop GPU, resumed on Colab). Then just start the scaler fresh instead.
        if state["grad_scaler"]:
            grad_scaler.load_state_dict(state["grad_scaler"])
        progress = {key: state[key] for key in progress}
        print(f"Resuming {cfg.run_name} from epoch {progress['epoch'] + 1} "
              f"(best val macro F1 so far {progress['best_f1']:.3f})")

    print(f"Training {cfg.run_name} on {device} | train {len(loaders['train'].dataset):,} "
          f"| val {len(loaders['val'].dataset):,} | patient details: {n_features}")

    # --- The training loop: learn on train, check on val, keep the best
    history = progress["history"]
    for epoch in range(progress["epoch"] + 1, cfg.epochs + 1):
        started = time.time()
        train_loss, y_train, p_train = run_epoch(model, loaders["train"], device, criterion,
                                                 optimizer, grad_scaler)
        val_loss, y_val, p_val = run_epoch(model, loaders["val"], device, criterion)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_macro_f1": f1_score(y_train, p_train.argmax(1), average="macro"),
            "val_macro_f1": f1_score(y_val, p_val.argmax(1), average="macro"),
            "val_accuracy": float((p_val.argmax(1) == y_val).mean()),
            "seconds": time.time() - started,
        }
        history.append(row)

        improved = row["val_macro_f1"] > progress["best_f1"]
        if improved:                                   # best so far: save this model
            progress["best_f1"], progress["bad_epochs"] = row["val_macro_f1"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_macro_f1": row["val_macro_f1"]},
                       run_dir / "best_model.pt")
        else:
            progress["bad_epochs"] += 1
        print(f"epoch {epoch:2d} | train loss {train_loss:.3f} | val loss {val_loss:.3f} | "
              f"val acc {row['val_accuracy']:.3f} | val macro F1 {row['val_macro_f1']:.3f}"
              f"{'  * best' if improved else ''} | {row['seconds']:.0f}s")

        # Save progress, so a disconnect loses at most this one epoch.
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "grad_scaler": grad_scaler.state_dict(),
            "epoch": epoch, "best_f1": progress["best_f1"], "bad_epochs": progress["bad_epochs"],
            "history": history,
        }, last_path)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        if progress["bad_epochs"] >= cfg.patience:    # early stopping
            print(f"Early stopping: no improvement for {cfg.patience} epochs.")
            break

    # --- Finished
    best_f1 = progress["best_f1"]
    (run_dir / "DONE").write_text(f"best val macro F1 {best_f1:.4f}\n")
    last_path.unlink(missing_ok=True)                  # progress file no longer needed (saves space)
    print(f"Finished {cfg.run_name}: best val macro F1 = {best_f1:.3f}")
    return run_dir
