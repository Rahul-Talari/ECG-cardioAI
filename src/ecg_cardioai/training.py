"""Train one model version, saving progress after every epoch so Colab disconnects are safe."""

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from . import config
from .config import MODEL_SETTINGS  # noqa: F401  (re-exported for notebooks/scripts)
from .data import class_weights, make_loaders
from .models import FusionModel


@dataclass
class TrainConfig:
    model_name: str
    use_features: bool                      # False = version A (image only), True = version B
    epochs: int = 25
    batch_size: int = 32
    lr: float = 1e-3                        # new layers (classifier, details network)
    backbone_lr: float = 1e-4               # pretrained image model (smaller: keep ImageNet knowledge)
    weight_decay: float = 1e-4
    patience: int = 6                       # stop after this many epochs without improvement
    image_size: tuple = config.IMAGE_SIZE
    num_workers: int = 2
    seed: int = 42
    pretrained: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def run_name(self):
        version = "B_image_details" if self.use_features else "A_image_only"
        return f"{self.model_name}__{version}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def use_mixed_precision(device):
    """Half precision (float16) is only faster on GPUs with Tensor Cores (e.g. Colab T4).
    GTX 16xx cards have none, so there it is ~3x slower and normal precision is used."""
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 7 and "GTX 16" not in torch.cuda.get_device_name(device)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    """One pass over the data. Trains if an optimizer is given. Returns (loss, labels, probabilities)."""
    training = optimizer is not None
    model.train(training)
    use_amp = use_mixed_precision(device)
    total_loss, all_labels, all_probs = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, features, labels in loader:
            images, features, labels = images.to(device), features.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images, features)
                loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(labels)
            all_labels.append(labels.cpu())
            all_probs.append(torch.softmax(logits.float(), dim=1).detach().cpu())
    labels = torch.cat(all_labels).numpy()
    probs = torch.cat(all_probs).numpy()
    return total_loss / len(labels), labels, probs


def train(cfg, table, image_dir, runs_dir):
    """Train (or resume) one run. Saves to runs_dir/<run_name>/:
        last.pt         progress after the latest epoch (used to resume)
        best_model.pt   weights with the best validation macro F1
        history.csv     loss and scores per epoch
        config.json, feature_scaler.json (version B only)
    """
    run_dir = Path(runs_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "DONE").exists():
        print(f"{cfg.run_name}: already finished - delete {run_dir / 'DONE'} to train again.")
        return run_dir

    set_seed(cfg.seed)
    device = get_device()
    loaders, feature_scaler = make_loaders(
        table, image_dir, cfg.use_features, cfg.batch_size, cfg.num_workers, cfg.image_size)
    n_features = len(feature_scaler.output_names) if feature_scaler else 0
    if feature_scaler:
        feature_scaler.save(run_dir / "feature_scaler.json")
    (run_dir / "config.json").write_text(json.dumps({**asdict(cfg), "n_features": n_features}, indent=2))

    pretrained = cfg.pretrained and cfg.model_name != "baseline_cnn"
    model = FusionModel(cfg.model_name, n_features, pretrained=pretrained).to(device)
    backbone_lr = cfg.backbone_lr if pretrained else cfg.lr  # from-scratch model: one learning rate
    optimizer = torch.optim.AdamW(model.parameter_groups(cfg.lr, backbone_lr), weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    torch.backends.cudnn.benchmark = True  # pick the fastest convolution method for our fixed image size
    grad_scaler = torch.amp.GradScaler(device.type, enabled=use_mixed_precision(device))
    criterion = nn.CrossEntropyLoss(weight=class_weights(table).to(device))

    start_epoch, best_f1, bad_epochs, history = 1, -1.0, 0, []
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
        start_epoch, best_f1 = state["epoch"] + 1, state["best_f1"]
        bad_epochs, history = state["bad_epochs"], state["history"]
        print(f"Resuming {cfg.run_name} from epoch {start_epoch} (best val macro F1 so far {best_f1:.3f})")

    print(f"Training {cfg.run_name} on {device} | train {len(loaders['train'].dataset):,} "
          f"| val {len(loaders['val'].dataset):,} | patient details: {n_features}")
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        train_loss, y_tr, p_tr = run_epoch(model, loaders["train"], device, criterion, optimizer, grad_scaler)
        val_loss, y_va, p_va = run_epoch(model, loaders["val"], device, criterion)
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_macro_f1": f1_score(y_tr, p_tr.argmax(1), average="macro"),
            "val_macro_f1": f1_score(y_va, p_va.argmax(1), average="macro"),
            "val_accuracy": float((p_va.argmax(1) == y_va).mean()),
            "seconds": time.time() - t0,
        }
        history.append(row)
        improved = row["val_macro_f1"] > best_f1
        if improved:
            best_f1, bad_epochs = row["val_macro_f1"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_macro_f1": best_f1},
                       run_dir / "best_model.pt")
        else:
            bad_epochs += 1
        print(f"epoch {epoch:2d} | train loss {train_loss:.3f} | val loss {val_loss:.3f} | "
              f"val acc {row['val_accuracy']:.3f} | val macro F1 {row['val_macro_f1']:.3f}"
              f"{'  * best' if improved else ''} | {row['seconds']:.0f}s")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "grad_scaler": grad_scaler.state_dict(),
            "epoch": epoch, "best_f1": best_f1, "bad_epochs": bad_epochs, "history": history,
        }, last_path)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if bad_epochs >= cfg.patience:
            print(f"Early stopping: no improvement for {cfg.patience} epochs.")
            break

    (run_dir / "DONE").write_text(f"best val macro F1 {best_f1:.4f}\n")
    last_path.unlink(missing_ok=True)  # resume file no longer needed (saves Drive space)
    print(f"Finished {cfg.run_name}: best val macro F1 = {best_f1:.3f}")
    return run_dir
