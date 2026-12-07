"""Load ECG images and patient details for training (PyTorch datasets and loaders)."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config
from .ecg_image import image_path


# ----------------------------------------------------------------------------- patient details

class FeatureScaler:
    """Turns patient details into model-ready numbers.

    - Missing values are filled with the training median, and a 0/1 "was missing" flag is
      added for every detail that can be missing (so the model knows the value was guessed).
    - Every value is then scaled to mean 0 and standard deviation 1.
    Fitted on the training split only, and saved with each model so the app uses the same numbers.
    """

    def __init__(self, features=None):
        self.features = list(features or config.FEATURE_NAMES)
        self.median, self.mean, self.std, self.flag_features = {}, {}, {}, []

    def fit(self, table):
        train = table[self.features].astype(float)
        self.median = train.median().to_dict()
        self.flag_features = [f for f in self.features if train[f].isna().any()]
        filled = train.fillna(self.median)
        self.mean = filled.mean().to_dict()
        self.std = filled.std().replace(0, 1).to_dict()
        return self

    @property
    def output_names(self):
        return self.features + [f"{f}_missing" for f in self.flag_features]

    def transform(self, table):
        values = table[self.features].astype(float)
        flags = values[self.flag_features].isna().astype(np.float32).to_numpy()
        filled = values.fillna(self.median)
        scaled = ((filled - self.mean) / self.std).to_numpy(np.float32)
        return np.concatenate([scaled, flags], axis=1)

    def to_dict(self):
        return {"features": self.features, "median": self.median, "mean": self.mean,
                "std": self.std, "flag_features": self.flag_features}

    @classmethod
    def from_dict(cls, data):
        scaler = cls(data["features"])
        scaler.median, scaler.mean, scaler.std = data["median"], data["mean"], data["std"]
        scaler.flag_features = data["flag_features"]
        return scaler

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


# ----------------------------------------------------------------------------- images

def image_transform(train, image_size=config.IMAGE_SIZE):
    """Resize + normalise. Training adds light augmentation (no flips: ECG time runs left to right)."""
    steps = [T.Resize(image_size)]
    if train:
        steps += [
            T.RandomAffine(degrees=0, translate=(0.02, 0.02), scale=(0.95, 1.05), fill=255),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    steps += [T.ToTensor(), T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)]
    return T.Compose(steps)


class ECGDataset(Dataset):
    """Returns (image, patient details, label) for each ECG in the table."""

    def __init__(self, table, image_dir, transform, scaler=None):
        self.ids = table.index.to_numpy()
        self.labels = table["label_idx"].to_numpy()
        self.image_dir = image_dir
        self.transform = transform
        if scaler is not None:
            self.features = scaler.transform(table)
        else:
            self.features = np.zeros((len(table), 0), np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(image_path(self.image_dir, self.ids[i])) as img:
            image = self.transform(img.convert("RGB"))
        return image, torch.from_numpy(self.features[i]), int(self.labels[i])


def make_loaders(table, image_dir, use_features, batch_size=32, num_workers=2,
                 image_size=config.IMAGE_SIZE, scaler=None):
    """Train / val / test loaders. Returns (loaders, scaler); scaler is None for image-only."""
    if use_features and scaler is None:
        scaler = FeatureScaler().fit(table[table["split"] == "train"])
    if not use_features:
        scaler = None
    loaders = {}
    for split in ["train", "val", "test"]:
        part = table[table["split"] == split]
        dataset = ECGDataset(part, image_dir, image_transform(split == "train", image_size), scaler)
        loaders[split] = DataLoader(
            dataset, batch_size=batch_size, shuffle=split == "train", num_workers=num_workers,
            pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0,
        )
    return loaders, scaler


def class_weights(table):
    """Bigger weight for rare classes: weight = total / (number of classes x class count)."""
    counts = table[table["split"] == "train"]["label_idx"].value_counts().reindex(
        range(len(config.CLASSES)), fill_value=0).to_numpy(float)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)
