"""Feed ECG images and patient details to the models (PyTorch datasets and loaders)."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config
from .ecg_image import image_path

SPLITS = ["train", "val", "test"]


# ----------------------------------------------------------------------------- patient details

class FeatureScaler:
    """Turns the patient details into numbers the model can use.

    1. A missing value is filled with the typical (median) value from the training data,
       and a 0/1 "was missing" flag is added, so the model knows the value was guessed.
    2. Every value is rescaled to an average of 0 and a spread of 1, so big numbers
       (QT interval ~400 ms) and small ones (sex 0/1) count equally.

    Learned from the training split only, and saved with each model (feature_scaler.json)
    so the app later turns the user's inputs into numbers in exactly the same way.
    """

    def __init__(self, features=None):
        self.features = list(features or config.FEATURE_NAMES)
        self.median = {}           # typical value of each detail
        self.mean = {}             # average, used for rescaling
        self.std = {}              # spread, used for rescaling
        self.flag_features = []    # details that can be missing (get a "_missing" flag)

    def fit(self, table):
        """Learn the median, average and spread from the (training) table."""
        values = table[self.features].astype(float)
        self.median = values.median().to_dict()
        self.flag_features = [f for f in self.features if values[f].isna().any()]
        filled = values.fillna(self.median)
        self.mean = filled.mean().to_dict()
        self.std = filled.std().replace(0, 1).to_dict()   # avoid dividing by 0
        return self

    @property
    def output_names(self):
        """Names of the numbers the model receives: the details, then the "missing" flags."""
        return self.features + [f"{f}_missing" for f in self.flag_features]

    def transform(self, table):
        """Table -> array of numbers (one row per ECG)."""
        values = table[self.features].astype(float)
        flags = values[self.flag_features].isna().astype(np.float32).to_numpy()
        filled = values.fillna(self.median)
        scaled = ((filled - self.mean) / self.std).to_numpy(np.float32)
        return np.concatenate([scaled, flags], axis=1)

    def save(self, path):
        data = {"features": self.features, "median": self.median, "mean": self.mean,
                "std": self.std, "flag_features": self.flag_features}
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        scaler = cls(data["features"])
        scaler.median, scaler.mean, scaler.std = data["median"], data["mean"], data["std"]
        scaler.flag_features = data["flag_features"]
        return scaler


# ----------------------------------------------------------------------------- images

def image_transform(train, image_size=config.IMAGE_SIZE):
    """Prepare a picture for the model: resize, then turn it into numbers.

    For training we also add small random changes (slight shift, zoom, brightness), so the
    model learns the waves and not the exact pixel positions. No mirroring: ECG time runs left to right.
    """
    steps = [T.Resize(image_size)]
    if train:
        steps += [
            T.RandomAffine(degrees=0, translate=(0.02, 0.02), scale=(0.95, 1.05), fill=255),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    steps += [T.ToTensor(), T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)]
    return T.Compose(steps)


class ECGDataset(Dataset):
    """Gives (image, patient details, class number) for each ECG in the table."""

    def __init__(self, table, image_dir, transform, scaler=None):
        self.ecg_ids = table.index.to_numpy()
        self.labels = table["label_idx"].to_numpy()
        self.image_dir = image_dir
        self.transform = transform
        if scaler is not None:
            self.features = scaler.transform(table)
        else:                                          # version A: no details (empty list per ECG)
            self.features = np.zeros((len(table), 0), np.float32)

    def __len__(self):
        return len(self.ecg_ids)

    def __getitem__(self, i):
        with Image.open(image_path(self.image_dir, self.ecg_ids[i])) as img:
            image = self.transform(img.convert("RGB"))
        return image, torch.from_numpy(self.features[i]), int(self.labels[i])


def make_loaders(table, image_dir, use_features, batch_size=32, num_workers=2,
                 image_size=config.IMAGE_SIZE, scaler=None):
    """Make the train / val / test loaders (they hand the data to the model in small batches).

    Returns (loaders, scaler). The scaler is None for version A (image only); for version B
    it is learned from the training split unless one is given.
    """
    if not use_features:
        scaler = None
    elif scaler is None:
        scaler = FeatureScaler().fit(table[table["split"] == "train"])

    loaders = {}
    for split in SPLITS:
        part = table[table["split"] == split]
        dataset = ECGDataset(part, image_dir, image_transform(split == "train", image_size), scaler)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",                  # new random order each epoch, for training only
            num_workers=num_workers,                   # background processes that load images
            pin_memory=torch.cuda.is_available(),      # faster copying to the GPU
            persistent_workers=num_workers > 0,
        )
    return loaders, scaler


def class_weights(table):
    """Give rare classes more weight, so a mistake on MI costs more than one on NP.

    weight = total training ECGs / (4 x ECGs of that class)
    """
    train = table[table["split"] == "train"]
    counts = (train["label_idx"].value_counts()
              .reindex(range(len(config.CLASSES)), fill_value=0)
              .to_numpy(float))
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)
