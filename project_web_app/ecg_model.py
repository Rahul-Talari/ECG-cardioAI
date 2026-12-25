"""The parts of the project the app needs: settings, image and patient-detail preparation, and
the model itself. The same code is in the model notebooks (01-03, 05), where the models are trained.

If the model or the patient details change in a notebook, make the same change here.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models as tv
from torchvision import transforms as T

# ----------------------------------------------------------------------------- classes
# The 4 classes the model chooses from. Their order gives each class its number
# (AH = 0, MI = 1, HMI = 2, NP = 3), so never change the order.
CLASSES = ["AH", "MI", "HMI", "NP"]
CLASS_NAMES = {
    "AH": "Abnormal Heartbeat",
    "MI": "Myocardial Infarction",
    "HMI": "History of Myocardial Infarction",
    "NP": "Normal Person",
}

# ----------------------------------------------------------------------------- patient details
# Only values printed on a standard ECG report or known about the patient, so the
# Streamlit app can ask the user for exactly the same inputs.
# Never used as input (they give away the answer): scp_codes, report, infarction_stadium,
# extra_beats, medical history; also device/site/nurse/date (shortcuts, not medicine).
PATIENT_FEATURES = {
    # name in our tables : (source, column, unit, description)
    # source "ptbxl" = PTB-XL patient table; "12sl" = PTB-XL+ measurements made by
    # the GE 12SL program (the numbers printed at the top of an ECG report)
    "age":        ("ptbxl", "age", "years", "Age"),
    "sex":        ("ptbxl", "sex", "0 = male, 1 = female", "Sex"),
    "height":     ("ptbxl", "height", "cm", "Height"),
    "weight":     ("ptbxl", "weight", "kg", "Weight"),
    "heart_rate": ("12sl", "HR_Ventr_Global", "bpm", "Heart rate"),
    "pr":         ("12sl", "PR_Int_Global", "ms", "PR interval"),
    "qrs":        ("12sl", "QRS_Dur_Global", "ms", "QRS duration"),
    "qt":         ("12sl", "QT_Int_Global", "ms", "QT interval"),
    "qtc":        ("12sl", "QT_IntCorr_Global", "ms", "QTc interval (corrected QT)"),
    "p_axis":     ("12sl", "P_AxisFront_Global", "degrees", "P axis"),
    "r_axis":     ("12sl", "R_AxisFrontal_Global", "degrees", "R (QRS) axis"),
    "t_axis":     ("12sl", "T_AxisFront_Global", "degrees", "T axis"),
}
FEATURE_NAMES = list(PATIENT_FEATURES)  # just the 12 names, in this order
IMAGE_SIZE = (256, 512)    # model input (height, width); keeps the report's 1:2 shape

# Average colour and spread of the ImageNet photos the pretrained models learned from.
# Our images are adjusted with these numbers so they look "familiar" to those models.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------------- image files

def image_path(image_dir, ecg_id):
    """Where the picture of one ECG is stored, e.g. ecg_images/00042.png."""
    return Path(image_dir) / f"{int(ecg_id):05d}.png"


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
        self.features = list(features or FEATURE_NAMES)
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

def image_transform(train, image_size=IMAGE_SIZE):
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
    steps += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(steps)


# The 4 image models we train (in this order).
MODEL_NAMES = ["baseline_cnn", "resnet18", "efficientnet_b0", "convnext_tiny"]
DISPLAY_NAMES = {
    "baseline_cnn": "Baseline CNN",
    "resnet18": "ResNet-18",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
}


class BaselineCNN(nn.Module):
    """Small CNN built and trained from scratch.

    4 blocks, each: find patterns (convolution) -> steady the numbers (batch norm)
    -> keep positive signals (ReLU) -> halve the picture size (max pooling).
    Each block uses twice as many pattern detectors as the one before: 32, 64, 128, 256.
    """

    def __init__(self, channels=(32, 64, 128, 256)):
        super().__init__()
        layers, in_channels = [], 3                    # 3 = red, green, blue
        for out_channels in channels:
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        # Average each pattern detector over the whole picture -> one number per detector.
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out_features = in_channels

    def forward(self, x):
        return self.pool(self.features(x))


def build_backbone(name, pretrained=True):
    """Make an image model. Returns (model, how many numbers it outputs per image).

    pretrained=True starts from what the model learned on ImageNet photos. We remove the
    model's original last layer (which chose between 1,000 ImageNet objects) and keep its features.
    """
    if name == "baseline_cnn":
        net = BaselineCNN()
        return net, net.out_features
    if name == "resnet18":
        net = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT if pretrained else None)
        net.fc = nn.Identity()                         # remove the ImageNet output layer
        return net, 512
    if name == "efficientnet_b0":
        net = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        net.classifier = nn.Identity()                 # remove the ImageNet output layer
        return net, 1280
    if name == "convnext_tiny":
        net = tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        net.classifier[2] = nn.Identity()              # remove the ImageNet output layer
        return net, 768
    raise ValueError(f"unknown model '{name}'; choose from {MODEL_NAMES}")


class FusionModel(nn.Module):
    """Image model + (optional) patient-details network, trained together as one model.

    n_features = 0  -> version A (image only)
    n_features > 0  -> version B (image + that many patient-detail numbers)
    """

    def __init__(self, model_name, n_features=0, n_classes=len(CLASSES), pretrained=True):
        super().__init__()
        self.model_name = model_name
        self.n_features = n_features
        self.image_model, image_size = build_backbone(model_name, pretrained)

        detail_size = 0
        if n_features:
            detail_size = 32
            self.detail_model = nn.Sequential(        # small network for the patient details
                nn.Linear(n_features, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
                nn.Linear(64, detail_size), nn.ReLU(inplace=True),
            )

        # Makes the final decision from the image features (+ detail features).
        # Dropout randomly switches off some numbers during training, against memorising.
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(image_size + detail_size, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, image, features=None):
        x = self.image_model(image)
        if self.n_features:
            x = torch.cat([x, self.detail_model(features)], dim=1)   # put both side by side
        return self.classifier(x)                      # one score per class

    def parameter_groups(self, lr, backbone_lr):
        """Learning rates: the pretrained image model learns more slowly than the new parts,
        so it keeps what it learned on ImageNet."""
        new_parts = [p for name, p in self.named_parameters() if not name.startswith("image_model.")]
        return [
            {"params": self.image_model.parameters(), "lr": backbone_lr},
            {"params": new_parts, "lr": lr},
        ]


def get_device():
    """Use the GPU if there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
