"""The image models and the fusion model that adds the patient details.

    ECG image -------> image model -------> image features ----+
                                                               +--> classifier --> AH / MI / HMI / NP
    patient details -> small network ----> detail features ----+
                       (version B only)

Note: the names of the parts (image_model, detail_model, classifier, ...) are stored inside the
saved models. Renaming them would stop the trained models from loading.
"""

import torch
from torch import nn
from torchvision import models as tv

from . import config

# The 3 image models we train (in this order).
MODEL_NAMES = ["baseline_cnn", "resnet18", "efficientnet_b0"]
DISPLAY_NAMES = {
    "baseline_cnn": "Baseline CNN",
    "resnet18": "ResNet-18",
    "efficientnet_b0": "EfficientNet-B0",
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
    raise ValueError(f"unknown model '{name}'; choose from {MODEL_NAMES}")


class FusionModel(nn.Module):
    """Image model + (optional) patient-details network, trained together as one model.

    n_features = 0  -> version A (image only)
    n_features > 0  -> version B (image + that many patient-detail numbers)
    """

    def __init__(self, model_name, n_features=0, n_classes=len(config.CLASSES), pretrained=True):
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


def count_parameters(model):
    """How many numbers the model learns (its size)."""
    return sum(p.numel() for p in model.parameters())
