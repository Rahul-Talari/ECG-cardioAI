"""Image models (backbones) and the fusion model that adds patient details.

    ECG image ------> image model ------> image features --+
                                                           +--> classifier --> AH / MI / HMI / NP
    patient details -> small network -> detail features ---+   (version B only)
"""

import torch
from torch import nn
from torchvision import models as tv

from . import config

MODEL_NAMES = ["baseline_cnn", "squeezenet", "alexnet", "resnet18", "efficientnet_b0"]
DISPLAY_NAMES = {
    "baseline_cnn": "Baseline CNN",
    "squeezenet": "SqueezeNet 1.1",
    "alexnet": "AlexNet",
    "resnet18": "ResNet-18",
    "efficientnet_b0": "EfficientNet-B0",
}


class BaselineCNN(nn.Module):
    """Small CNN built from scratch: 4 blocks of convolution -> batch norm -> ReLU -> pooling."""

    def __init__(self, channels=(32, 64, 128, 256)):
        super().__init__()
        layers, in_ch = [], 3
        for out_ch in channels:
            layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out_features = in_ch

    def forward(self, x):
        return self.pool(self.features(x))


def build_backbone(name, pretrained=True):
    """Return (module, number of output features). Pretrained = ImageNet weights."""
    if name == "baseline_cnn":
        net = BaselineCNN()
        return net, net.out_features
    if name == "alexnet":
        net = tv.alexnet(weights=tv.AlexNet_Weights.DEFAULT if pretrained else None)
        net.classifier[6] = nn.Identity()  # keep the 4096 features, drop the ImageNet output
        return net, 4096
    if name == "squeezenet":
        net = tv.squeezenet1_1(weights=tv.SqueezeNet1_1_Weights.DEFAULT if pretrained else None)
        return nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten()), 512
    if name == "resnet18":
        net = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT if pretrained else None)
        net.fc = nn.Identity()
        return net, 512
    if name == "efficientnet_b0":
        net = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        net.classifier = nn.Identity()
        return net, 1280
    raise ValueError(f"unknown model '{name}'; choose from {MODEL_NAMES}")


class FusionModel(nn.Module):
    """Image model + (optional) patient-details network, trained together.

    n_features = 0 gives version A (image only); n_features > 0 gives version B (image + details).
    """

    def __init__(self, model_name, n_features=0, n_classes=len(config.CLASSES), pretrained=True):
        super().__init__()
        self.model_name = model_name
        self.n_features = n_features
        self.image_model, image_dim = build_backbone(model_name, pretrained)
        detail_dim = 0
        if n_features:
            detail_dim = 32
            self.detail_model = nn.Sequential(
                nn.Linear(n_features, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
                nn.Linear(64, detail_dim), nn.ReLU(inplace=True),
            )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(image_dim + detail_dim, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, image, features=None):
        x = self.image_model(image)
        if self.n_features:
            x = torch.cat([x, self.detail_model(features)], dim=1)
        return self.classifier(x)

    def parameter_groups(self, lr, backbone_lr):
        """Pretrained image model learns more slowly than the new layers (keeps ImageNet knowledge)."""
        new_params = [p for n, p in self.named_parameters() if not n.startswith("image_model.")]
        return [
            {"params": self.image_model.parameters(), "lr": backbone_lr},
            {"params": new_params, "lr": lr},
        ]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
