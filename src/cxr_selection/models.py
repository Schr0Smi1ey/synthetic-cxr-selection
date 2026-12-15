"""DenseNet-121 classifier and the exact input normalization used for training and evaluation."""
import torch
from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121

MEAN = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


def classifier(pretrained=True, heads=4):
    """ImageNet DenseNet-121 with a new linear head per finding."""
    model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier = nn.Linear(model.classifier.in_features, heads)
    return model


def normalized(images):
    """uint8 grayscale N x 224 x 224 -> float N x 3 x 224 x 224 (repeat channels, /255, ImageNet mean/std)."""
    values = torch.from_numpy(images.copy()).unsqueeze(1).repeat(1, 3, 1, 1).float().div(255)
    return values.sub(MEAN).div(STD)


def masked_bce(logits, targets, mask, weights=None):
    """Mean over observed heads of per-head masked BCE (optionally per-image weighted)."""
    element = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    if weights is not None:
        element = element * weights[:, None]
    observed = mask.sum(dim=0)
    return ((element * mask).sum(dim=0) / observed.clamp_min(1))[observed > 0].mean()


def mean_binary_entropy(logits):
    """Predictive entropy averaged over the four heads (A6 difficulty score)."""
    import numpy as np
    probability = np.clip(1 / (1 + np.exp(-logits.astype(np.float64))), 1e-12, 1 - 1e-12)
    return -(probability * np.log(probability) + (1 - probability) * np.log1p(-probability)).mean(axis=1)
