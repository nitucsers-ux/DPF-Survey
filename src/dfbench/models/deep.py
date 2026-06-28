"""Optional deep detectors (PyTorch).

This module is import-safe even when PyTorch is absent: the heavy imports happen
lazily inside the classes. When ``torch`` *is* installed, you get a unified
:class:`DeepDetector` training wrapper around three architectures that recur as
strong baselines in the deepfake literature:

* **MesoNet** (Afchar et al., WIFS 2018) -- a tiny, faithful re-implementation;
  good sanity-check baseline that trains in minutes even on CPU.
* **Xception** (Chollet, 2017; the FaceForensics++ baseline of Rossler et al.,
  2019) -- loaded from ``timm`` when available, else a compact separable-conv
  fallback.
* **EfficientNet-B4** and **ViT-B/16** -- loaded from ``timm``/``torchvision``
  when available; these are the backbones behind many 2022-2025 SOTA detectors.

All share one training loop, so swapping architectures is a config change.
The classical detectors remain the default so the demo runs without torch.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from ..utils import MODELS, get_logger
from .base import Detector

LOG = get_logger()


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Architectures (defined lazily to keep the module import-safe without torch). #
# --------------------------------------------------------------------------- #
def _build_meso(num_classes: int = 1):
    import torch.nn as nn

    def conv_block(cin, cout, pool):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
            nn.BatchNorm2d(cout), nn.MaxPool2d(pool),
        )

    class Meso4(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                conv_block(3, 8, 2), conv_block(8, 8, 2),
                conv_block(8, 16, 2), conv_block(16, 16, 4),
            )
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Dropout(0.5), nn.Linear(16, 16), nn.LeakyReLU(0.1),
                nn.Dropout(0.5), nn.Linear(16, num_classes),
            )

        def forward(self, x):
            return self.head(self.features(x))

    return Meso4()


def _build_timm(arch: str, num_classes: int = 1):
    """Try timm, then torchvision, else fall back to a separable-conv net."""
    try:
        import timm
        return timm.create_model(arch, pretrained=False, num_classes=num_classes)
    except Exception:
        LOG.warning("timm unavailable or arch '%s' missing; using fallback CNN", arch)
        return _build_separable_fallback(num_classes)


def _build_separable_fallback(num_classes: int = 1):
    import torch.nn as nn

    def sep(cin, cout, stride=1):
        return nn.Sequential(
            nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin),
            nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    class SepNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1),
                                      nn.BatchNorm2d(32), nn.ReLU(inplace=True))
            self.body = nn.Sequential(
                sep(32, 64, 2), sep(64, 128, 2), sep(128, 128),
                sep(128, 256, 2), sep(256, 256),
            )
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Dropout(0.3), nn.Linear(256, num_classes))

        def forward(self, x):
            return self.head(self.body(self.stem(x)))

    return SepNet()


_ARCH_BUILDERS = {
    "mesonet": lambda: _build_meso(),
    "xception": lambda: _build_timm("xception"),
    "efficientnet_b4": lambda: _build_timm("efficientnet_b4"),
    "vit_b16": lambda: _build_timm("vit_base_patch16_224"),
}


class DeepDetector(Detector):
    """Unified training wrapper around a torch architecture."""

    name = "deep"
    requires_torch = True

    def __init__(self, arch: str = "mesonet", epochs: int = 10,
                 batch_size: int = 32, lr: float = 1e-3,
                 image_size: int = 128, device: Optional[str] = None) -> None:
        if not torch_available():
            raise RuntimeError(
                "DeepDetector requires PyTorch. Install with "
                "`pip install dfbench[deep]` or use a classical model "
                "(model.name: fusion) for the CPU demo."
            )
        if arch not in _ARCH_BUILDERS:
            raise KeyError(f"unknown arch '{arch}'; choose {sorted(_ARCH_BUILDERS)}")
        import torch

        self.arch = arch
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.image_size = image_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _ARCH_BUILDERS[arch]().to(self.device)

    def _tensor(self, images: np.ndarray):
        import torch
        import torch.nn.functional as F

        x = torch.from_numpy(images.astype(np.float32) / 255.0)
        x = x.permute(0, 3, 1, 2)  # NHWC -> NCHW
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=self.image_size, mode="bilinear",
                              align_corners=False)
        # imagenet-ish normalisation
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (x - mean) / std

    def fit(self, images: np.ndarray, labels: np.ndarray) -> "DeepDetector":
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        x = self._tensor(images)
        y = torch.from_numpy(labels.astype(np.float32)).view(-1, 1)
        loader = DataLoader(TensorDataset(x, y), batch_size=self.batch_size,
                            shuffle=True)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        self.model.train()
        for epoch in range(self.epochs):
            running = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                out = self.model(xb)
                loss = loss_fn(out, yb)
                loss.backward()
                opt.step()
                running += float(loss) * len(xb)
            LOG.info("[%s] epoch %d/%d loss=%.4f", self.arch, epoch + 1,
                     self.epochs, running / len(x))
        return self

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        import torch

        self.model.eval()
        out = []
        with torch.no_grad():
            x = self._tensor(images)
            for i in range(0, len(x), self.batch_size):
                xb = x[i:i + self.batch_size].to(self.device)
                logits = self.model(xb)
                out.append(torch.sigmoid(logits).cpu().numpy().ravel())
        return np.concatenate(out, axis=0)

    def save(self, path: str | Path) -> None:
        import torch
        torch.save({"arch": self.arch, "state_dict": self.model.state_dict(),
                    "image_size": self.image_size}, path)

    def config(self) -> dict:
        return {"name": self.name, "arch": self.arch, "epochs": self.epochs,
                "device": self.device}


@MODELS.register("deep")
def _build_deep(arch: str = "mesonet", **kwargs: object) -> DeepDetector:
    return DeepDetector(arch=arch, **kwargs)  # type: ignore[arg-type]
