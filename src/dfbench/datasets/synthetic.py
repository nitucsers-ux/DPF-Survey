"""A fully self-contained synthetic deepfake dataset.

Why this exists
---------------
Public deepfake datasets are large (tens to hundreds of GB) and gated behind
EULAs, so a benchmark that *only* runs on them cannot be executed in CI or by a
reviewer in seconds. ``SyntheticFaces`` fabricates ``real`` and ``fake``
face-like images where the fakes carry the *same families of artifacts* that
real generators leave behind, so the forensic detectors have genuine signal.

Crucially, the task is **calibrated to be non-trivial**. Each fake is produced
by sampling a *dominant artifact family* (plus weak traces of others), and the
artifact strength is jittered per sample so that some fakes are nearly
imperceptible. Real images also undergo benign post-processing (compression /
blur), so naive cues do not solve the task. The artifact families are:

  * ``spectral`` -- periodic high-frequency peaks from decoder up-sampling
    (Durall et al., 2020); detectable in the FFT/DCT spectrum.
  * ``blend``    -- a soft compositing seam plus colour offset (face-swap
    signature); a spatial/colour cue.
  * ``compress`` -- coarse block quantisation (re-encoding artifact).
  * ``warp``     -- mild geometric warping of the inner face region.

Different *domains* (selected by ``family_mix``) weight these families
differently, which reproduces the cross-dataset generalisation gap: a detector
tuned to one family transfers imperfectly to a domain dominated by another.
Everything is seeded, so each split is byte-reproducible.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from .base import FAKE, REAL, DeepfakeDataset, Sample
from ..utils import DATASETS

# Default family weights per "domain". The benchmark's training domain
# ("standard") is spectral/blend heavy; the shifted domain ("shifted") is
# compress/warp heavy -- so cross-domain transfer is genuinely harder.
_DOMAIN_MIX: Dict[str, Dict[str, float]] = {
    "standard": {"spectral": 0.40, "blend": 0.35, "compress": 0.15, "warp": 0.10},
    "shifted":  {"spectral": 0.15, "blend": 0.15, "compress": 0.40, "warp": 0.30},
}


def _smooth_noise(h: int, w: int, scale: int, rng: np.random.Generator) -> np.ndarray:
    small = rng.random((max(2, h // scale), max(2, w // scale)))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _base_face(size: int, rng: np.random.Generator) -> np.ndarray:
    """A crude but structured 'face': textured background + skin ellipse +
    eyes + mouth, with per-image colour/lighting variation."""
    img = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        img[..., c] = 50 + 110 * _smooth_noise(size, size, int(rng.integers(6, 12)), rng)
    skin = np.array([200, 165, 140], dtype=np.float32) + rng.normal(0, 18, 3)
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size * (0.5 + rng.normal(0, 0.02)), size * (0.5 + rng.normal(0, 0.02))
    ry, rx = size * (0.38 + rng.normal(0, 0.02)), size * (0.30 + rng.normal(0, 0.02))
    face_mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    shading = 0.80 + 0.4 * _smooth_noise(size, size, 6, rng)
    for c in range(3):
        img[..., c] = np.where(face_mask, skin[c] * shading, img[..., c])

    def blob(cy_, cx_, ry_, rx_, color):
        m = ((yy - cy_) / ry_) ** 2 + ((xx - cx_) / rx_) ** 2 <= 1.0
        for c in range(3):
            img[..., c] = np.where(m, color[c], img[..., c])

    eye = np.array([45, 40, 38], dtype=np.float32) + rng.normal(0, 6, 3)
    blob(cy - 0.07 * size, cx - 0.12 * size, size * 0.035, size * 0.06, eye)
    blob(cy - 0.07 * size, cx + 0.12 * size, size * 0.035, size * 0.06, eye)
    blob(cy + 0.16 * size, cx, size * 0.03, size * 0.10,
         np.array([120, 70, 70], dtype=np.float32) + rng.normal(0, 8, 3))
    return np.clip(img, 0, 255)


def _benign_postprocess(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Post-processing that happens to *all* online media (real and fake), so
    it cannot by itself separate the classes."""
    out = img.astype(np.float32)
    if rng.random() < 0.7:  # light JPEG re-encode
        q = int(rng.integers(80, 96))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out.astype(np.uint8),
                               cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR),
                           cv2.COLOR_BGR2RGB).astype(np.float32)
    if rng.random() < 0.4:  # mild blur
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(rng.uniform(0.3, 0.8)))
    out += rng.normal(0, rng.uniform(1.0, 3.5), out.shape)  # sensor noise
    return np.clip(out, 0, 255)


# --------------------------------------------------------------------------- #
# Artifact families (each takes a float image, returns float image).          #
# ``s`` in [0,1] scales artifact strength (per-sample subtlety).              #
# --------------------------------------------------------------------------- #
def _art_spectral(img, rng, s):
    size = img.shape[0]
    factor = int(rng.choice([2, 3]))
    low = cv2.resize(img, (size // factor, size // factor), interpolation=cv2.INTER_AREA)
    up = cv2.resize(low, (size, size), interpolation=cv2.INTER_NEAREST)
    up = cv2.GaussianBlur(up, (3, 3), 0.5)
    return img * (1 - s) + up * s


def _art_blend(img, rng, s):
    size = img.shape[0]
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size * 0.5, size * 0.5
    ry, rx = size * 0.34, size * 0.27
    inner = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0).astype(np.float32)
    seam = cv2.GaussianBlur(inner, (0, 0), sigmaX=size * 0.03)[..., None]
    donor = np.roll(img, shift=int(rng.integers(2, 6)), axis=1)
    donor = donor * (1.0 + rng.normal(0, 0.05 * s, 3))
    blended = donor * seam + img * (1.0 - seam)
    return img * (1 - s) + blended * s


def _art_compress(img, rng, s):
    q = float(rng.uniform(8, 20))
    quant = np.round(img / q) * q
    return img * (1 - s) + quant * s


def _art_warp(img, rng, s):
    size = img.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    amp = s * size * 0.02
    dx = amp * np.sin(2 * np.pi * yy / (size * 0.5) + rng.uniform(0, 6))
    dy = amp * np.cos(2 * np.pi * xx / (size * 0.5) + rng.uniform(0, 6))
    map_x = np.clip(xx + dx, 0, size - 1)
    map_y = np.clip(yy + dy, 0, size - 1)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


_FAMILIES = {"spectral": _art_spectral, "blend": _art_blend,
             "compress": _art_compress, "warp": _art_warp}


def _make_fake(base: np.ndarray, mix: Dict[str, float], difficulty: float,
               rng: np.random.Generator) -> str:
    """Apply a dominant artifact family (+ weak traces of others) in place-ish;
    returns the chosen dominant family name. Strength shrinks with difficulty."""
    fams = list(mix.keys())
    probs = np.array([mix[f] for f in fams], dtype=np.float64)
    probs /= probs.sum()
    dom = str(rng.choice(fams, p=probs))
    out = base
    # dominant family: strength jittered, scaled down by difficulty
    s_dom = float(np.clip(rng.uniform(0.45, 0.95) * (1.0 - 0.5 * difficulty), 0.1, 1.0))
    out = _FAMILIES[dom](out, rng, s_dom)
    # weak traces of one or two other families
    for other in rng.choice([f for f in fams if f != dom],
                            size=int(rng.integers(0, 2)), replace=False):
        out = _FAMILIES[other](out, rng, float(rng.uniform(0.05, 0.25)))
    base[...] = out
    return dom


@DATASETS.register("synthetic")
class SyntheticFaces(DeepfakeDataset):
    """Seeded synthetic real/fake face dataset with calibrated difficulty.

    Parameters
    ----------
    image_size : int
    n_per_class : dict   {"train": N, "val": N, "test": N} per class
    seed : int
    domain : str         "standard" or "shifted" (sets the artifact family mix)
    family_mix : dict    explicit family weights (overrides ``domain``)
    difficulty : float   0 = strong artifacts (easy), 1 = subtle (hard).
                         ~0.45 lands detectors in a realistic 0.8-0.95 band.
    label_noise : float  fraction of labels randomly flipped (annotation noise)
    """

    name = "synthetic"

    def __init__(self, image_size: int = 128,
                 n_per_class: Optional[dict] = None, seed: int = 1234,
                 domain: str = "standard",
                 family_mix: Optional[Dict[str, float]] = None,
                 difficulty: float = 0.45, label_noise: float = 0.02) -> None:
        super().__init__(image_size=image_size)
        self.n_per_class = n_per_class or {"train": 300, "val": 80, "test": 120}
        self.seed = seed
        self.mix = family_mix or _DOMAIN_MIX[domain]
        self.difficulty = float(difficulty)
        self.label_noise = float(label_noise)

    def _load_split(self, split: str) -> List[Sample]:
        n = int(self.n_per_class[split])
        split_seed = self.seed + {"train": 0, "val": 10_000, "test": 20_000}[split]
        rng = np.random.default_rng(split_seed)
        samples: List[Sample] = []
        for i in range(n):
            # real
            real = _benign_postprocess(_base_face(self.image_size, rng), rng)
            samples.append(Sample(image=real, label=REAL, source="pristine",
                                  sample_id=f"{split}_real_{i:05d}"))
            # fake (independent base face -> artifacts -> same benign post-proc)
            base2 = _base_face(self.image_size, rng)
            dom = _make_fake(base2, self.mix, self.difficulty, rng)
            fake = _benign_postprocess(base2, rng)
            samples.append(Sample(image=fake, label=FAKE, source=dom,
                                  sample_id=f"{split}_fake_{i:05d}"))
        # annotation noise
        if self.label_noise > 0:
            k = int(round(self.label_noise * len(samples)))
            for idx in rng.choice(len(samples), size=k, replace=False):
                samples[idx].label = 1 - samples[idx].label
        rng.shuffle(samples)
        return samples
