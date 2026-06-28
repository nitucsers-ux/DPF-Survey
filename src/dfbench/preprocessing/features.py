"""Hand-crafted forensic feature extractors.

Each extractor maps an RGB image to a fixed-length vector. They implement the
artifact cues that recur throughout the passive-detection literature:

* :class:`AzimuthalSpectrum` -- the 1-D azimuthally-averaged power spectrum of
  the FFT magnitude. Up-sampling in generators creates periodic spectral peaks
  (Durall et al., 2020; Frank et al., 2020); the high-frequency tail of this
  curve is one of the most transferable single cues.
* :class:`DCTStatistics` -- block-DCT coefficient statistics, the basis of
  frequency-aware detectors such as F3-Net (Qian et al., 2020).
* :class:`CoOccurrence` -- co-occurrence matrices of high-pass residuals, a
  steganalysis-style spatial cue (Nataraj et al., 2019).
* :class:`ColorStatistics` -- per-channel and cross-channel moments capturing
  the colour/illumination inconsistencies typical of blended faces.

``CombinedFeatures`` concatenates a chosen subset; this is the representation
used by the classical detectors in :mod:`dfbench.models`.
"""
from __future__ import annotations

from typing import List, Sequence

import cv2
import numpy as np

from ..utils import FEATURES


def _to_gray_float(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return g


class FeatureExtractor:
    name = "base"
    dim: int = 0

    def __call__(self, img: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def batch(self, images: np.ndarray) -> np.ndarray:
        return np.stack([self(im) for im in images], axis=0)


@FEATURES.register("spectrum")
class AzimuthalSpectrum(FeatureExtractor):
    name = "spectrum"

    def __init__(self, n_bins: int = 64) -> None:
        self.n_bins = n_bins
        self.dim = n_bins

    def __call__(self, img: np.ndarray) -> np.ndarray:
        g = _to_gray_float(img)
        f = np.fft.fftshift(np.fft.fft2(g))
        mag = np.log1p(np.abs(f))
        h, w = mag.shape
        cy, cx = h / 2.0, w / 2.0
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        r_max = r.max()
        bins = np.linspace(0, r_max, self.n_bins + 1)
        idx = np.clip(np.digitize(r.ravel(), bins) - 1, 0, self.n_bins - 1)
        prof = np.zeros(self.n_bins, dtype=np.float64)
        counts = np.zeros(self.n_bins, dtype=np.float64)
        np.add.at(prof, idx, mag.ravel())
        np.add.at(counts, idx, 1.0)
        prof = prof / np.maximum(counts, 1.0)
        # normalise to be illumination/scale invariant
        prof = (prof - prof.mean()) / (prof.std() + 1e-6)
        return prof.astype(np.float32)


@FEATURES.register("dct")
class DCTStatistics(FeatureExtractor):
    name = "dct"

    def __init__(self, block: int = 8) -> None:
        self.block = block
        # mean+std+skew-ish per frequency band -> 3 * (block*block) but we
        # summarise into low/mid/high bands * {mean,std,energy} = 9, plus the
        # global high-frequency ratio -> 10.
        self.dim = 10

    def __call__(self, img: np.ndarray) -> np.ndarray:
        g = _to_gray_float(img)
        b = self.block
        h, w = (g.shape[0] // b) * b, (g.shape[1] // b) * b
        g = g[:h, :w]
        coeffs = np.zeros((b, b), dtype=np.float64)
        sqcoeffs = np.zeros((b, b), dtype=np.float64)
        nblocks = 0
        for i in range(0, h, b):
            for j in range(0, w, b):
                d = cv2.dct(g[i:i + b, j:j + b])
                coeffs += np.abs(d)
                sqcoeffs += d * d
                nblocks += 1
        mean = coeffs / nblocks
        energy = sqcoeffs / nblocks
        # frequency band masks by Manhattan index
        u, v = np.mgrid[0:b, 0:b]
        band = u + v
        low = band <= 2
        mid = (band > 2) & (band <= 6)
        high = band > 6
        feats = []
        for m in (low, mid, high):
            feats += [mean[m].mean(), mean[m].std(), energy[m].mean()]
        hf_ratio = energy[high].sum() / (energy.sum() + 1e-9)
        feats.append(hf_ratio)
        return np.asarray(feats, dtype=np.float32)


@FEATURES.register("cooccurrence")
class CoOccurrence(FeatureExtractor):
    name = "cooccurrence"

    def __init__(self, levels: int = 16) -> None:
        self.levels = levels
        self.dim = levels  # diagonal + near-diagonal summary, see below -> levels
        self._dim_full = 2 * levels

    def __call__(self, img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.int16)
        # high-pass residual (SRM-like simple kernel)
        kernel = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32)
        res = cv2.filter2D(g.astype(np.float32), -1, kernel)
        res = np.clip(res, -8, 8) + 8  # 0..16
        res = (res / 16.0 * (self.levels - 1)).astype(np.int32)
        a = res[:, :-1].ravel()
        bb = res[:, 1:].ravel()
        com = np.zeros((self.levels, self.levels), dtype=np.float64)
        np.add.at(com, (a, bb), 1.0)
        com /= com.sum() + 1e-9
        # summarise: marginal distribution + diagonal concentration
        marg = com.sum(axis=1)
        return marg.astype(np.float32)


@FEATURES.register("color")
class ColorStatistics(FeatureExtractor):
    name = "color"
    dim = 12

    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = img.astype(np.float32) / 255.0
        feats: List[float] = []
        for c in range(3):
            ch = x[..., c]
            feats += [ch.mean(), ch.std()]
        # cross-channel correlations (illumination consistency)
        r, g, b = x[..., 0].ravel(), x[..., 1].ravel(), x[..., 2].ravel()
        for u, v in ((r, g), (g, b), (r, b)):
            feats.append(float(np.corrcoef(u, v)[0, 1]))
        # residual edge energy (blending seams)
        lap = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
        feats += [float(np.abs(lap).mean()), float(lap.std()),
                  float(np.percentile(np.abs(lap), 95))]
        return np.asarray(feats, dtype=np.float32)


class CombinedFeatures(FeatureExtractor):
    name = "combined"

    def __init__(self, parts: Sequence[str] = ("spectrum", "dct",
                                               "cooccurrence", "color")) -> None:
        self.extractors = [FEATURES.build(p) for p in parts]
        self.parts = list(parts)
        self.dim = sum(e.dim for e in self.extractors)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        return np.concatenate([e(img) for e in self.extractors], axis=0)


def build_features(parts: Sequence[str]) -> CombinedFeatures:
    return CombinedFeatures(parts=parts)
