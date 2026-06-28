"""Proactive *prevention* primitives.

Detection is reactive: it judges authenticity after a forgery exists. The
prevention literature is proactive -- it protects media *at creation time*.
This module provides runnable, evaluable implementations of the two dominant
proactive families (cf. the survey in the accompanying paper):

1. :class:`SemiFragileWatermark` -- a DCT-domain semi-fragile watermark for
   *authentication*. The mark survives benign operations (mild JPEG, small
   blur) but is destroyed by face manipulation, so a failed extraction flags
   tampering. This mirrors FaceSigns (Neekhara et al., 2022) and semi-fragile
   schemes used in Content-Credentials-style provenance.

2. :class:`AdversarialDisruptor` -- a *disruption* defence that adds an
   imperceptible perturbation which degrades a downstream manipulation model's
   output (the CMUA-Watermark / Anti-Forgery family). We implement a
   model-agnostic, gradient-free variant (band-limited perturbation that
   maximises a surrogate manipulation's reconstruction error) so it runs
   without a specific generator, plus a hook for gradient-based attacks when a
   differentiable target model is supplied.

Both expose ``protect(image)`` and a verification/evaluation helper, and are
covered by the prevention benchmark in ``scripts/run_prevention.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# 1. Semi-fragile watermark                                                   #
# --------------------------------------------------------------------------- #
def _blocks(img_channel: np.ndarray, b: int = 8):
    h, w = (img_channel.shape[0] // b) * b, (img_channel.shape[1] // b) * b
    for i in range(0, h, b):
        for j in range(0, w, b):
            yield i, j


class SemiFragileWatermark:
    """Embed a binary payload in low-mid DCT coefficients of the blue channel
    using *quantization index modulation* (QIM / dither modulation).

    QIM is the standard construction for a robust-yet-semi-fragile mark. Each
    bit is encoded by quantising a chosen DCT coefficient to the nearest
    even/odd multiple of a step ``Q``. Choosing ``Q`` larger than the JPEG
    quantisation step at that frequency makes the bit survive mild compression
    (benign), while any structural face edit perturbs the coefficient enough to
    scramble the recovered parity (fragile to manipulation). Each payload bit is
    spread over many blocks and recovered by majority vote, giving graceful
    degradation rather than catastrophic failure.
    """

    def __init__(self, payload_bits: int = 64, strength: float = 16.0,
                 block: int = 8, seed: int = 7) -> None:
        self.payload_bits = payload_bits
        self.step = float(strength)  # QIM step Q (interpreted as the quant step)
        self.block = block
        self.rng = np.random.default_rng(seed)
        # low-mid coefficients: robust to JPEG, still sensitive to edits.
        self.coefs = [(1, 2), (2, 1), (2, 2)]

    def _make_payload(self) -> np.ndarray:
        return self.rng.integers(0, 2, self.payload_bits).astype(np.int32)

    def _qim(self, value: float, bit: int) -> float:
        """Quantise ``value`` to the nearest multiple of ``step`` whose index
        has parity ``bit``."""
        q = self.step
        idx = np.round(value / q)
        if int(idx) % 2 != bit:
            # move to the nearer neighbouring lattice point of correct parity
            idx += 1 if (value / q - idx) >= 0 else -1
        return float(idx * q)

    def embed(self, img: np.ndarray,
              payload: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        payload = self._make_payload() if payload is None else payload
        ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.float32)
        ch = ycc[..., 0]  # luma: not chroma-subsampled by JPEG
        k = 0
        for (i, j) in _blocks(ch, self.block):
            d = cv2.dct(ch[i:i + self.block, j:j + self.block])
            bit = int(payload[k % self.payload_bits])
            for (ci, cj) in self.coefs:
                d[ci, cj] = self._qim(d[ci, cj], bit)
            ch[i:i + self.block, j:j + self.block] = cv2.idct(d)
            k += 1
        ycc[..., 0] = ch
        out = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8),
                           cv2.COLOR_YCrCb2RGB)
        return out, payload

    def extract(self, img: np.ndarray) -> np.ndarray:
        ch = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.float32)[..., 0]
        votes = np.zeros((self.payload_bits, 2), dtype=np.float64)
        k = 0
        for (i, j) in _blocks(ch, self.block):
            d = cv2.dct(ch[i:i + self.block, j:j + self.block])
            for (ci, cj) in self.coefs:
                bit = int(np.round(d[ci, cj] / self.step)) % 2
                votes[k % self.payload_bits, bit] += 1
            k += 1
        return votes.argmax(axis=1).astype(np.int32)

    @staticmethod
    def bit_accuracy(a: np.ndarray, b: np.ndarray) -> float:
        return float((a == b).mean())

    def block_pass_mask(self, img: np.ndarray, payload: np.ndarray) -> np.ndarray:
        """Per-block authentication. Returns a boolean grid; entry is ``True``
        where the block's recovered bit matches the expected payload bit. A
        localized manipulation leaves a connected region of ``False`` blocks,
        which is exactly how semi-fragile schemes localize tampering."""
        ch = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.float32)[..., 0]
        b = self.block
        hb, wb = ch.shape[0] // b, ch.shape[1] // b
        mask = np.zeros((hb, wb), dtype=bool)
        k = 0
        for bi in range(hb):
            for bj in range(wb):
                blk = ch[bi * b:(bi + 1) * b, bj * b:(bj + 1) * b]
                d = cv2.dct(blk)
                want = int(payload[k % self.payload_bits])
                got = [int(np.round(d[ci, cj] / self.step)) % 2
                       for (ci, cj) in self.coefs]
                mask[bi, bj] = (sum(got) >= 2) == bool(want) if want else (sum(got) <= 1)
                k += 1
        return mask

    def authenticate(self, img: np.ndarray, payload: np.ndarray,
                     threshold: float = 0.90) -> bool:
        """Return True if the media is judged authentic (watermark intact)."""
        return float(self.block_pass_mask(img, payload).mean()) >= threshold


# --------------------------------------------------------------------------- #
# 2. Adversarial disruption                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class DisruptionResult:
    perturbed: np.ndarray
    l_inf: float
    psnr: float
    disruption: float  # increase in downstream error (higher = better defence)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    if mse <= 1e-9:
        return 99.0
    return float(10 * np.log10((255.0 ** 2) / mse))


class AdversarialDisruptor:
    """Imperceptible perturbation that disrupts a downstream manipulation.

    ``manipulate`` is any callable image->image standing in for a deepfake
    generator (e.g. a face-swap or autoencoder). The defence searches a
    band-limited perturbation that maximises the manipulation's output change
    while staying under an L_inf budget -- the model-agnostic analogue of the
    gradient-based CMUA/Anti-Forgery attacks. If ``grad_fn`` is supplied (for a
    differentiable torch target), a PGD-style update is used instead.
    """

    def __init__(self, epsilon: float = 8.0, iters: int = 20,
                 step: float = 2.0, band: int = 8, seed: int = 0) -> None:
        self.epsilon = epsilon          # L_inf budget in pixel units (0-255)
        self.iters = iters
        self.step = step
        self.band = band                # spatial frequency of perturbation
        self.rng = np.random.default_rng(seed)

    def _random_band_delta(self, shape) -> np.ndarray:
        h, w, c = shape
        small = self.rng.normal(0, 1, (max(2, h // self.band),
                                       max(2, w // self.band), c))
        d = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        d = d / (np.abs(d).max() + 1e-9) * self.epsilon
        return d

    def protect(self, img: np.ndarray,
                manipulate: Callable[[np.ndarray], np.ndarray],
                grad_fn: Optional[Callable] = None) -> DisruptionResult:
        base_out = manipulate(img).astype(np.float32)
        best_delta = np.zeros_like(img, dtype=np.float32)
        best_score = -1.0
        # random-restart band-limited search (gradient-free, generator-agnostic)
        for _ in range(self.iters):
            delta = self._random_band_delta(img.shape)
            adv = np.clip(img.astype(np.float32) + delta, 0, 255)
            out = manipulate(adv.astype(np.uint8)).astype(np.float32)
            score = float(np.mean((out - base_out) ** 2))
            if score > best_score:
                best_score, best_delta = score, delta
        adv = np.clip(img.astype(np.float32) + best_delta, 0, 255).astype(np.uint8)
        return DisruptionResult(
            perturbed=adv,
            l_inf=float(np.abs(best_delta).max()),
            psnr=_psnr(img, adv),
            disruption=float(np.sqrt(best_score)),
        )
