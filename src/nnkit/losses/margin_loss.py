"""Margin losses for recognition heads: ArcFace and AdaFace, on cosines (``layers.CosineLinear``).

Both are softmax cross-entropy over ``scale * cos`` with the true class's
cosine made harder: ArcFace adds a fixed angle to it (Deng et al., CVPR
2019); AdaFace moves its margin with each sample's feature norm, a stand-in
for image quality, from ArcFace's angular margin on unclear images to a
larger additive one on clear images (Kim et al., CVPR 2022; its code MIT). Each returns the loss
(the mean over the batch) and its gradient w.r.t. the cosines.
"""

import math

import numpy as np

from ..activations.softmax import log_softmax
from ..base.backend import DTYPE, Array, to_numpy, xp

EPS = 1e-7  # cosines kept inside (-1, 1) for the arc cosine and its derivative


def _margin_ce(cos: Array, labels: Array, target: Array, d_target: Array,
               scale: float) -> tuple[Array, Array]:  # fmt: skip
    """Cross-entropy of ``scale * cos`` with the true class's cosine replaced by ``target``.

    ``d_target`` (B,): d target / d cos of the true class.
    """
    b, c = cos.shape
    is_true = xp.arange(c)[None, :] == labels[:, None]
    logits = scale * xp.where(is_true, target[:, None], cos)
    log_p = log_softmax(logits, axis=-1)
    loss = -(log_p * is_true).sum() / b
    d_logits = (xp.exp(log_p) - is_true.astype(log_p.dtype)) / b
    d_cos = scale * d_logits * xp.where(is_true, d_target[:, None], 1.0)

    return loss, d_cos.astype(DTYPE)


def _true_cos(cos: Array, labels: Array) -> Array:
    return xp.take_along_axis(cos, labels[:, None], axis=1)[:, 0]


def arcface_loss(cos: Array, labels: Array, scale: float = 64.0,
                 margin: float = 0.5) -> tuple[Array, Array]:  # fmt: skip
    """ArcFace: the true class's angle plus ``margin``, ``s cos(theta + m)``.

    cos (B, C), labels (B,) -> (loss, d_cos). Past ``theta = pi - m``, where
    ``cos(theta + m)`` turns back up, the target is ``cos(theta) - m
    sin(m)`` instead (InsightFace's own fallback), so a badly wrong sample
    still gets a gradient.
    """
    if not 0 <= margin < math.pi / 2:
        raise ValueError(f"margin: 0 up to pi/2, got {margin}")
    c_y = xp.clip(_true_cos(cos, labels), -1 + EPS, 1 - EPS)
    s_y = xp.sqrt(1 - c_y * c_y)
    cm, sm = math.cos(margin), math.sin(margin)
    inside = c_y > math.cos(math.pi - margin)
    target = xp.where(inside, c_y * cm - s_y * sm, c_y - margin * sm)
    # d cos(theta + m) / d cos(theta) = cos m + sin m cos(theta) / sin(theta)
    d_target = xp.where(inside, cm + sm * c_y / s_y, 1.0)

    return _margin_ce(cos, labels, target, d_target, scale)


class AdaFaceLoss:
    """AdaFace: a margin that grows with the feature norm (image quality), batch-normalised.

    For the true class: ``s * (cos(theta + g_angle) - g_add)``, with
    ``g_angle = -m * z`` and ``g_add = m * z + m``, where ``z = clip(h * (|f|
    - mu) / (sigma + eps), -1, 1)``: ``|f|`` the sample's feature norm
    (clipped to [0.001, 100], no gradient), ``mu`` and ``sigma`` the batch
    norms' running mean and standard deviation (moved by ``t_alpha`` each
    training call, starting at 20 and 100 as AdaFace's code). A low-quality
    sample (z = -1) gets ArcFace's angular margin ``m``; an average one (z =
    0) CosFace's additive ``m``; a high-quality one (z = 1) an additive ``2m``
    with its angle eased by ``m`` (the paper's Eq. 11 and Fig. 3). The target
    angle is kept in [eps, pi - eps] (AdaFace's code), where it has no
    gradient.

    Not a ``Module``: no parameters, but ``state`` / ``load_state`` keep the
    running statistics with a checkpoint.
    """

    def __init__(self, scale: float = 64.0, margin: float = 0.4, h: float = 0.333,
                 t_alpha: float = 0.01, eps: float = 1e-3) -> None:  # fmt: skip
        if not 0 <= margin < math.pi / 2:
            raise ValueError(f"margin: 0 up to pi/2, got {margin}")
        if not 0 < t_alpha <= 1:
            raise ValueError(f"t_alpha: above 0, at most 1, got {t_alpha}")
        self.scale, self.margin, self.h = scale, margin, h
        self.t_alpha, self.eps = t_alpha, eps
        self.batch_mean, self.batch_std = 20.0, 100.0

    def scaler(self, norms: Array) -> Array:
        """z for each sample, from the running statistics."""
        safe = xp.clip(norms, 0.001, 100.0)
        z = (safe - self.batch_mean) / (self.batch_std + self.eps) * self.h
        return xp.clip(z, -1.0, 1.0)

    def __call__(self, cos: Array, norms: Array, labels: Array,
                 update: bool = True) -> tuple[Array, Array]:  # fmt: skip
        """cos (B, C), norms (B,) (``CosineLinear.norms``), labels (B,) -> (loss, d_cos).

        ``update``: move the running statistics with this batch first (in
        training); off for evaluation and gradient checks.
        """
        if update:
            safe = np.clip(to_numpy(norms).astype(np.float64), 0.001, 100.0)
            std = float(safe.std(ddof=1)) if len(safe) > 1 else 0.0
            a = self.t_alpha
            self.batch_mean = float(safe.mean()) * a + (1 - a) * self.batch_mean
            self.batch_std = std * a + (1 - a) * self.batch_std
        z = self.scaler(norms)
        g_angle, g_add = -self.margin * z, self.margin * z + self.margin
        c_y = xp.clip(_true_cos(cos, labels), -1 + EPS, 1 - EPS)
        theta = xp.arccos(c_y)
        moved = theta + g_angle
        theta_m = xp.clip(moved, EPS, math.pi - EPS)
        target = xp.cos(theta_m) - g_add
        # d cos(theta_m) / d cos(theta) = sin(theta_m) / sin(theta), 0 where clipped
        free = (moved > EPS) & (moved < math.pi - EPS)
        d_target = xp.where(free, xp.sin(theta_m) / xp.sqrt(1 - c_y * c_y), 0.0)

        return _margin_ce(cos, labels, target, d_target, self.scale)

    def state(self) -> dict[str, float]:
        return {"batch_mean": self.batch_mean, "batch_std": self.batch_std}

    def load_state(self, state) -> None:
        self.batch_mean = float(state["batch_mean"])
        self.batch_std = float(state["batch_std"])
