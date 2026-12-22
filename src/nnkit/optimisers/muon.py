"""Muon: momentum with orthogonalised updates for weight matrices (Jordan, 2024)."""

from collections.abc import Callable, Sequence

import numpy as np

from ..base.backend import Array, asarray, materialize, to_numpy, xp
from ..base.module import Module
from ..base.param import Param

# quintic Newton-Schulz coefficients: push every singular value of X towards ~1 fast
NS_COEFFS = (3.4445, -4.7750, 2.0315)

# Polar Express (Amsel, Persson, Musco & Gower, arXiv 2505.16932, Appendix A;
# code MIT): a minimax-optimal odd quintic per step for singular values in
# [1e-3, 1], as printed there; later steps reuse the last (Newton-Schulz's own
# quintic, fixed point 1). Recomputed from the paper's algorithm to float64
# precision (rows 1-6 within 6e-15 relative, row 7 within 6e-12).
POLAR_EXPRESS_RAW = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)
# the paper's safety factor, p(x / 1.01), on all but the last: rounding can't
# push a singular value past the interval the next quintic was fitted to
POLAR_EXPRESS_COEFFS = tuple(
    (a / 1.01, b / 1.01**3, c / 1.01**5) for a, b, c in POLAR_EXPRESS_RAW[:-1]
) + (POLAR_EXPRESS_RAW[-1],)


def newton_schulz(
    g: Array, steps: int = 5, eps: float = 1e-7, polar_express: bool = False
) -> Array:
    """Approximately orthogonalise a matrix: U V^T of its SVD, using only matmuls.

    The result has g's singular vectors and all singular values near 1 (roughly
    0.7-1.2; exactness doesn't matter for the update). The iteration runs on the
    smaller Gram matrix, so tall matrices are transposed first.

    With ``polar_express``, Polar Express's per-step quintics
    (``POLAR_EXPRESS_COEFFS``, step t the t-th, the last repeated) in place of
    the fixed one, and the input divided by its Frobenius norm times 1.01, as
    the paper's code does: the same matmuls; after 5 steps, singular values
    above 1e-3 of the input's Frobenius norm end in about [0.84, 1.12], where
    the fixed quintic leaves them in about [0.47, 1.20]. Off, unchanged.
    """
    tall = g.shape[0] > g.shape[1]
    x = g.T if tall else g
    if polar_express:
        x = x / (xp.sqrt((x * x).sum()) * 1.01 + eps)
        last = len(POLAR_EXPRESS_COEFFS) - 1
        for t in range(steps):
            a, b, c = POLAR_EXPRESS_COEFFS[min(t, last)]
            gram = x @ x.T
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        return x.T if tall else x
    a, b, c = NS_COEFFS
    x = x / (xp.sqrt((x * x).sum()) + eps)  # Frobenius norm: all singular values <= 1
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if tall else x


def split_muon_params(
    model: Module, exclude: Sequence[Param] = ()
) -> tuple[list[Param], list[Param]]:
    """Split a model's parameters into (Muon, AdamW) groups.

    2-D matrices go to Muon, except those in ``exclude`` (pass the embedding
    table, an untied output head and MoE routers); everything else, including
    all 1-D parameters, goes to AdamW.
    """
    skip = {id(p) for p in exclude}
    muon, adamw = [], []
    for p in model.parameters():
        (muon if p.value.ndim == 2 and id(p) not in skip else adamw).append(p)

    return muon, adamw


def cautious(update: Array, value: Array) -> Array:
    """``value`` where ``update`` and ``value`` agree in sign (their product >= 0), else 0.

    Cautious Weight Decay's mask (Chen et al., arXiv 2510.12402, Algorithm 1:
    ``I(u ⊙ x >= 0) ⊙ x``): decay applied only where the step itself moves
    the weight towards zero, or where either is zero.
    """
    return value * (update * value >= 0).astype(value.dtype)


class Muon:
    """Momentum whose update is orthogonalised per weight matrix (Jordan, 2024; Liu et al., 2025).

        m = momentum * m + g
        u = g + momentum * m                (Nesterov; plain momentum uses u = m)
        value -= lr * (scale * newton_schulz(u) + weight_decay * value)

    Orthogonalising gives every direction of the update the same size, so
    directions the gradient rarely points along still learn. ``scale =
    0.2 * sqrt(max(rows, cols))`` matches the update RMS of AdamW (Liu et al.,
    2025), so AdamW's learning rate and weight decay carry over.

    With ``cautious_wd`` (Cautious Weight Decay, Chen et al., arXiv
    2510.12402, Muon+CWD): the decay only where the update and the weight
    agree in sign, ``weight_decay * (update * value >= 0) * value``, entry by
    entry, so it never pulls a weight against where the step moves it; the
    paper keeps the baseline's ``weight_decay``. Off, the update is unchanged.

    With ``polar_express``, ``newton_schulz`` runs Polar Express's per-step
    quintics (Amsel et al., arXiv 2505.16932) in place of the fixed one: the
    same ``ns_steps`` matmuls, the update closer to U V^T. Off, unchanged.

    Only for 2-D hidden weight matrices; embedding tables, the output head,
    routers and all 1-D parameters belong to AdamW (see ``split_muon_params``).
    No gradient clipping: the update's size doesn't depend on the gradient's.
    Same interface as ``AdamW``; ``schedule`` maps the 1-based step to the lr.
    """

    def __init__(
        self,
        params: list[Param],
        schedule: Callable[[int], float],
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        cautious_wd: bool = False,
        polar_express: bool = False,
    ) -> None:
        self.params = list(params)
        bad = [p.shape for p in self.params if p.value.ndim != 2]
        if bad:
            raise ValueError(f"Muon only takes 2-D weight matrices, got shapes {bad}")
        self.schedule = schedule
        self.momentum, self.nesterov = momentum, nesterov
        self.weight_decay, self.ns_steps = weight_decay, ns_steps
        self.cautious_wd, self.polar_express = cautious_wd, polar_express
        self.step_count = 0
        self.m = [xp.zeros_like(p.value) for p in self.params]
        self.scales = [0.2 * max(p.shape) ** 0.5 for p in self.params]
        self.last_lr = 0.0

    def step(self) -> Array:
        """Update every parameter; returns the global grad norm (for logging) as a 0-d array."""
        self.step_count += 1
        grad_norm = xp.sqrt(sum((p.grad * p.grad).sum() for p in self.params))
        lr = self.schedule(self.step_count)
        self.last_lr = lr
        for i, p in enumerate(self.params):
            self.m[i] = self.momentum * self.m[i] + p.grad
            u = p.grad + self.momentum * self.m[i] if self.nesterov else self.m[i]
            update = self.scales[i] * newton_schulz(
                u, self.ns_steps, polar_express=self.polar_express
            )
            decay = p.value
            if self.cautious_wd:
                decay = cautious(update, p.value)
            p.value = p.value - lr * (update + self.weight_decay * decay)

        materialize([p.value for p in self.params], self.m, grad_norm)

        return grad_norm

    def zero_grad(self) -> None:
        """Reset every parameter's gradient to zeros."""

        for p in self.params:
            p.grad = xp.zeros_like(p.value)

    def state(self) -> dict[str, int | np.ndarray]:
        """Step count and momentum buffers, as NumPy arrays keyed ``m0, m1, ...``."""
        out: dict[str, int | np.ndarray] = {"step_count": self.step_count}
        for i in range(len(self.params)):
            out[f"m{i}"] = to_numpy(self.m[i])

        return out

    def load_state(self, state) -> None:
        """Restore what ``state`` saved; the parameter list must match."""
        self.step_count = int(state["step_count"])
        for i, p in enumerate(self.params):
            self.m[i] = asarray(state[f"m{i}"], p.value.dtype)
