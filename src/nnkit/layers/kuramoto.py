"""Kuramoto oscillatory phase encoding (KoPE; Xiao et al., 2026): phases that synchronise across depth.

Each token carries, per attention head, ``P = d_k / 2`` phases stored as one
array ``r`` (..., d_k) = [cos(phi_1..P) | sin(phi_1..P)] in the "half"
layout of ``RoPE`` and ``RoPE2D``: dimension i of a head vector is rotated
with dimension i + P by phase i. ``RoPE2D.phases()`` gives the usual start,
the patch positions' angles.

- ``MultiHeadAttention.forward(..., phases=r)`` rotates queries and keys by
  ``r`` (so scores depend on phase differences, as with RoPE) and, unless
  ``phase_values=False``, values by the key token's phases and the attention
  output back by the query token's.
- ``KuramotoStep`` moves the phases between layers: one Euler step of the
  vector Kuramoto model, the coupling an attention-like softmax of the
  tokens. Its two projections live in a ``KuramotoCoupling`` that every
  layer's step shares.
- ``PhaseMix`` (optional) mixes each head's P phases with a learned P x P
  matrix, starting at the identity, before they rotate the attention.

Phases evolve only through the coupling (one natural frequency for all
oscillators, which only phase differences would see), so each layer is:

    z' = z + attn(norm(z), phases=mix(r));  z = z' + ffn(norm(z'))
    r  = pairs_normalised(r + gamma * tangent_r(J(z) r)),  J = softmax(h_q(z) h_k(z)^T / sqrt(d_k))
"""

import math

from ..activations.sigmoid import sigmoid
from ..activations.softmax import softmax, softmax_backward
from ..base.backend import Array, grad_enabled, uniform, xp
from ..base.module import Module
from ..base.param import Param

PAIR_EPS = 1e-12  # keeps a pair's norm away from 0 when normalising


def rotate_pairs(x: Array, r: Array) -> Array:
    """Rotate each (x_i, x_{i+P}) pair of the last axis by phase i of ``r`` = [cos | sin].

    ``r`` broadcasts against ``x``; [1, ..., 1 | 0, ..., 0] leaves x unchanged,
    and [cos | -sin] rotates back.
    """
    p = x.shape[-1] // 2
    x1, x2, c, s = x[..., :p], x[..., p:], r[..., :p], r[..., p:]

    return xp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def rotate_pairs_backward(dy: Array, x: Array, r: Array) -> tuple[Array, Array]:
    """Gradients of ``rotate_pairs(x, r)`` w.r.t. x and r (r's in the shape of ``dy``)."""
    p = x.shape[-1] // 2
    dy1, dy2 = dy[..., :p], dy[..., p:]
    x1, x2, c, s = x[..., :p], x[..., p:], r[..., :p], r[..., p:]
    dx = xp.concatenate([dy1 * c + dy2 * s, dy2 * c - dy1 * s], axis=-1)
    dr = xp.concatenate([dy1 * x1 + dy2 * x2, dy2 * x1 - dy1 * x2], axis=-1)

    return dx, dr


def inverse_phases(r: Array) -> Array:
    """[cos | sin] -> [cos | -sin]: the opposite rotation."""
    p = r.shape[-1] // 2
    return xp.concatenate([r[..., :p], -r[..., p:]], axis=-1)


def pair_dot(a: Array, b: Array) -> Array:
    """Per-pair dot product of two [cos | sin]-layout arrays, repeated on both halves."""
    p = a.shape[-1] // 2
    dot = a[..., :p] * b[..., :p] + a[..., p:] * b[..., p:]

    return xp.concatenate([dot, dot], axis=-1)


def normalize_pairs(u: Array) -> tuple[Array, Array]:
    """Scale each (u_i, u_{i+P}) pair to unit length; returns (unit, norms on both halves)."""
    p = u.shape[-1] // 2
    norm = xp.sqrt(u[..., :p] ** 2 + u[..., p:] ** 2 + PAIR_EPS)
    norm = xp.concatenate([norm, norm], axis=-1)

    return u / norm, norm


def normalize_pairs_backward(d_unit: Array, unit: Array, norm: Array) -> Array:
    """Backward of ``normalize_pairs``: (d - unit * (unit . d)) / |u|, per pair."""
    return (d_unit - unit * pair_dot(unit, d_unit)) / norm


def _split_heads(x: Array, n_heads: int) -> Array:
    """(batch, T, n_heads * d_k) -> (batch, n_heads, T, d_k)."""
    b, t, d = x.shape
    return x.reshape(b, t, n_heads, d // n_heads).transpose(0, 2, 1, 3)


def _merge_heads(x: Array) -> Array:
    """(batch, n_heads, T, d_k) -> (batch, T, n_heads * d_k)."""
    b, h, t, d_k = x.shape
    return x.transpose(0, 2, 1, 3).reshape(b, t, h * d_k)


class KuramotoCoupling(Module):
    """The parameters every ``KuramotoStep`` shares: h_q, h_k (d_model x d_model) and the step size.

    The coupling's scores are per head, like attention's, with no value or
    output projection. ``gamma`` is the Euler step; with ``learn_gamma`` it is
    ``softplus(g)``, g a parameter starting where softplus gives ``gamma``.
    Has no forward of its own: pass it to one ``KuramotoStep`` per layer.
    """

    def __init__(
        self, d_model: int, n_heads: int, gamma: float = 0.05, learn_gamma: bool = True
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(
                f"d_model={d_model} must be divisible by n_heads={n_heads}"
            )
        if gamma <= 0:
            raise ValueError(f"gamma={gamma} must be > 0")
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        if self.d_k % 2:
            raise ValueError(f"d_k={self.d_k} must be even: phases come in pairs")
        limit = math.sqrt(6.0 / (2 * d_model))  # Glorot, as Linear
        self.w_q = Param(uniform(-limit, limit, (d_model, d_model)))
        self.w_k = Param(uniform(-limit, limit, (d_model, d_model)))
        self.register_params(self.w_q, self.w_k)
        self.gamma_value = gamma
        self.g = (
            Param(xp.full((1,), math.log(math.expm1(gamma)))) if learn_gamma else None
        )
        if self.g is not None:
            self.register_params(self.g)

    def gamma(self) -> Array | float:
        """The step size now: softplus(g) if learnt, else the fixed value."""
        if self.g is None:
            return self.gamma_value
        g = self.g.value
        return xp.maximum(g, 0.0) + xp.log1p(xp.exp(-xp.abs(g)))  # stable softplus


class KuramotoStep(Module):
    """One layer's phase update, using a shared ``KuramotoCoupling``.

    forward(z (batch, T, d_model), r (batch, n_heads, T, d_k)) -> the next r:
    ``J = softmax(h_q(z) h_k(z)^T / sqrt(d_k))`` per head (each token's
    couplings sum to 1), then ``r + gamma * (m - (r . m) r)`` with ``m = J r``
    (the pull towards the coupled tokens' phases, along each phase's circle),
    each pair scaled back to unit length. Pass ``z`` already normalised.
    backward(d_r_next) -> (d_z, d_r). One instance per layer, since each keeps
    its own cache; the shared parameters' gradients add up.
    """

    def __init__(self, coupling: KuramotoCoupling) -> None:
        super().__init__()
        self.coupling = coupling
        self.register_modules(coupling)
        self._cache = None

    def forward(self, z: Array, r: Array) -> Array:
        c = self.coupling
        if r.shape[-1] != c.d_k or r.shape[1] != c.n_heads:
            raise ValueError(f"phases {r.shape} need (batch, {c.n_heads}, T, {c.d_k})")
        hq = _split_heads(z @ c.w_q.value, c.n_heads)
        hk = _split_heads(z @ c.w_k.value, c.n_heads)
        coupling = softmax((hq @ xp.swapaxes(hk, -1, -2)) / math.sqrt(c.d_k), axis=-1)
        m = coupling @ r
        dot = pair_dot(r, m)
        tangent = m - dot * r
        gamma = c.gamma()
        unit, norm = normalize_pairs(r + gamma * tangent)
        self._cache = (
            (z, hq, hk, coupling, r, m, dot, tangent, gamma, unit, norm)
            if grad_enabled()
            else None
        )

        return unit

    def backward(self, d_next: Array) -> tuple[Array, Array]:
        if self._cache is None:
            raise RuntimeError("backward() called before forward()")
        z, hq, hk, coupling, r, m, dot, tangent, gamma, unit, norm = self._cache
        c = self.coupling

        d_u = normalize_pairs_backward(d_next, unit, norm)
        if c.g is not None:
            # softplus' = sigmoid
            c.g.grad += (d_u * tangent).sum() * sigmoid(c.g.value)
        d_t = gamma * d_u
        rdt = pair_dot(r, d_t)
        d_m = d_t - rdt * r
        d_r = d_u - rdt * m - dot * d_t  # direct path, then through the tangent

        d_coupling = d_m @ xp.swapaxes(r, -1, -2)
        d_r = d_r + xp.swapaxes(coupling, -1, -2) @ d_m
        d_scores = softmax_backward(coupling, d_coupling) / math.sqrt(c.d_k)
        d_hq = _merge_heads(d_scores @ hk)
        d_hk = _merge_heads(xp.swapaxes(d_scores, -1, -2) @ hq)
        d_model = z.shape[-1]
        flat = z.reshape(-1, d_model)
        c.w_q.grad += flat.T @ d_hq.reshape(-1, d_model)
        c.w_k.grad += flat.T @ d_hk.reshape(-1, d_model)
        d_z = d_hq @ c.w_q.value.T + d_hk @ c.w_k.value.T

        return d_z, d_r


class PhaseMix(Module):
    """Per head, mix the P phases with a learned P x P matrix M (starting at the identity).

    forward(r (batch, n_heads, T, 2P)) -> pairs_normalised([M cos | M sin]), the
    phases that rotate one layer's attention; the state ``r`` itself evolves
    unmixed (KoPE's "mixture of phases"). backward(d_mixed) -> d_r.
    """

    def __init__(self, n_heads: int, n_pairs: int) -> None:
        super().__init__()
        self.mix = Param(
            xp.broadcast_to(xp.eye(n_pairs), (n_heads, n_pairs, n_pairs)) + 0.0
        )
        self.register_params(self.mix)
        self._cache = None

    def forward(self, r: Array) -> Array:
        mt = xp.swapaxes(self.mix.value, -1, -2)  # (heads, P, P): row-vector form
        p = r.shape[-1] // 2
        mixed = xp.concatenate([r[..., :p] @ mt, r[..., p:] @ mt], axis=-1)
        unit, norm = normalize_pairs(mixed)
        self._cache = (r, unit, norm) if grad_enabled() else None

        return unit

    def backward(self, d_unit: Array) -> Array:
        if self._cache is None:
            raise RuntimeError("backward() called before forward()")
        r, unit, norm = self._cache
        d_mixed = normalize_pairs_backward(d_unit, unit, norm)
        p = r.shape[-1] // 2
        d_c, d_s, c, s = d_mixed[..., :p], d_mixed[..., p:], r[..., :p], r[..., p:]
        grad = xp.swapaxes(d_c, -1, -2) @ c + xp.swapaxes(d_s, -1, -2) @ s
        # (heads, P, P), summed over the batch
        self.mix.grad += grad.sum(axis=0)
        m = self.mix.value

        return xp.concatenate([d_c @ m, d_s @ m], axis=-1)
