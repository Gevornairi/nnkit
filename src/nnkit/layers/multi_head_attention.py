"""Multi-head scaled dot-product attention with optional RoPE, grouped-query
attention, QK-Norm, NoPE temperature scaling, and differential attention."""

import math

from ..activations.sigmoid import sigmoid, sigmoid_backward
from ..activations.softmax import softmax, softmax_backward
from ..base.backend import Array, grad_enabled, xp
from ..base.kv_cache import KVCache
from ..base.module import Module
from ..base.param import Param
from .dropout import Dropout
from .kuramoto import inverse_phases, rotate_pairs, rotate_pairs_backward
from .linear import Linear
from .rms_norm import RMSNorm
from .rope import RoPE
from .rope_2d import RoPE2D

NEG_INF = -1e9  # score given to masked positions; exp() of it underflows to 0


def diff_lambda_init(layer: int) -> float:
    """Differential attention's depth-dependent lambda_init for 0-indexed ``layer``."""
    return 0.8 - 0.6 * math.exp(-0.3 * layer)


class MultiHeadAttention(Module):
    """``softmax(Q K^T / sqrt(d_k) + mask) V`` over ``n_heads`` heads, then an output projection.

    Used both as self-attention (``query_in is kv_in``) and as cross-attention
    (queries from the decoder, keys/values from the encoder memory).

    With ``n_kv_heads < n_heads`` it is grouped-query attention: only
    ``n_kv_heads`` key/value heads are projected, and each serves
    ``n_rep = n_heads // n_kv_heads`` query heads (``n_kv_heads = 1`` is
    multi-query attention; Ainslie et al., 2023).

    If ``rope`` is given (``RoPE``, or ``RoPE2D`` for image patches), queries
    and keys are rotated by position after the head split; pass it for
    self-attention only.

    With ``bias=True`` the query, value and output projections get biases, as
    in ViTs and DINOv3. The key projection never does, as DINOv3 masks it:
    without QK-norm, a key bias only adds the same ``q . b_k`` to every score
    in a query's row, which softmax cancels.

    If ``qk_norm`` is True, queries and keys are RMS-normalised per head:
    without a gain and after RoPE by default (Llama 4), or with a learned gain
    shared across heads and before RoPE if ``qk_norm_gain`` is True (Qwen3,
    OLMo 2, Gemma 3). A per-dimension gain applied after RoPE would scale the
    two dimensions of a rotated pair differently and make scores depend on
    absolute position, so the placement follows the flag.

    If ``attn_scale_alpha`` is non-zero, the query at position ``t``
    is scaled by ``1 + attn_scale_alpha * log(1 + floor((t + 1) / attn_scale_floor))``,
    Llama 4's temperature scaling for its NoPE layers, so ``rope`` must be None.

    With ``diff_attn`` it is differential attention (Ye et al., 2025): each
    head's query and key are split into two sub-heads of size ``d_k / 2``
    (RoPE and QK-Norm act on each, so pass ``RoPE(d_k // 2)``), giving two
    softmax maps A1 and A2. The head attends with ``A1 - lambda * A2``; its
    output goes through a shared RMSNorm and is scaled by ``1 - lambda_init``.
    Unlike the paper, lambda is a free per-head parameter initialised to
    ``lambda_init`` rather than ``exp(lq1.lk1) - exp(lq2.lk2) + lambda_init``;
    use ``diff_lambda_init(layer)`` for the paper's depth-dependent value.

    With ``gate="elementwise"`` (or ``"headwise"``) each head's output is
    multiplied by ``sigmoid(query_in @ W_g)`` before the output projection
    (gated attention, Qiu et al., 2025; Qwen3-Next): one gate per output
    dimension, or one per head. A head can then shrink its output to ~0
    instead of parking attention on a sink token.

    With a ``KVCache`` (self-attention only), ``forward`` decodes incrementally:
    see ``KVCache``. The mask then covers the cached keys too,
    (..., T_q, cache.length + T_q). A cached forward is inference-only and
    cannot be followed by ``backward``. Run decoding under ``no_grad``, as
    ``sample_batch`` does, or every layer keeps the activations of the last step.

    With ``phases`` given to ``forward`` (KoPE, see ``nnkit.layers.kuramoto``;
    off by default), queries and keys are rotated by each token's own phases
    in place of RoPE, so ``rope`` must be None, and with ``phase_values``
    (the default) values are rotated by the key token's phases and the
    attention output rotated back by the query token's before the gate and
    the output projection. Self-attention only, without a KV cache,
    differential attention or grouped-query heads; run ``backward_phases``
    after such a forward, which also returns the phases' gradient.

    Shapes: query_in (batch, T_q, d_model), kv_in (batch, T_k, d_model),
    mask broadcastable to (batch, n_heads, T_q, T_k) -> (batch, T_q, d_model);
    phases (batch, n_heads, T, d_k).
    """

    call_outputs = ("max_score",)  # compile_fn hands the monitor's value back

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        rope: RoPE | RoPE2D | None = None,
        n_kv_heads: int | None = None,
        qk_norm: bool = False,
        qk_norm_gain: bool = False,
        attn_scale_alpha: float = 0.0,
        attn_scale_floor: int | None = None,
        diff_attn: bool = False,
        lambda_init: float = 0.8,
        gate: str = "none",
        bias: bool = False,
        phase_values: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(
                f"d_model={d_model} must be divisible by n_heads={n_heads}"
            )

        n_kv_heads = n_kv_heads or n_heads
        if n_heads % n_kv_heads:
            raise ValueError(
                f"n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}"
            )
        if qk_norm_gain and not qk_norm:
            raise ValueError("qk_norm_gain requires qk_norm=True")
        if attn_scale_alpha and (attn_scale_floor is None or attn_scale_floor <= 0):
            raise ValueError(
                "attn_scale_floor must be > 0 when attn_scale_alpha is set"
            )
        if attn_scale_alpha and rope is not None:
            raise ValueError("attn_scale_alpha is for NoPE layers; pass rope=None")
        if gate not in ("none", "elementwise", "headwise"):
            raise ValueError(
                f"gate={gate!r} must be 'none', 'elementwise' or 'headwise'"
            )
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads  # query heads per key/value head
        self.d_k = d_model // n_heads
        if diff_attn and self.d_k % 2:
            raise ValueError(f"d_k={self.d_k} must be even for diff_attn")
        # size of the query/key vectors whose dot products form the scores
        self.d_qk = self.d_k // 2 if diff_attn else self.d_k
        if rope is not None and 2 * rope.half != self.d_qk:
            raise ValueError(
                f"rope is built for d_k={2 * rope.half}, needs {self.d_qk}"
            )
        self.scale = 1.0 / math.sqrt(self.d_qk)
        self.w_q = Linear(d_model, d_model, bias)
        self.w_k = Linear(d_model, n_kv_heads * self.d_k)
        self.w_v = Linear(d_model, n_kv_heads * self.d_k, bias)
        self.w_o = Linear(d_model, d_model, bias)
        self.attn_dropout = Dropout(dropout)
        self.register_modules(self.w_q, self.w_k, self.w_v, self.w_o, self.attn_dropout)
        self.rope = rope
        self.qk_norm = qk_norm
        self.qk_norm_before_rope = qk_norm_gain
        if qk_norm:
            self.q_norm = RMSNorm(self.d_qk, gain=qk_norm_gain)
            self.k_norm = RMSNorm(self.d_qk, gain=qk_norm_gain)
            self.register_modules(self.q_norm, self.k_norm)
        self.attn_scale_alpha = attn_scale_alpha
        self.attn_scale_floor = attn_scale_floor
        self.diff_attn = diff_attn
        self.lambda_init = lambda_init
        if diff_attn:
            self.diff_lambda = Param(xp.full((n_heads,), lambda_init))
            self.sub_norm = RMSNorm(self.d_k)
            self.register_params(self.diff_lambda)
            self.register_modules(self.sub_norm)
        self.gate = gate
        if gate != "none":
            # gate logits from the query input: one per output dimension, or one per head
            self.w_g = Linear(d_model, d_model if gate == "elementwise" else n_heads)
            self.register_modules(self.w_g)
        # attention probabilities of the last forward, (batch, n_heads, T_q, T_k), for plotting;
        # None after a forward under no_grad, so inference holds no attention matrices
        self.attn_weights: Array | None = None
        # largest unmasked score per head in the last forward, (n_heads,), for monitoring
        # the logit growth that QK-Norm (or QK-clip) guards against
        self.max_score: Array | None = None

        self.phase_values = phase_values
        self._cache = None
        self._gate_cache: tuple[Array, Array] | None = None
        # with phases: (phases, q and k before rotation, v before rotation, context before rotating back)
        self._phase_cache: (
            tuple[Array, Array, Array, Array | None, Array | None] | None
        ) = None

    def _split_heads(self, x: Array, n_heads: int) -> Array:
        """(batch, T, n_heads * d_k) -> (batch, n_heads, T, d_k)."""
        b, t, _ = x.shape
        return x.reshape(b, t, n_heads, self.d_k).transpose(0, 2, 1, 3)

    def _merge_heads(self, x: Array) -> Array:
        """(batch, n_heads, T, d_k) -> (batch, T, n_heads * d_k)."""
        b, h, t, d_k = x.shape
        return x.transpose(0, 2, 1, 3).reshape(b, t, h * d_k)

    def _split_halves(self, x: Array) -> Array:
        """Differential attention sub-heads: (batch, h, T, d_k) -> (batch, h, 2, T, d_k / 2)."""
        b, h, t, _ = x.shape
        return x.reshape(b, h, t, 2, self.d_qk).transpose(0, 1, 3, 2, 4)

    def _merge_halves(self, x: Array) -> Array:
        """(batch, h, 2, T, d_k / 2) -> (batch, h, T, d_k)."""
        b, h, _, t, _ = x.shape
        return x.transpose(0, 1, 3, 2, 4).reshape(b, h, t, self.d_k)

    def _repeat_kv(self, x: Array) -> Array:
        """(batch, n_kv_heads, ...) -> (batch, n_heads, ...); query head j uses kv head j // n_rep."""
        return x if self.n_rep == 1 else xp.repeat(x, self.n_rep, axis=1)

    def _sum_kv_grads(self, dx: Array) -> Array:
        """Backward of ``_repeat_kv``: sum the gradients of each kv head's copies."""
        if self.n_rep == 1:
            return dx
        b, _, *rest = dx.shape
        return dx.reshape(b, self.n_kv_heads, self.n_rep, *rest).sum(axis=2)

    def _temp_scale(self, q: Array, offset: int = 0) -> Array:
        """Position-dependent query scale (T_q, 1): 1 + alpha * log(1 + floor((t + 1) / floor_len)).

        Positions start at ``offset`` (nonzero when decoding with a KV cache).
        """
        t = xp.arange(offset, offset + q.shape[-2], dtype=q.dtype)[:, None]
        steps = xp.floor((t + 1.0) / self.attn_scale_floor)
        return 1.0 + self.attn_scale_alpha * xp.log(1.0 + steps)

    def _gate_heads(self, z: Array) -> Array:
        """Gate logits (batch, T, d_model or n_heads) -> (batch, n_heads, T, d_k or 1)."""
        if self.gate == "elementwise":
            return self._split_heads(z, self.n_heads)
        return z.transpose(0, 2, 1)[..., None]

    def _merge_gate(self, dz: Array) -> Array:
        """Backward of ``_gate_heads``."""
        if self.gate == "elementwise":
            return self._merge_heads(dz)
        return dz[..., 0].transpose(0, 2, 1)

    def forward(
        self,
        query_in: Array,
        kv_in: Array,
        mask: Array | None = None,
        kv_cache: KVCache | None = None,
        phases: Array | None = None,
    ) -> Array:
        offset = 0 if kv_cache is None else kv_cache.length
        if phases is not None:
            self._check_phases(query_in, kv_in, kv_cache, phases)
        q = self._split_heads(self.w_q.forward(query_in), self.n_heads)
        k = self._split_heads(self.w_k.forward(kv_in), self.n_kv_heads)
        v = self._split_heads(self.w_v.forward(kv_in), self.n_kv_heads)
        v_unrotated = None
        if phases is not None and self.phase_values:
            v_unrotated, v = v, rotate_pairs(v, phases)

        if self.diff_attn:
            q, k = self._split_halves(q), self._split_halves(k)
            if mask is not None:
                mask = xp.expand_dims(mask, -3)  # broadcast over the two sub-heads

        if self.qk_norm and self.qk_norm_before_rope:
            q = self.q_norm.forward(q)
            k = self.k_norm.forward(k)

        if self.rope is not None:
            q = self.rope.forward(q, offset)
            k = self.rope.forward(k, offset)

        qk_unrotated = None
        if phases is not None:
            qk_unrotated = (q, k)
            q, k = rotate_pairs(q, phases), rotate_pairs(k, phases)

        if self.qk_norm and not self.qk_norm_before_rope:
            q = self.q_norm.forward(q)
            k = self.k_norm.forward(k)

        if self.attn_scale_alpha:
            q = q * self._temp_scale(q, offset)

        if kv_cache is not None:
            k, v = kv_cache.append(k, v)

        k, v = self._repeat_kv(k), self._repeat_kv(v)

        scores = (q @ xp.swapaxes(k, -1, -2)) * self.scale
        if mask is not None:
            scores = xp.where(mask, scores, NEG_INF)
        self.max_score = scores.max(axis=tuple(i for i in range(scores.ndim) if i != 1))
        probs = softmax(scores, axis=-1)  # (batch, n_heads, [2,] T_q, T_k)

        if self.diff_attn:
            attn = (
                probs[:, :, 0] - self.diff_lambda.value[:, None, None] * probs[:, :, 1]
            )
        else:
            attn = probs

        keep = grad_enabled() and kv_cache is None

        attn_dropped = self.attn_dropout.forward(attn)
        context = attn_dropped @ v
        if self.diff_attn:
            context = self.sub_norm.forward(context) * (1.0 - self.lambda_init)

        context_rotated = None
        if phases is not None and self.phase_values:
            context_rotated, context = (
                context,
                rotate_pairs(context, inverse_phases(phases)),
            )

        if self.gate != "none":
            g = sigmoid(self._gate_heads(self.w_g.forward(query_in)))
            self._gate_cache = (context, g) if keep else None
            context = context * g

        out = self.w_o.forward(self._merge_heads(context))
        self.attn_weights = attn if grad_enabled() else None
        # q and k are cached after RoPE / QK-Norm / temp scaling: d_scores is w.r.t. the final q and k
        # (a decoding forward saves nothing, so a backward after it fails loudly)
        self._cache = (q, k, v, probs, attn_dropped, mask) if keep else None

        self._phase_cache = (
            (phases, *qk_unrotated, v_unrotated, context_rotated)
            if keep and phases is not None and qk_unrotated is not None
            else None
        )

        return out

    def _check_phases(
        self, query_in: Array, kv_in: Array, kv_cache: KVCache | None, phases: Array
    ) -> None:
        if self.rope is not None:
            raise ValueError("phases replace RoPE: build the attention with rope=None")
        if kv_cache is not None or self.diff_attn or self.n_rep != 1:
            raise ValueError(
                "phases need self-attention without a KV cache, "
                "differential attention or grouped-query heads"
            )
        b, t = query_in.shape[0], query_in.shape[1]
        if kv_in.shape[1] != t:
            raise ValueError(
                "phases are for self-attention: query_in and kv_in differ in length"
            )
        if tuple(phases.shape) != (b, self.n_heads, t, self.d_k):
            raise ValueError(
                f"phases {tuple(phases.shape)}, need {(b, self.n_heads, t, self.d_k)}"
            )

    def backward(self, d_out: Array) -> tuple[Array, Array]:
        """Returns (d_query_in, d_kv_in).

        For self-attention the caller adds the two, since both inputs are the
        same tensor; for cross-attention d_kv_in is the gradient w.r.t. the
        encoder memory. After a forward with phases use ``backward_phases``.
        """
        if self._phase_cache is not None:
            raise RuntimeError(
                "forward() had phases: call backward_phases() for their gradient"
            )
        d_query_in, d_kv_in, _ = self._backward(d_out)
        return d_query_in, d_kv_in

    def backward_phases(self, d_out: Array) -> tuple[Array, Array, Array]:
        """Returns (d_query_in, d_kv_in, d_phases) after a forward with phases."""
        if self._cache is not None and self._phase_cache is None:
            raise RuntimeError("forward() had no phases: call backward()")
        d_query_in, d_kv_in, d_phases = self._backward(d_out)
        # set whenever a forward with phases cached anything
        assert d_phases is not None
        return d_query_in, d_kv_in, d_phases

    def _backward(self, d_out: Array) -> tuple[Array, Array, Array | None]:
        """(d_query_in, d_kv_in, d_phases), d_phases None without phases."""
        if self._cache is None:
            raise RuntimeError("backward() called before forward()")

        q, k, v, probs, attn_dropped, mask = self._cache

        phased = self._phase_cache
        d_phases = None

        d_context = self._split_heads(self.w_o.backward(d_out), self.n_heads)

        # the gate is computed from query_in, so its gradient is added to d_query_in below
        d_query_from_gate: Array | None = None
        if self.gate != "none":
            if self._gate_cache is None:
                raise RuntimeError("backward() called before forward()")
            ungated, g = self._gate_cache
            d_g = d_context * ungated
            if self.gate == "headwise":
                d_g = d_g.sum(axis=-1, keepdims=True)
            d_query_from_gate = self.w_g.backward(
                self._merge_gate(sigmoid_backward(g, d_g))
            )
            d_context = d_context * g

        if phased is not None and phased[4] is not None:
            phases, context_rotated = phased[0], phased[4]
            d_context, d_inverse = rotate_pairs_backward(
                d_context, context_rotated, inverse_phases(phases)
            )
            d_phases = inverse_phases(d_inverse)  # d/d(sin) flips sign with the phase

        if self.diff_attn:
            d_context = self.sub_norm.backward(d_context * (1.0 - self.lambda_init))
        d_attn_dropped = d_context @ xp.swapaxes(v, -1, -2)
        d_v = xp.swapaxes(attn_dropped, -1, -2) @ d_context

        d_attn = self.attn_dropout.backward(d_attn_dropped)
        if self.diff_attn:
            # attn = A1 - lambda * A2
            self.diff_lambda.grad += -(d_attn * probs[:, :, 1]).sum(axis=(0, 2, 3))
            lam = self.diff_lambda.value[:, None, None]
            d_probs = xp.stack([d_attn, -lam * d_attn], axis=2)
        else:
            d_probs = d_attn

        d_scores = softmax_backward(probs, d_probs, axis=-1)
        if mask is not None:
            d_scores = xp.where(mask, d_scores, 0.0)
        d_scores = d_scores * self.scale

        d_q = d_scores @ k
        d_k = xp.swapaxes(d_scores, -1, -2) @ q
        d_k, d_v = self._sum_kv_grads(d_k), self._sum_kv_grads(d_v)

        if self.attn_scale_alpha:
            d_q = d_q * self._temp_scale(d_q)

        if self.qk_norm and not self.qk_norm_before_rope:
            d_q = self.q_norm.backward(d_q)
            d_k = self.k_norm.backward(d_k)

        if self.rope is not None:
            d_q = self.rope.backward(d_q)
            d_k = self.rope.backward(d_k)

        if phased is not None:
            phases, q_unrotated, k_unrotated, v_unrotated, _ = phased
            d_q, d_from_q = rotate_pairs_backward(d_q, q_unrotated, phases)
            d_k, d_from_k = rotate_pairs_backward(d_k, k_unrotated, phases)
            d_from_qk = d_from_q + d_from_k
            d_phases = d_from_qk if d_phases is None else d_phases + d_from_qk
            if v_unrotated is not None:
                d_v, d_from_v = rotate_pairs_backward(d_v, v_unrotated, phases)
                d_phases = d_phases + d_from_v

        if self.qk_norm and self.qk_norm_before_rope:
            d_q = self.q_norm.backward(d_q)
            d_k = self.k_norm.backward(d_k)

        if self.diff_attn:
            d_q, d_k = self._merge_halves(d_q), self._merge_halves(d_k)

        d_query_in = self.w_q.backward(self._merge_heads(d_q))

        if d_query_from_gate is not None:
            d_query_in = d_query_in + d_query_from_gate

        d_kv_from_k = self.w_k.backward(self._merge_heads(d_k))
        d_kv_from_v = self.w_v.backward(self._merge_heads(d_v))

        return d_query_in, d_kv_from_k + d_kv_from_v, d_phases
