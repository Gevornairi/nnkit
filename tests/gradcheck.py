"""Gradient check for nnkit layers and losses (finite differences in float64 & MLX autodiff)."""

import numpy as np

from nnkit.activations import GELU, sigmoid, softcap, softcap_backward
from nnkit.base import (
    BACKEND,
    Module,
    Param,
    asarray,
    decoder_mask,
    normal,
    padding_mask,
    seed,
    to_numpy,
    top_k_indices,
    xp,
)
from nnkit.layers import (
    BatchNorm,
    Conv2d,
    DecoderLayer,
    Embedding,
    EncoderLayer,
    GELUFeedForward,
    L2Norm,
    LayerNorm,
    LayerScale,
    Linear,
    MoEFeedForward,
    MultiHeadAttention,
    PatchEmbedding,
    RMSNorm,
    RoPE,
    RoPE2D,
    SwiGLUFeedForward,
    TiedProjection,
)
from nnkit.losses import (
    GRPOLoss,
    LabelSmoothingLoss,
    gram_loss,
    group_advantages,
    koleo_loss,
    random_directions,
    sigreg_loss,
    soft_cross_entropy,
    token_logp,
    view_invariance_loss,
    z_loss,
)
from nnkit.training import sinkhorn_knopp

PAD, BOS, VOCAB_SIZE = 0, 1, 7
SRC = [[3, 4, 5, 6], [5, 3, 0, 0]]
TGT_IN = [[BOS, 6, 5, 4, 3], [BOS, 3, 5, 0, 0]]
TGT_OUT = [[6, 5, 4, 3, 2], [3, 5, 2, 0, 0]]


def reference_grads(params: list[Param], loss_of_model) -> list[np.ndarray]:
    """Gradients of ``loss_of_model()`` w.r.t. ``params``: MLX autodiff, or central differences
    on NumPy and CuPy."""
    if BACKEND == "mlx":

        def loss_of_values(values):
            for p, v in zip(params, values):
                p.value = v
            return loss_of_model()

        return [to_numpy(g) for g in xp.grad(loss_of_values)([p.value for p in params])]

    reference = []
    for p in params:
        num = np.zeros(p.shape)
        for ix in np.ndindex(*p.shape):
            old = p.value[ix].item()  # a copy: on CuPy, p.value[ix] is a view
            p.value[ix] = old + 1e-6
            loss_plus = loss_of_model().item()
            p.value[ix] = old - 1e-6
            loss_minus = loss_of_model().item()
            p.value[ix] = old
            num[ix] = (loss_plus - loss_minus) / 2e-6
        reference.append(num)
    return reference


def relative_error(params: list[Param], reference: list[np.ndarray]) -> float:
    """Largest gap between the hand-written and reference gradients, relative to the largest gradient."""
    scale = max(np.abs(r).max() for r in reference)
    errors = [np.abs(to_numpy(p.grad) - r).max() for p, r in zip(params, reference)]
    return float(max(errors)) / scale


def check(
    n_heads: int = 2, n_kv_heads: int | None = None, qk_norm: bool = False
) -> float:
    """Verify hand-written backward passes for all core layers against reference gradients."""
    seed(0)
    d_model, d_ff, max_len = 8, 16, 16
    embed = Embedding(VOCAB_SIZE, d_model)
    rope = RoPE(d_model // n_heads, max_len)
    enc_layer = EncoderLayer(d_model, n_heads, d_ff, 0.0, rope, n_kv_heads, qk_norm)
    enc_norm = RMSNorm(d_model)
    dec_layer = DecoderLayer(d_model, n_heads, d_ff, 0.0, rope, n_kv_heads, qk_norm)
    dec_norm = RMSNorm(d_model)
    proj = Linear(d_model, VOCAB_SIZE)
    loss_fn = LabelSmoothingLoss(VOCAB_SIZE, PAD, 0.1)

    modules = [embed, enc_layer, enc_norm, dec_layer, dec_norm, proj]
    params = [p for m in modules for p in m.parameters()]
    src, tgt_in, tgt_out = asarray(SRC), asarray(TGT_IN), asarray(TGT_OUT)
    s_mask = padding_mask(src, PAD)
    t_mask = decoder_mask(tgt_in, PAD)

    def forward_logits():
        mem = enc_norm.forward(enc_layer.forward(embed.forward(src), s_mask))
        dec = dec_norm.forward(
            dec_layer.forward(embed.forward(tgt_in), mem, s_mask, t_mask)
        )
        return proj.forward(dec)

    def loss_of_model():
        return loss_fn(forward_logits(), tgt_out)[0]

    for m in modules:
        m.zero_grad()
    _, d_logits = loss_fn(forward_logits(), tgt_out)
    d_dec = dec_norm.backward(proj.backward(d_logits))
    d_tgt_emb, d_mem = dec_layer.backward(d_dec)
    embed.backward(d_tgt_emb, tgt_in)
    d_src_emb = enc_layer.backward(enc_norm.backward(d_mem))
    embed.backward(d_src_emb, src)

    return relative_error(params, reference_grads(params, loss_of_model))


def check_attention(
    n_heads: int, n_kv_heads: int | None = None, **attn_kwargs
) -> float:
    """Masked self-attention on its own, for options the encoder/decoder layers don't expose.

    The input is a ``Param`` too, so ``d_query_in + d_kv_in`` is checked as well.
    Uses RoPE unless temperature scaling (a NoPE-only option) is on. 1-D params
    (gains, biases, lambda) are jittered so a gain of exactly 1 can't hide a bug.
    """
    seed(0)
    d_model, max_len = 16, 16
    d_qk = d_model // n_heads // (2 if attn_kwargs.get("diff_attn") else 1)
    rope = None if attn_kwargs.get("attn_scale_alpha") else RoPE(d_qk, max_len)
    attn = MultiHeadAttention(d_model, n_heads, 0.0, rope, n_kv_heads, **attn_kwargs)
    for p in attn.parameters():
        if p.value.ndim == 1:
            p.value = p.value + normal(0.3, p.shape)
    tgt_in = asarray(TGT_IN)
    mask = decoder_mask(tgt_in, PAD)
    x = Param(normal(1.0, (*tgt_in.shape, d_model)))
    weights = normal(1.0, (*tgt_in.shape, d_model))  # loss = sum(out * weights)
    params = [x, *attn.parameters()]

    def loss_of_model():
        return (attn.forward(x.value, x.value, mask) * weights).sum()

    attn.zero_grad()
    x.grad = xp.zeros_like(x.value)
    attn.forward(x.value, x.value, mask)
    d_q, d_kv = attn.backward(weights)
    x.grad = d_q + d_kv

    return relative_error(params, reference_grads(params, loss_of_model))


# one-input layers that check_layer accepts (Module itself declares no forward/backward)
OneInputLayer = (
    L2Norm
    | RMSNorm
    | LayerNorm
    | BatchNorm
    | LayerScale
    | GELU
    | Linear
    | GELUFeedForward
)


def check_layer(layer: OneInputLayer, d_out: int = 8) -> float:
    """A one-input layer on (2, 3, 8) on its own, input gradient included."""
    seed(0)
    x = Param(normal(1.0, (2, 3, 8)))
    weights = normal(1.0, (2, 3, d_out))
    params = [x, *layer.parameters()]
    for p in layer.parameters():
        p.value = p.value + normal(0.3, p.shape)

    def loss_of_model():
        return (layer.forward(x.value) * weights).sum()

    layer.zero_grad()
    layer.forward(x.value)
    x.grad = layer.backward(weights)

    return relative_error(params, reference_grads(params, loss_of_model))


def check_batch_norm(affine: bool, training: bool) -> float:
    """BatchNorm on (2, 3, 8): the six rows' statistics in training mode, random running
    statistics in eval mode."""
    seed(1)
    layer = BatchNorm(8, affine=affine)
    layer.running_mean.value = normal(0.5, (8,))
    layer.running_var.value = xp.exp(normal(0.5, (8,)))
    layer.train(training)
    return check_layer(layer)


def check_relative_position(**attn_kwargs) -> float:
    """RoPE's promise through the whole attention: scores depend only on n - m.

    Not a gradient check: a norm gain applied after RoPE has correct gradients
    but leaks absolute position. The input repeats with period P, so queries and
    keys at (m, n) and (m + P, n + P) are the same vectors; their log-attention
    over keys of the same period must agree up to a per-row constant. Norm gains
    are randomised, since a gain of all ones hides a misplaced norm.
    """
    seed(0)
    d_model, n_heads, period = 16, 4, 4
    rope = RoPE(d_model // n_heads, 2 * period)
    attn = MultiHeadAttention(d_model, n_heads, 0.0, rope, **attn_kwargs)
    for p in attn.parameters():
        if p.value.ndim == 1:
            p.value = p.value + normal(0.3, p.shape)
    x = normal(1.0, (1, period, d_model))
    x = xp.concatenate([x, x], axis=1)
    attn.forward(x, x)

    log_p = np.log(to_numpy(attn.attn_weights))
    first = log_p[..., :period, :period]
    second = log_p[..., period:, period:]
    gap = (first - first.mean(-1, keepdims=True)) - (
        second - second.mean(-1, keepdims=True)
    )
    return float(np.abs(gap).max())


def check_moe(
    top_k: int,
    normalize_gates: bool,
    dispatch: str = "sparse",
    dead_expert: bool = False,
    gate_input: bool = False,
) -> float:
    """MoE feed-forward with a non-zero bias that changes which experts are chosen.

    Finite differences must not flip a top-k choice, so the test asserts a
    margin between the k-th and (k+1)-th biased scores. With ``dead_expert``
    the last expert is never chosen, which the sparse path must skip cleanly.
    ``gate_input`` applies the gate to the expert's input (Llama 4) instead of its output.
    """
    seed(0)
    d_model, n_experts = 8, 4
    moe = MoEFeedForward(
        d_model,
        n_experts,
        8,
        top_k,
        normalize_gates,
        dropout=0.0,
        dispatch=dispatch,
        gate_input=gate_input,
    )
    bias = normal(0.3, (n_experts,))
    if dead_expert:
        bias = bias + xp.array([0.0] * (n_experts - 1) + [-10.0])
    moe.expert_bias.value = bias
    x = Param(normal(1.0, (2, 5, d_model)))
    weights = normal(1.0, (2, 5, d_model))  # loss = sum(out * weights)
    params = [x, *moe.parameters()]

    s = sigmoid(moe.router.forward(x.value.reshape(-1, d_model)))
    biased = s + moe.expert_bias.value
    ranked = np.sort(to_numpy(biased), axis=-1)[:, ::-1]
    if top_k < n_experts:
        assert (ranked[:, top_k - 1] - ranked[:, top_k]).min() > 1e-4, "top-k tie"
    plain = np.sort(to_numpy(top_k_indices(s, top_k)), axis=-1)
    with_bias = np.sort(to_numpy(top_k_indices(biased, top_k)), axis=-1)
    assert (plain != with_bias).any(), "bias should change some choices"

    def loss_of_model():
        return (moe.forward(x.value) * weights).sum()

    moe.zero_grad()
    moe.forward(x.value)
    x.grad = moe.backward(weights)
    if dead_expert:
        dead = moe.experts[-1].parameters()
        assert all(not np.any(to_numpy(p.grad)) for p in dead), "dead expert got grad"

    return relative_error(params, reference_grads(params, loss_of_model))


def check_moe_dispatch(
    top_k: int, normalize_gates: bool, gate_input: bool = False
) -> float:
    """Sparse dispatch must match the dense reference: outputs, dx and every param grad.

    Returns the largest difference relative to the largest value of each array.
    On the MLX GPU this is ~1e-3, not ~1e-7: its batched matmul carries ~1e-3
    relative error while a one-row matmul is exact to float32, and an expert
    that receives a single token takes the one-row path. A dispatch bug (wrong
    token or gate) shows up as O(1).
    """
    results = []
    for dispatch in ("dense", "sparse"):
        seed(0)
        moe = MoEFeedForward(
            8,
            4,
            8,
            top_k,
            normalize_gates,
            dropout=0.0,
            dispatch=dispatch,
            gate_input=gate_input,
        )
        moe.expert_bias.value = normal(0.3, (4,))
        x, weights = normal(1.0, (2, 5, 8)), normal(1.0, (2, 5, 8))
        y = moe.forward(x)
        dx = moe.backward(weights)
        results.append([y, dx, *(p.grad for p in moe.parameters())])
    errors = []
    for a, b in zip(*results):
        a, b = to_numpy(a), to_numpy(b)
        scale = max(float(np.abs(a).max()), 1e-12)  # unused experts have all-zero grads
        errors.append(float(np.abs(a - b).max()) / scale)
    return max(errors)


def check_moe_gating_differs() -> None:
    """Input and output gating must give different outputs for the same weights, so the
    flag cannot be silently ignored; with every gate 1 they must agree exactly."""
    outputs = []
    for gate_input in (False, True):
        seed(0)
        moe = MoEFeedForward(8, 4, 8, 1, dropout=0.0, gate_input=gate_input)
        x = normal(1.0, (2, 5, 8))
        outputs.append(to_numpy(moe.forward(x)))
    assert np.abs(outputs[0] - outputs[1]).max() > 1e-3, "gate_input had no effect"

    for gate_input in (False, True):  # top-1 with gates forced to 1: both are expert(x)
        seed(0)
        moe = MoEFeedForward(8, 4, 8, 1, dropout=0.0, gate_input=gate_input)
        moe.router.weight.value = moe.router.weight.value * 0.0 + 1e3  # sigmoid -> 1
        x = normal(1.0, (2, 5, 8))
        outputs.append(to_numpy(moe.forward(x)))
    np.testing.assert_allclose(outputs[2], outputs[3], rtol=1e-5, atol=1e-6)


def check_softcap(cap: float = 5.0) -> float:
    """Soft-capping with inputs up to ~3x the cap, so the saturated region is covered."""
    seed(0)
    x = Param(normal(cap, (4, 16)))
    weights = normal(1.0, (4, 16))  # loss = sum(out * weights)
    saturated = np.abs(to_numpy(x.value)) > 2 * cap
    assert saturated.any(), "test inputs should reach the saturated region"

    def loss_of_model():
        return (softcap(x.value, cap) * weights).sum()

    x.grad = softcap_backward(softcap(x.value, cap), weights, cap)

    return relative_error([x], reference_grads([x], loss_of_model))


def check_z_loss() -> float:
    """z-loss on logits large enough that log Z is far from 0, with one PAD target ignored.

    Also checks the reason it exists: shifting every logit by a constant leaves
    cross-entropy unchanged but changes the z-loss.
    """
    seed(0)
    logits = Param(normal(3.0, (2, 4, VOCAB_SIZE)))
    targets = asarray([[3, 4, 5, PAD], [2, 6, 1, 3]])

    def loss_of_model():
        return z_loss(logits.value, targets, PAD, coef=0.1)[0]

    logits.grad = z_loss(logits.value, targets, PAD, coef=0.1)[1]
    pad_rows = to_numpy(logits.grad)[0, 3]
    assert not np.any(pad_rows), "PAD position got gradient"

    ce = LabelSmoothingLoss(VOCAB_SIZE, PAD, 0.0)
    shifted = logits.value + 5.0
    assert (
        abs(float(ce(logits.value, targets)[0]) - float(ce(shifted, targets)[0])) < 1e-4
    )
    assert (
        abs(
            float(z_loss(shifted, targets, PAD)[0])
            - float(z_loss(logits.value, targets, PAD)[0])
        )
        > 1e-4
    )

    return relative_error([logits], reference_grads([logits], loss_of_model))


def check_grpo_loss(beta: float) -> float:
    """GRPO loss on three completions with prompt and padding positions masked.

    Also checks that with one completion, advantage 1 and no KL it is plain
    cross-entropy, and that advantages are normalised within each group.
    """
    seed(0)
    logits = Param(normal(1.0, (3, 5, VOCAB_SIZE)))
    # PAD at prompt positions (start) and padding (end): neither gets gradient
    targets = asarray([[PAD, 3, 4, 5, 2], [PAD, PAD, 6, 2, PAD], [PAD, 5, 2, PAD, PAD]])
    advantages = asarray([1.2, -0.5, 0.3])
    ref_logp = token_logp(logits.value + normal(0.5, logits.shape), targets)
    loss_fn = GRPOLoss(PAD, beta)

    def loss_of_model():
        return loss_fn(logits.value, targets, advantages, ref_logp)[0]

    logits.grad = loss_fn(logits.value, targets, advantages, ref_logp)[1]
    assert not np.any(to_numpy(logits.grad)[0, 0]), "prompt position got gradient"
    assert not np.any(to_numpy(logits.grad)[1, 4]), "PAD position got gradient"

    ce = LabelSmoothingLoss(VOCAB_SIZE, PAD, 0.0)
    ce_grad = to_numpy(ce(logits.value[:1], targets[:1])[1])
    pg_grad = to_numpy(GRPOLoss(PAD)(logits.value[:1], targets[:1], asarray([1.0]))[1])
    assert np.abs(ce_grad - pg_grad).max() < 1e-6, "A=1, beta=0 is not cross-entropy"

    adv = to_numpy(group_advantages(asarray([1.0, 0.0, 0.0, 1.0, 2.0, 2.0]), 2))
    assert np.allclose(adv, [1, -1, -1, 1, 0, 0], atol=1e-3), adv

    return relative_error([logits], reference_grads([logits], loss_of_model))


def check_embedding(scale: bool) -> float:
    """Embedding lookup with and without the sqrt(d_model) scale; ids repeat on purpose,
    so gradients of a token used twice must accumulate."""
    seed(0)
    vocab, d_model = 6, 8
    emb = Embedding(vocab, d_model, scale=scale)
    ids = asarray([[1, 3, 3, 0], [2, 3, 1, 1]])
    weights = normal(1.0, (2, 4, d_model))  # loss = sum(out * weights)
    factor = d_model**0.5 if scale else 1.0
    rows = to_numpy(emb.weight.value)[to_numpy(ids)]
    np.testing.assert_allclose(to_numpy(emb.forward(ids)), rows * factor, rtol=1e-6)

    def loss_of_model():
        return (emb.forward(ids) * weights).sum()

    emb.zero_grad()
    emb.backward(weights, ids)

    return relative_error([emb.weight], reference_grads([emb.weight], loss_of_model))


def check_tied_projection(shared: bool) -> float:
    """TiedProjection on its own (``shared=False``: table and input gradients), or after the
    lookup of the same Embedding (``shared=True``): the table is used at both ends, so the
    lookup's and the projection's gradients must add up in its one ``grad``.

    Runs two backward passes without zeroing, like gradient accumulation over two
    micro-batches, and compares with twice the reference: a backward that overwrites
    ``grad`` instead of adding to it would otherwise go unnoticed, because the projection's
    backward runs first, while ``grad`` is still zero."""
    seed(0)
    vocab, d_model = 6, 8
    emb = Embedding(vocab, d_model, scale=False)
    head = TiedProjection(emb)
    ids = asarray([[1, 3, 3, 0], [2, 3, 1, 1]])
    x = Param(normal(1.0, (2, 4, d_model)))
    weights = normal(1.0, (2, 4, vocab))  # loss = sum(logits * weights)
    params = [emb.weight] if shared else [x, emb.weight]

    def logits():
        return head.forward(emb.forward(ids) if shared else x.value)

    def loss_of_model():
        return (logits() * weights).sum()

    head.zero_grad()
    x.grad = xp.zeros_like(x.value)
    for _ in range(2):  # two accumulated micro-batches
        logits()
        dx = head.backward(weights)
        if shared:
            emb.backward(dx, ids)
        else:
            x.grad = x.grad + dx
    reference = [2 * r for r in reference_grads(params, loss_of_model)]

    return relative_error(params, reference)


def check_tied_registration() -> None:
    """A model holding both the Embedding and its TiedProjection lists the table once."""

    class Model(Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = Embedding(6, 8)
            self.head = TiedProjection(self.embed)
            self.register_modules(self.embed, self.head)

    model = Model()
    params = model.parameters()
    assert len(params) == 1 and params[0] is model.embed.weight, len(params)
    assert model.head.parameters()[0] is model.embed.weight


def check_patch_embedding() -> float:
    """Patch embedding of a non-square image, image gradient included."""
    seed(0)
    patch = PatchEmbedding(patch_size=2, channels=3, d_model=8)
    bias = patch.proj.bias
    assert bias is not None
    bias.value = normal(0.3, bias.shape)
    image = Param(normal(1.0, (2, 4, 6, 3)))
    weights = normal(1.0, (2, 6, 8))  # 2 x 3 patches
    params = [image, *patch.parameters()]

    def loss_of_model():
        return (patch.forward(image.value) * weights).sum()

    patch.zero_grad()
    patch.forward(image.value)
    image.grad = patch.backward(weights)

    return relative_error(params, reference_grads(params, loss_of_model))


def check_conv2d(
    kernel: int, stride: int, padding: int | None, size: tuple[int, int]
) -> float:
    """Conv2d on a non-square image whose sides don't all fit the stride, image gradient included."""
    seed(0)
    conv = Conv2d(3, 5, kernel, stride, padding)
    bias = conv.proj.bias
    assert bias is not None
    bias.value = normal(0.3, bias.shape)
    image = Param(normal(1.0, (2, *size, 3)))
    ho, wo = conv.out_size(*size)
    weights = normal(1.0, (2, ho, wo, 5))
    params = [image, *conv.parameters()]

    def loss_of_model():
        return (conv.forward(image.value) * weights).sum()

    conv.zero_grad()
    conv.forward(image.value)
    image.grad = conv.backward(weights)

    return relative_error(params, reference_grads(params, loss_of_model))


def check_vit_block(norm: str, ffn: str, **attn_kwargs) -> float:
    """A pre-norm ViT block as ommata builds it, from image to output, every gradient checked.

        tokens = [prefix (CLS + registers); PatchEmbedding(image)]
        h = tokens + LayerScale(attn(norm1(tokens)))    attention with RoPE2D
        y = h + LayerScale(ffn(norm2(h)))

    RoPE2D gets a non-trivial box (scale, shift), and LayerScale / norm gains
    are jittered, so a gain of exactly 1 (or 1e-5) can't hide a bug.
    """
    seed(0)
    d_model, n_heads, n_prefix, h, w = 16, 2, 2, 2, 3
    norm_cls = {"layernorm": LayerNorm, "rmsnorm": RMSNorm}[norm]
    patch = PatchEmbedding(patch_size=2, channels=3, d_model=d_model)
    rope = RoPE2D(d_model // n_heads // (2 if attn_kwargs.get("diff_attn") else 1))
    rope.set_grid(h, w, n_prefix, scale=(1.3, 0.7), shift=(0.1, -0.2))
    attn = MultiHeadAttention(d_model, n_heads, 0.0, rope, **attn_kwargs)
    norm1, norm2 = norm_cls(d_model), norm_cls(d_model)
    if ffn == "gelu":
        mlp = GELUFeedForward(d_model, 4 * d_model)
    else:
        mlp = SwiGLUFeedForward(d_model, 3 * d_model, 0.0)
    ls1, ls2 = LayerScale(d_model), LayerScale(d_model)
    modules = [patch, attn, norm1, norm2, mlp, ls1, ls2]
    for m in modules:
        for p in m.parameters():
            if p.value.ndim == 1:
                p.value = p.value + normal(0.3, p.shape)
    image = Param(normal(1.0, (2, 2 * h, 2 * w, 3)))
    prefix = Param(normal(1.0, (1, n_prefix, d_model)))
    weights = normal(1.0, (2, n_prefix + h * w, d_model))
    params = [image, prefix, *(p for m in modules for p in m.parameters())]

    def forward():
        patches = patch.forward(image.value)
        prefixes = xp.broadcast_to(prefix.value, (2, n_prefix, d_model))
        x = xp.concatenate([prefixes, patches], axis=1)
        a = norm1.forward(x)
        x = x + ls1.forward(attn.forward(a, a))
        return x + ls2.forward(mlp.forward(norm2.forward(x)))

    def loss_of_model():
        return (forward() * weights).sum()

    for m in modules:
        m.zero_grad()
    forward()
    d_x = weights + norm2.backward(mlp.backward(ls2.backward(weights)))
    d_q, d_kv = attn.backward(ls1.backward(d_x))
    d_x = d_x + norm1.backward(d_q + d_kv)
    prefix.grad = d_x[:, :n_prefix].sum(axis=0, keepdims=True)
    image.grad = patch.backward(d_x[:, n_prefix:])

    return relative_error(params, reference_grads(params, loss_of_model))


def check_soft_cross_entropy(weighted: bool) -> float:
    """DINO/iBOT loss against Sinkhorn-Knopp targets, with per-row weights for iBOT.

    Also checks that it equals hard-label cross-entropy for one-hot targets.
    """
    seed(0)
    logits = Param(normal(2.0, (2, 3, VOCAB_SIZE)))
    targets = sinkhorn_knopp(normal(2.0, (6, VOCAB_SIZE)), 0.5).reshape(2, 3, -1)
    weights = asarray([[0.5, 0.25, 0.25], [0.2, 0.3, 0.1]]) if weighted else None

    def loss_of_model():
        return soft_cross_entropy(logits.value, targets, 0.1, weights)[0]

    logits.grad = soft_cross_entropy(logits.value, targets, 0.1, weights)[1]

    labels = asarray([[3, 4, 5], [2, 6, 1]])
    one_hot = (xp.arange(VOCAB_SIZE) == labels[..., None]).astype(logits.value.dtype)
    ce = LabelSmoothingLoss(VOCAB_SIZE, PAD, 0.0)
    soft = soft_cross_entropy(logits.value, one_hot)
    hard = ce(logits.value, labels)
    assert abs(float(soft[0]) - float(hard[0])) < 1e-5, "one-hot != cross-entropy"
    assert np.abs(to_numpy(soft[1]) - to_numpy(hard[1])).max() < 1e-6

    return relative_error([logits], reference_grads([logits], loss_of_model))


def check_koleo() -> float:
    """KoLeo over two groups of 5 features (the nearest neighbour is searched per group)."""
    seed(0)
    x = Param(normal(1.0, (2, 5, 4)))

    def loss_of_model():
        return koleo_loss(x.value)[0]

    x.grad = koleo_loss(x.value)[1]

    return relative_error([x], reference_grads([x], loss_of_model))


def check_gram(remove_neg: bool) -> float:
    """Gram anchoring on 2 images x 5 patches; the reference gets no gradient.

    Also checks it is 0 for a reference whose features are the student's rescaled
    (cosine similarities don't change), so only similarities are anchored.
    """
    seed(0)
    x = Param(normal(1.0, (2, 5, 4)))
    reference = normal(1.0, (2, 5, 4))

    def loss_of_model():
        return gram_loss(x.value, reference, remove_neg)[0]

    x.grad = gram_loss(x.value, reference, remove_neg)[1]
    assert float(gram_loss(x.value, 3.0 * x.value, remove_neg)[0]) < 1e-10

    return relative_error([x], reference_grads([x], loss_of_model))


def check_sigreg() -> float:
    """SIGReg on 2 views x 6 samples x 4 features, with 5 fixed random slices."""
    seed(0)
    z = Param(normal(1.0, (2, 6, 4)))
    a = random_directions(4, 5)

    def loss_of_model():
        return sigreg_loss(z.value, directions=a)[0]

    z.grad = sigreg_loss(z.value, directions=a)[1]

    return relative_error([z], reference_grads([z], loss_of_model))


def check_sigreg_groups() -> float:
    """SIGReg with 3 groups (each on its own 5 slices) on 2 views x 6 samples x 4 features."""
    seed(0)
    z = Param(normal(1.0, (2, 6, 4)))
    a = xp.stack([random_directions(4, 5) for _ in range(3)])

    def loss_of_model():
        return sigreg_loss(z.value, directions=a, groups=3)[0]

    z.grad = sigreg_loss(z.value, directions=a, groups=3)[1]

    return relative_error([z], reference_grads([z], loss_of_model))


def check_view_invariance(n_global: int | None) -> float:
    """LeJEPA's prediction term on 4 views; with 2 global views the center's gradient counts."""
    seed(0)
    z = Param(normal(1.0, (4, 3, 5)))

    def loss_of_model():
        return view_invariance_loss(z.value, n_global)[0]

    z.grad = view_invariance_loss(z.value, n_global)[1]

    return relative_error([z], reference_grads([z], loss_of_model))


def main() -> int:
    tol = 1e-4 if BACKEND == "mlx" else 1e-7
    ok = True

    def report(label: str, err: float, tol: float = tol) -> None:
        nonlocal ok
        ok &= err < tol
        status = "ok" if err < tol else "FAIL"
        print(f"[nnkit/{BACKEND}] {label}: max err {err:.2e} (tol {tol:.0e})  {status}")

    for h, g, qk in [(2, None, False), (4, 2, False), (4, 1, False), (4, 2, True)]:
        report(f"model heads={h} kv_heads={g or h} qk_norm={qk}", check(h, g, qk))

    nope_scale = {"attn_scale_alpha": 0.5, "attn_scale_floor": 2}
    for h, g, kwargs in [
        (4, 2, {"bias": True}),
        (4, 2, {"qk_norm": True}),
        (4, 2, {"qk_norm": True, "qk_norm_gain": True}),
        (4, 2, {"diff_attn": True}),
        (4, 1, {"diff_attn": True, "qk_norm": True}),
        (4, 1, {"diff_attn": True, "qk_norm": True, "qk_norm_gain": True}),
        (4, 2, nope_scale),
        (2, None, {"diff_attn": True, "qk_norm": True, **nope_scale}),
    ]:
        opts = " ".join(f"{k}={v}" for k, v in kwargs.items())
        report(
            f"attention heads={h} kv_heads={g or h} {opts}",
            check_attention(h, g, **kwargs),
        )

    for label, norm in [
        ("L2Norm", L2Norm()),
        ("RMSNorm", RMSNorm(8)),
        ("RMSNorm gain=False", RMSNorm(8, gain=False)),
    ]:
        report(f"norm {label}", check_layer(norm))

    for label, layer, d_out in [
        ("LayerNorm", LayerNorm(8), 8),
        ("LayerScale", LayerScale(8), 8),
        ("GELU", GELU(), 8),
        ("Linear bias=True", Linear(8, 5, bias=True), 5),
        ("GELUFeedForward", GELUFeedForward(8, 32), 8),
    ]:
        report(f"layer {label}", check_layer(layer, d_out))
    for affine in (True, False):
        for training in (True, False):
            report(
                f"layer BatchNorm affine={affine} {'train' if training else 'eval'}",
                check_batch_norm(affine, training),
            )
    report("patch embedding", check_patch_embedding())
    for k, st, pad, size in [
        (3, 1, None, (5, 6)),
        (3, 2, 1, (7, 8)),
        (3, 2, 0, (6, 9)),
        (2, 2, 0, (4, 6)),
        (1, 1, None, (3, 4)),
        (5, 3, 2, (8, 7)),
    ]:
        report(f"conv2d kernel={k} stride={st} padding={pad} image={size}",
               check_conv2d(k, st, pad, size))  # fmt: skip
    # a whole block sums many float32 terms into d_image; ~1e-4 on some seeds, a bug gives O(1)
    block_tol = 1e-3 if BACKEND == "mlx" else tol
    for norm, ffn, kwargs in [
        ("layernorm", "gelu", {"bias": True}),
        ("rmsnorm", "swiglu", {"qk_norm": True, "qk_norm_gain": True}),
        ("rmsnorm", "swiglu", {"qk_norm": True, "gate": "elementwise"}),
        ("rmsnorm", "swiglu", {"qk_norm": True, "diff_attn": True}),
    ]:
        opts = " ".join(f"{k}={v}" for k, v in kwargs.items())
        report(
            f"vit block {norm} {ffn} {opts}".rstrip(),
            check_vit_block(norm, ffn, **kwargs),
            block_tol,
        )
    for weighted in (False, True):
        report(
            f"soft cross-entropy weighted={weighted}",
            check_soft_cross_entropy(weighted),
        )
    report("koleo", check_koleo())
    for remove_neg in (False, True):
        report(f"gram remove_neg={remove_neg}", check_gram(remove_neg))

    report("sigreg", check_sigreg())
    report("sigreg, 3 groups", check_sigreg_groups())
    for n_global in (None, 2):
        report(f"view invariance n_global={n_global}", check_view_invariance(n_global))

    report("softcap cap=5", check_softcap(5.0))
    report("z-loss", check_z_loss())

    for beta in (0.0, 0.1):
        report(f"grpo loss beta={beta}", check_grpo_loss(beta))

    for gate in ("elementwise", "headwise"):
        for h, g, kwargs in [
            (4, 2, {}),
            (4, 1, {"diff_attn": True, "qk_norm": True}),
        ]:
            opts = " ".join(f"{k}={v}" for k, v in kwargs.items())
            report(
                f"attention gate={gate} heads={h} kv_heads={g} {opts}".rstrip(),
                check_attention(h, g, gate=gate, **kwargs),
            )

    for scale in (True, False):
        report(f"embedding scale={scale}", check_embedding(scale))

    check_tied_registration()
    report("tied projection alone", check_tied_projection(shared=False))
    report(
        "tied projection + lookup (shared table)", check_tied_projection(shared=True)
    )

    # log-probabilities magnify float32 rounding to ~1e-3; a misplaced norm gain gives ~0.2-0.7
    rel_tol = 1e-2 if BACKEND == "mlx" else 1e-7
    for kwargs in [{}, {"qk_norm": True}, {"qk_norm": True, "qk_norm_gain": True}]:
        opts = " ".join(f"{k}={v}" for k, v in kwargs.items()) or "plain"
        err = check_relative_position(**kwargs)
        report(f"rope relative position {opts}", err, rel_tol)

    # MLX GPU batched matmul is ~1e-3 relative; a dispatch bug gives O(1)
    dispatch_tol = 1e-2 if BACKEND == "mlx" else 1e-12
    for top_k, normalize in [(1, False), (2, True), (2, False)]:
        for dispatch in ("dense", "sparse"):
            report(
                f"moe {dispatch} top_k={top_k} normalize_gates={normalize}",
                check_moe(top_k, normalize, dispatch),
            )
        report(
            f"moe sparse == dense top_k={top_k} normalize_gates={normalize}",
            check_moe_dispatch(top_k, normalize),
            dispatch_tol,
        )
    report(
        "moe sparse with an unused expert",
        check_moe(2, True, "sparse", dead_expert=True),
    )

    # Llama 4 input gating: the gate scales the token before the expert
    for top_k, normalize in [(1, False), (2, True)]:
        for dispatch in ("dense", "sparse"):
            report(
                f"moe gate_input {dispatch} top_k={top_k} normalize_gates={normalize}",
                check_moe(top_k, normalize, dispatch, gate_input=True),
            )
        report(
            f"moe gate_input sparse == dense top_k={top_k} normalize_gates={normalize}",
            check_moe_dispatch(top_k, normalize, gate_input=True),
            dispatch_tol,
        )
    check_moe_gating_differs()

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
