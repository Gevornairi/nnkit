"""Check no_grad: inference keeps nothing for backward and changes no output.

python -m tests.no_grad_check

Every layer that caches for its backward runs forward twice on the same input,
normally and inside no_grad: the outputs must match, nothing may stay cached
after the no_grad forward (so the memory is freed), a backward after it must
raise instead of using stale activations, and outside no_grad training works
as before. Layers with dropout also run in train mode, where their masks must
not survive no_grad either. Then: MoE experts that get no tokens drop what an
earlier forward left and no_grad leaves the routing load alone, a backward
after drop_caches raises (also after an identity dropout forward), and
sample_batch keeps no activations. Exits non-zero if any check fails.
"""

from collections.abc import Callable

import numpy as np

from nnkit.base import (
    KVCache,
    asarray,
    grad_enabled,
    no_grad,
    normal,
    seed,
    to_numpy,
    uniform,
)
from nnkit.base.module import CACHE_ATTRS
from nnkit.layers import (
    Conv2d,
    DeformableAttention,
    Dropout,
    DropPath,
    Embedding,
    GELUFeedForward,
    L2Norm,
    LayerNorm,
    LayerScale,
    Linear,
    MoEFeedForward,
    MultiHeadAttention,
    PatchEmbedding,
    RMSNorm,
    SwiGLUFeedForward,
    TiedProjection,
)
from nnkit.training import sample_batch

D = 16


def cases():
    """(name, module, run, train): train mode runs with dropout active."""
    seed(0)
    one = lambda m, x: m.forward(x)
    self_attn = lambda m, x: m.forward(x, x)
    boxes, value = uniform(0.2, 0.8, (2, 5, 4)), normal(1.0, (2, 6, D))  # 2 x 3 map
    image = normal(1.0, (2, 4, 4, 3))
    return [
        ("Linear", Linear(D, D, bias=True), one, False),
        ("LayerScale", LayerScale(D, init=0.5), one, False),
        ("RMSNorm", RMSNorm(D), one, False),
        ("LayerNorm", LayerNorm(D), one, False),
        ("L2Norm", L2Norm(), one, False),
        ("SwiGLUFeedForward", SwiGLUFeedForward(D, 32, 0.0), one, False),
        ("GELUFeedForward", GELUFeedForward(D, 32), one, False),
        ("MoEFeedForward", MoEFeedForward(D, 4, 32, top_k=2, dropout=0.0), one, False),
        ("TiedProjection", TiedProjection(Embedding(32, D)), one, False),
        (
            "PatchEmbedding",
            PatchEmbedding(2, 3, D),
            lambda m, x: m.forward(image),
            False,
        ),
        ("Conv2d", Conv2d(3, D, 3, 2), lambda m, x: m.forward(image), False),
        (
            "DeformableAttention",
            DeformableAttention(D, 4, 2),
            lambda m, x: m.forward(x, boxes, value, (2, 3)),
            False,
        ),
        (
            "MultiHeadAttention",
            MultiHeadAttention(D, 4, 0.0, None, qk_norm=True, gate="elementwise"),
            self_attn,
            False,
        ),
        # train mode: dropout is active, and its masks must not survive no_grad either
        ("Dropout", Dropout(0.5), one, True),
        ("DropPath", DropPath(0.5), one, True),
        ("SwiGLUFeedForward", SwiGLUFeedForward(D, 32, 0.5), one, True),
        ("MultiHeadAttention", MultiHeadAttention(D, 4, 0.5, None), self_attn, True),
    ]


def cached(module) -> list[str]:
    """The backward caches still held anywhere in ``module``."""
    return [
        f"{type(m).__name__}.{a}"
        for m in module.modules()
        for a in CACHE_ATTRS
        if getattr(m, a, None) is not None
    ]


def check_layer(name: str, module, run, train: bool) -> None:
    module.train(train)
    x = normal(1.0, (2, 5, D))
    seed(1)  # the same dropout masks in both forwards
    plain = to_numpy(run(module, x))
    assert cached(module), f"{name}: a normal forward should cache"
    seed(1)
    with no_grad():
        out = to_numpy(run(module, x))
    np.testing.assert_allclose(out, plain, rtol=0, atol=1e-6, err_msg=name)
    assert not cached(module), f"{name} still holds {cached(module)}"
    dy = asarray(np.ones_like(plain))
    try:
        module.backward(dy)
        raise AssertionError(f"{name}: backward after a no_grad forward ran")
    except RuntimeError:
        pass
    run(module, x)  # outside no_grad, training works as before
    module.zero_grad()
    module.backward(dy)


def check_moe_unrouted() -> None:
    """Experts that get no tokens drop what an earlier forward left; no_grad leaves load alone."""
    seed(0)
    # sparse dispatch (the default), training mode
    moe = MoEFeedForward(D, 8, 32, top_k=1, dropout=0.0)
    moe.forward(normal(1.0, (4, 8, D)))  # 32 tokens: most experts get some
    load = to_numpy(moe.load)
    with no_grad():
        moe.forward(normal(1.0, (1, 1, D)))  # one token reaches one expert
    assert not cached(moe), f"MoE still holds {cached(moe)}"
    np.testing.assert_array_equal(
        to_numpy(moe.load), load, err_msg="no_grad forward changed load"
    )


def check_drop_caches() -> None:
    """drop_caches frees everything, so a backward after it raises, also after an identity forward."""
    seed(0)
    x = normal(1.0, (2, 5, D))
    for layer in (Dropout(0.5), DropPath(0.5), SwiGLUFeedForward(D, 32, 0.0)):
        for train in (True, False):
            name = f"{type(layer).__name__}, {'train' if train else 'eval'}"
            layer.train(train)
            layer.forward(x)
            layer.drop_caches()
            assert not cached(layer), f"{name}: drop_caches left {cached(layer)}"
            try:
                layer.backward(x)
                raise AssertionError(f"{name}: backward after drop_caches ran")
            except RuntimeError:
                pass


def check_sample_batch() -> None:
    """Prefill and decoding inside sample_batch keep no activations."""
    seed(0)
    emb = Embedding(32, D)
    attn = MultiHeadAttention(D, 4, 0.0, None, gate="elementwise")
    head = TiedProjection(emb)
    cache = KVCache()

    def step(ids):
        h = emb.forward(ids)
        return head.forward(attn.forward(h, h, None, cache))

    prompts = np.zeros((2, 3), dtype=np.int32)
    rng = np.random.default_rng(0)
    sample_batch(step, prompts, max_new=4, eos_id=-1, pad_id=0, rng=rng)
    held = cached(attn) + cached(head)
    assert not held, f"sampling left {held}"


def check_flag() -> None:
    """Nests, and restores the setting on exit, also after an exception."""
    assert grad_enabled()
    with no_grad():
        assert not grad_enabled()
        with no_grad():
            assert not grad_enabled()
        assert not grad_enabled()
    assert grad_enabled()
    try:
        with no_grad():
            raise KeyError("inside")
    except KeyError:
        pass
    assert grad_enabled()


def main() -> int:
    ok = True
    checks: list[tuple[str, Callable[..., None], tuple]] = [
        (f"check_layer[{n}{', train' if t else ''}]", check_layer, (n, m, r, t))
        for n, m, r, t in cases()
    ]
    checks += [
        ("check_moe_unrouted", check_moe_unrouted, ()),
        ("check_drop_caches", check_drop_caches, ()),
        ("check_sample_batch", check_sample_batch, ()),
        ("check_flag", check_flag, ()),
    ]
    for name, check, args in checks:
        try:
            check(*args)
            print(f"{name}: ok")
        except Exception as e:  # noqa: BLE001 - report every failing check
            ok = False
            print(f"{name}: FAIL {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
