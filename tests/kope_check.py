"""Check KoPE: phase rotation in attention, the Kuramoto step and phase mixing.

python -m tests.kope_check                                          # MLX autodiff
NNKIT_BACKEND=numpy NNKIT_DTYPE=float64 python -m tests.kope_check  # finite differences

Exact properties first: phases at angle 0 change nothing; RoPE2D's phases
without value rotation give RoPE2D's attention; turning every token's phases
by the same angle leaves the output unchanged (it depends only on phase
differences); under uniform coupling the step pulls phases together. Then
every gradient (attention with phases under QK-norm, gates, biases and both
value settings; the step with a fixed and a learnt step size; the mix; and
a three-layer chain sharing one coupling). On MLX the chain must also give
the same results through compile_fn. backward after a forward with phases,
and backward_phases after one without, must raise. Exits non-zero if any
check fails.
"""

import numpy as np

from nnkit.base import (
    BACKEND,
    DTYPE,
    Array,
    Param,
    asarray,
    compile_fn,
    no_grad,
    normal,
    seed,
    to_numpy,
    xp,
)
from nnkit.layers import (
    KuramotoCoupling,
    KuramotoStep,
    MultiHeadAttention,
    PhaseMix,
    RMSNorm,
    RoPE2D,
)
from tests.gradcheck import reference_grads, relative_error

B, H, D, GRID = 2, 2, 16, (2, 3)  # batch, heads, d_model, patch grid
N_PREFIX = 1
T = N_PREFIX + GRID[0] * GRID[1]
D_K = D // H
# the same operations, or identical up to rounding
EXACT = 1e-5 if DTYPE == xp.float32 else 1e-10
# a turn changes every product, and MLX's float32 GPU matmul rounds to ~7e-4 (measured on an M5)
TURNED = 2e-3 if BACKEND == "mlx" else EXACT


def random_phases(shape: tuple[int, ...]) -> Array:
    angles = np.random.default_rng(0).uniform(
        -np.pi, np.pi, shape[:-1] + (shape[-1] // 2,)
    )
    return asarray(np.concatenate([np.cos(angles), np.sin(angles)], axis=-1), DTYPE)


def turn(r, angles: np.ndarray):
    """Add ``angles`` (one per pair) to every token's phases."""
    p = r.shape[-1] // 2
    c, s = asarray(np.cos(angles), DTYPE), asarray(np.sin(angles), DTYPE)
    return xp.concatenate(
        [r[..., :p] * c - r[..., p:] * s, r[..., p:] * c + r[..., :p] * s], -1
    )


def attention(**kwargs) -> MultiHeadAttention:
    seed(0)
    attn = MultiHeadAttention(D, H, 0.0, **kwargs)
    for p in attn.parameters():
        if p.value.ndim == 1:
            p.value = p.value + normal(0.3, p.shape)
    return attn


def gap(a, b) -> float:
    a, b = to_numpy(a), to_numpy(b)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def run(attn: MultiHeadAttention, x, weights, phases=None) -> tuple:
    attn.zero_grad()
    out = attn.forward(x, x, phases=phases)
    grads = attn.backward(weights) if phases is None else attn.backward_phases(weights)
    return out, grads, [to_numpy(p.grad) for p in attn.parameters()]


def check_zero_phases() -> float:
    """Phases at angle 0 (cos 1, sin 0) give the attention without phases, gradients included."""
    seed(1)
    x, weights = normal(1.0, (B, T, D)), normal(1.0, (B, T, D))
    attn = attention(qk_norm=True, qk_norm_gain=True, gate="elementwise", bias=True)
    zero = xp.concatenate(
        [xp.ones((B, H, T, D_K // 2)), xp.zeros((B, H, T, D_K // 2))], -1
    )
    out0, g0, p0 = run(attn, x, weights)
    out1, g1, p1 = run(attn, x, weights, zero)
    return max(
        gap(out1, out0), gap(g1[0], g0[0]), gap(g1[1], g0[1]),
        *(gap(a, b) for a, b in zip(p1, p0)),
    )  # fmt: skip


def check_matches_rope2d() -> float:
    """RoPE2D's phases, values unrotated, give RoPE2D's attention."""
    seed(2)
    x, weights = normal(1.0, (B, T, D)), normal(1.0, (B, T, D))
    rope = RoPE2D(D_K)
    rope.set_grid(*GRID, N_PREFIX, scale=(1.3, 0.8))
    with_rope = attention(rope=rope, qk_norm=True, qk_norm_gain=True)
    with_phases = attention(qk_norm=True, qk_norm_gain=True, phase_values=False)
    phases = xp.broadcast_to(rope.phases(), (B, H, T, D_K)) + 0.0
    out0, g0, p0 = run(with_rope, x, weights)
    out1, g1, p1 = run(with_phases, x, weights, phases)
    return max(gap(out1, out0), gap(g1[0], g0[0]), *(gap(a, b) for a, b in zip(p1, p0)))


def check_global_turn() -> float:
    """Every token's phases turned by the same angles: the output is unchanged."""
    seed(3)
    x = normal(1.0, (B, T, D))
    attn = attention(qk_norm=True, gate="headwise")
    phases = random_phases((B, H, T, D_K))
    angles = np.random.default_rng(1).uniform(-np.pi, np.pi, (D_K // 2,))
    with no_grad():
        out0 = attn.forward(x, x, phases=phases)
        out1 = attn.forward(x, x, phases=turn(phases, angles))
    return gap(out1, out0)


def check_synchronises() -> float:
    """Uniform coupling (zero projections): the step raises each pair's order parameter.

    Returns the smallest rise over 10 steps (must be > 0).
    """
    coupling = KuramotoCoupling(D, H, gamma=0.3, learn_gamma=False)
    coupling.w_q.value = xp.zeros_like(coupling.w_q.value)
    coupling.w_k.value = xp.zeros_like(coupling.w_k.value)
    step = KuramotoStep(coupling)
    r = random_phases((B, H, T, D_K))
    z = normal(1.0, (B, T, D))

    def order(r) -> np.ndarray:  # |mean over tokens of e^(i phi)| per pair
        r = to_numpy(r)
        p = r.shape[-1] // 2
        return np.hypot(r[..., :p].mean(axis=2), r[..., p:].mean(axis=2))

    before = order(r)
    with no_grad():
        for _ in range(10):
            r = step.forward(z, r)
    norms = to_numpy(r[..., : D_K // 2] ** 2 + r[..., D_K // 2 :] ** 2)
    assert np.abs(norms - 1).max() < 1e-5, "pairs must stay unit length"
    return float((order(r) - before).min())


def check_attention_grads(**kwargs) -> float:
    """Every gradient of attention with phases, the phases' included."""
    seed(4)
    attn = attention(**kwargs)
    x = Param(normal(1.0, (B, T, D)))
    phases = Param(random_phases((B, H, T, D_K)))
    weights = normal(1.0, (B, T, D))
    params = [x, phases, *attn.parameters()]

    def loss_of_model():
        return (attn.forward(x.value, x.value, phases=phases.value) * weights).sum()

    attn.zero_grad()
    attn.forward(x.value, x.value, phases=phases.value)
    d_q, d_kv, d_phases = attn.backward_phases(weights)
    x.grad, phases.grad = d_q + d_kv, d_phases
    return relative_error(params, reference_grads(params, loss_of_model))


def check_step_grads(learn_gamma: bool) -> float:
    seed(5)
    coupling = KuramotoCoupling(D, H, gamma=0.2, learn_gamma=learn_gamma)
    step = KuramotoStep(coupling)
    z = Param(normal(1.0, (B, T, D)))
    r = Param(random_phases((B, H, T, D_K)))
    weights = normal(1.0, (B, H, T, D_K))
    params = [z, r, *coupling.parameters()]

    def loss_of_model():
        return (step.forward(z.value, r.value) * weights).sum()

    coupling.zero_grad()
    step.forward(z.value, r.value)
    z.grad, r.grad = step.backward(weights)
    return relative_error(params, reference_grads(params, loss_of_model))


def check_mix_grads() -> float:
    seed(6)
    mix = PhaseMix(H, D_K // 2)
    mix.mix.value = mix.mix.value + normal(0.3, mix.mix.shape)  # away from the identity
    r = Param(random_phases((B, H, T, D_K)))
    weights = normal(1.0, (B, H, T, D_K))
    params = [r, mix.mix]

    def loss_of_model():
        return (mix.forward(r.value) * weights).sum()

    mix.zero_grad()
    mix.forward(r.value)
    r.grad = mix.backward(weights)
    return relative_error(params, reference_grads(params, loss_of_model))


class Chain:
    """Three attention layers, phases from RoPE2D moved by one shared coupling between them."""

    def __init__(self) -> None:
        seed(7)
        self.rope = RoPE2D(D_K)
        self.rope.set_grid(*GRID, N_PREFIX)
        self.attns = [attention(qk_norm=True, qk_norm_gain=True, gate="elementwise")
                      for _ in range(3)]  # fmt: skip
        self.mixes = [PhaseMix(H, D_K // 2) for _ in range(3)]
        for m in self.mixes:
            m.mix.value = m.mix.value + normal(0.1, m.mix.shape)
        self.coupling = KuramotoCoupling(D, H, gamma=0.3)
        self.steps = [KuramotoStep(self.coupling) for _ in range(2)]
        self.norm = RMSNorm(D)
        self.modules = [*self.attns, *self.mixes, *self.steps, self.norm]

    def parameters(self) -> list[Param]:
        seen, out = set(), []
        for m in self.modules:
            for p in m.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out

    def forward(self, x):
        r = xp.broadcast_to(self.rope.phases(), (x.shape[0], H, T, D_K)) + 0.0
        for i, attn in enumerate(self.attns):
            x = x + attn.forward(x, x, phases=self.mixes[i].forward(r))
            if i < len(self.steps):
                r = self.steps[i].forward(self.norm.forward(x) if i == 0 else x, r)
        return x

    def backward(self, dy):
        d_x, d_r = dy, None
        for i in reversed(range(len(self.attns))):
            if i < len(self.steps):
                d_z, d_r_prev = self.steps[i].backward(d_r)
                d_x = d_x + (self.norm.backward(d_z) if i == 0 else d_z)
                d_r = d_r_prev
            d_q, d_kv, d_phases = self.attns[i].backward_phases(d_x)
            d_x = d_x + d_q + d_kv
            d_mixed = self.mixes[i].backward(d_phases)
            d_r = d_mixed if d_r is None else d_r + d_mixed
        return d_x


def check_chain_grads() -> float:
    chain = Chain()
    x = Param(normal(1.0, (B, T, D)))
    weights = normal(1.0, (B, T, D))
    params = [x, *chain.parameters()]

    def loss_of_model():
        return (chain.forward(x.value) * weights).sum()

    for p in params:
        p.grad = xp.zeros_like(p.value)
    chain.forward(x.value)
    x.grad = chain.backward(weights)
    return relative_error(params, reference_grads(params, loss_of_model))


def check_compiled() -> float:
    """The chain's output and gradients through compile_fn match plain calls."""
    chain = Chain()
    x, weights = normal(1.0, (B, T, D)), normal(1.0, (B, T, D))
    params = chain.parameters()

    def step(x, weights):
        out = chain.forward(x)
        return out, chain.backward(weights)

    for p in params:
        p.grad = xp.zeros_like(p.value)
    out0, dx0 = step(x, weights)
    g0 = [to_numpy(p.grad) for p in params]
    for p in params:
        p.grad = xp.zeros_like(p.value)
    out1, dx1 = compile_fn(step, *chain.modules)(x, weights)
    g1 = [to_numpy(p.grad) for p in params]
    return max(gap(out1, out0), gap(dx1, dx0), *(gap(a, b) for a, b in zip(g1, g0)))


def check_wrong_backward_raises() -> None:
    """backward after a forward with phases, and backward_phases after one without, raise."""
    seed(8)
    x = normal(1.0, (B, T, D))
    attn = attention()
    for phases, wrong in (
        (random_phases((B, H, T, D_K)), attn.backward),
        (None, attn.backward_phases),
    ):
        attn.forward(x, x, phases=phases)
        try:
            wrong(x)
            raise AssertionError(
                f"{wrong.__name__} ran after the other kind of forward"
            )
        except RuntimeError:
            pass


def check_no_grad_keeps_nothing() -> None:
    chain = Chain()
    with no_grad():
        chain.forward(normal(1.0, (B, T, D)))
    kept = [
        f"{type(m).__name__}.{a}"
        for m in chain.modules
        for a in ("_cache", "_phase_cache")
        if getattr(m, a, None) is not None
    ]
    assert not kept, f"caches kept under no_grad: {kept}"


def main() -> int:
    tol = 1e-6 if BACKEND != "mlx" else 2e-3
    checks = [
        ("zero phases = no phases", check_zero_phases, EXACT),
        ("RoPE2D phases = RoPE2D", check_matches_rope2d, EXACT),
        ("same turn everywhere = no change", check_global_turn, TURNED),
        ("attention grads", check_attention_grads, tol),
        ("attention grads, QK-norm gain, gate, bias",
         lambda: check_attention_grads(qk_norm=True, qk_norm_gain=True, gate="elementwise", bias=True), tol),
        ("attention grads, QK-norm after, headwise gate, no value rotation",
         lambda: check_attention_grads(qk_norm=True, gate="headwise", phase_values=False), tol),
        ("step grads, fixed gamma", lambda: check_step_grads(False), tol),
        ("step grads, learnt gamma", lambda: check_step_grads(True), tol),
        ("mix grads", check_mix_grads, tol),
        ("chain grads (shared coupling)", check_chain_grads, tol),
    ]  # fmt: skip
    if BACKEND == "mlx":
        checks.append(("compile_fn = plain", check_compiled, 1e-4))
    failed = 0
    for name, fn, limit in checks:
        err = fn()
        ok = err < limit
        failed += not ok
        print(f"{name}: {'ok' if ok else 'FAIL'} ({err:.2e}, limit {limit:.0e})")
    rise = check_synchronises()
    print(
        f"uniform coupling synchronises: {'ok' if rise > 0 else 'FAIL'} (smallest rise {rise:.3f})"
    )
    failed += rise <= 0
    check_wrong_backward_raises()
    print("wrong backward raises: ok")
    check_no_grad_keeps_nothing()
    print("no_grad keeps nothing: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
