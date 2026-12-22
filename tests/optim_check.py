"""Check nnkit's optimisers and schedules: Muon, Newton-Schulz, Polar Express, cautious weight decay, the WSD schedule.

python -m tests.optim_check

Exits non-zero if any check fails.
"""

import itertools
from math import sqrt
from typing import Any

import numpy as np

from nnkit.base import BACKEND, Module, Param, asarray, normal, seed, to_numpy, xp
from nnkit.layers import Embedding, Linear, RMSNorm
from nnkit.optimisers import AdamW, Muon, WSDSchedule, newton_schulz, split_muon_params
from nnkit.optimisers.muon import NS_COEFFS, POLAR_EXPRESS_COEFFS, POLAR_EXPRESS_RAW


def check_newton_schulz() -> None:
    """Singular values pushed to ~1, singular vectors kept (close to U V^T of the SVD).

    Five iterations lift small singular values a lot but not all the way: a
    direction the input barely has (< 0.5% of the largest singular value) stays
    small, which is the intended behaviour. Only the others must land near 1.
    """
    seed(0)
    for shape in ((16, 32), (48, 12), (24, 24)):
        # uneven spectrum
        g = to_numpy(normal(1.0, shape) @ normal(1.0, (shape[1], shape[1])))
        u, s, vt = np.linalg.svd(g, full_matrices=False)
        o = to_numpy(newton_schulz(asarray(g)))
        # o's singular value along each of g's singular directions: u_i^T o v_i
        along = np.einsum("ji,jk,ik->i", u, o, vt)
        kept = s / s.max() > 5e-3
        assert np.all((0.5 < along[kept]) & (along[kept] < 1.3)), (shape, along[kept])
        assert np.all(along[~kept] < 1.3), (shape, along[~kept])
        cos = (o * (u @ vt)).sum() / (np.linalg.norm(o) * np.linalg.norm(u @ vt))
        assert cos > 0.95, (shape, cos)


def check_muon_update_rms() -> None:
    """One step's update has RMS ~0.2 * lr, the AdamW-matched scale, for any matrix shape."""
    seed(0)
    for shape in ((64, 32), (32, 128)):
        p = Param(normal(1.0, shape))
        p.grad = normal(1.0, shape) * 1e-3  # gradient size must not matter
        before = to_numpy(p.value)
        Muon([p], lambda step: 1.0, nesterov=False).step()
        rms = np.sqrt(((to_numpy(p.value) - before) ** 2).mean())
        assert 0.1 < rms < 0.3, (shape, rms)


def check_muon_momentum() -> None:
    """With a zero gradient the momentum buffer only decays; it must never grow."""
    p = Param(xp.ones((4, 4)))
    opt = Muon([p], lambda step: 0.0)
    opt.m[0] = xp.ones((4, 4))
    for _ in range(3):
        p.grad = xp.zeros((4, 4))
        opt.step()
    np.testing.assert_allclose(to_numpy(opt.m[0]), 0.95**3, rtol=1e-5)


def check_muon_rejects_vectors() -> None:
    try:
        Muon([Param(xp.ones(8))], lambda step: 1e-3)
    except ValueError:
        return
    raise AssertionError("Muon accepted a 1-D parameter")


def check_muon_converges() -> None:
    """Least squares X W ~ Y: Muon drives the loss down steadily."""
    seed(0)
    x, w_true = normal(1.0, (256, 16)), normal(1.0, (16, 8))
    y = x @ w_true
    w = Param(xp.zeros((16, 8)))
    opt = Muon([w], lambda step: 0.05)
    losses = []
    for _ in range(200):
        err = x @ w.value - y
        losses.append(float((err * err).mean()))
        w.grad = 2 * x.T @ err / err.size
        opt.step()
    assert losses[-1] < 0.01 * losses[0], (losses[0], losses[-1])


def check_muon_state_round_trip() -> None:
    seed(0)
    p = Param(normal(1.0, (8, 4)))
    opt = Muon([p], lambda step: 1e-2)
    p.grad = normal(1.0, (8, 4))
    opt.step()
    restored = Muon([Param(xp.zeros((8, 4)))], lambda step: 1e-2)
    restored.load_state(opt.state())
    assert restored.step_count == 1
    np.testing.assert_array_equal(to_numpy(restored.m[0]), to_numpy(opt.m[0]))


def check_split_muon_params() -> None:
    """Hidden matrices to Muon; the embedding table and all 1-D params to AdamW."""

    class Tiny(Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = Embedding(10, 8)
            self.hidden = Linear(8, 8)
            self.norm = RMSNorm(8)
            self.register_modules(self.embed, self.hidden, self.norm)

    model = Tiny()
    muon, adamw = split_muon_params(model, exclude=[model.embed.weight])
    assert muon == [model.hidden.weight], muon
    assert {id(p) for p in adamw} == {id(model.embed.weight), id(model.norm.gain)}
    # the two optimisers together cover every parameter exactly once
    Muon(muon, lambda s: 1e-3)
    AdamW(adamw, lambda s: 1e-3)
    assert len(muon) + len(adamw) == len(model.parameters())


def _step_once(make, value, grad, **kw) -> np.ndarray:
    """One optimizer step at lr 0.1 on a fresh parameter; its new value."""
    p = Param(asarray(value))
    p.grad = asarray(grad)
    make([p], lambda step: 0.1, **kw).step()
    return to_numpy(p.value)


def check_cautious_wd() -> None:
    """Cautious Weight Decay: decay only where the update and the weight agree in sign.

    x <- x - lr * (u + wd * 1[u * x >= 0] * x) (Chen et al., arXiv 2510.12402),
    for Muon and AdamW; off, the plain decoupled decay. The update u is read
    off a step with no decay (it doesn't depend on the decay).
    """
    rng = np.random.default_rng(0)
    lr, wd = 0.1, 0.3
    for make in (Muon, AdamW):
        for shape in ((12, 20), (20, 12)):
            x = rng.standard_normal(shape).astype(np.float32)
            g = rng.standard_normal(shape).astype(np.float32)
            bare = _step_once(make, x, g, weight_decay=0.0)
            u = (x - bare) / lr
            plain = _step_once(make, x, g, weight_decay=wd)
            on = _step_once(make, x, g, weight_decay=wd, cautious_wd=True)
            np.testing.assert_allclose(plain, x - lr * (u + wd * x), atol=1e-5)
            # the sign of u read back is exact away from u = 0
            clear = np.abs(u) > 1e-3 * np.abs(u).max()
            want = x - lr * (u + wd * (u * x >= 0) * x)
            np.testing.assert_allclose(on[clear], want[clear], atol=1e-5)
            # where they disagree, the weight moves by the update alone
            against = clear & (u * x < 0)
            assert against.any() and (clear & (u * x > 0)).any()
            np.testing.assert_allclose(on[against], bare[against], atol=1e-6)
            assert not np.allclose(on, plain), make.__name__
            # no decay to mask: the same as without it
            none = _step_once(make, x, g, weight_decay=0.0, cautious_wd=True)
            np.testing.assert_array_equal(none, bare)
    # a zero update decays (the product is 0, and the indicator is >= 0)
    x = rng.standard_normal((6, 6)).astype(np.float32)
    zero = _step_once(AdamW, x, np.zeros_like(x), weight_decay=wd, cautious_wd=True)
    np.testing.assert_allclose(zero, x * (1 - lr * wd), rtol=1e-6)
    # AdamW never decays 1-D parameters, cautious or not
    v = rng.standard_normal(8).astype(np.float32)
    gv = rng.standard_normal(8).astype(np.float32)
    np.testing.assert_array_equal(
        _step_once(AdamW, v, gv, weight_decay=wd, cautious_wd=True),
        _step_once(AdamW, v, gv, weight_decay=0.0),
    )


def _polar_express_table(
    n: int, lower: float = 1e-3
) -> list[tuple[float, float, float]]:
    """Polar Express's quintics recomputed (arXiv 2505.16932, Appendix A's offline code).

    Step t: the odd quintic closest to 1 in the max norm on [max(l, cushion), u]
    (simplified Remez: equioscillation at l, q, r, u, with q and r moved to the
    extrema until the error settles), rescaled so p(l) and p(u) straddle 1
    equally; then l <- p(l), u <- 2 - l.
    """
    cushion = 0.02407327424182761
    lo, hi, out = lower, 1.0, []
    for _ in range(n):
        left, right = max(lo, cushion * hi), hi
        if left / right >= 1 - 5e-6:
            a, b, c = 15 / 8 / right, -10 / 8 / right**3, 3 / 8 / right**5
        else:
            q, r = (3 * left + right) / 4, (left + 3 * right) / 4
            err, old = np.inf, None
            while old is None or abs(old - err) > 1e-15:
                old = err
                rows = [
                    [x, x**3, x**5, s]
                    for x, s in ((left, 1), (q, -1), (r, 1), (right, -1))
                ]
                a, b, c, err = np.linalg.solve(np.array(rows), np.ones(4))
                q, r = np.sqrt(
                    (-3 * b + np.array([-1, 1]) * sqrt(9 * b * b - 20 * a * c))
                    / (10 * c)
                )
        k = 2 / ((a * lo + b * lo**3 + c * lo**5) + (a * hi + b * hi**3 + c * hi**5))
        a, b, c = a * k, b * k, c * k
        out.append((float(a), float(b), float(c)))
        lo = a * lo + b * lo**3 + c * lo**5
        hi = 2 - lo
    return out


def _polar_express_numpy(g: np.ndarray, steps: int) -> np.ndarray:
    """The paper's iteration written out in NumPy float64, from POLAR_EXPRESS_RAW."""
    scaled = [
        (a / 1.01, b / 1.01**3, c / 1.01**5) for a, b, c in POLAR_EXPRESS_RAW[:-1]
    ]
    coeffs = scaled + [POLAR_EXPRESS_RAW[-1]] * max(1, steps - len(scaled))
    x = g.T if g.shape[0] > g.shape[1] else g
    x = x / (np.linalg.norm(x) * 1.01 + 1e-7)
    for a, b, c in coeffs[:steps]:
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.T if g.shape[0] > g.shape[1] else x


def check_polar_express() -> None:
    """Polar Express (Amsel et al., arXiv 2505.16932): the table, the iteration, the gain.

    The printed table recomputed from the paper's algorithm; the safety factor
    on all but the last; ``newton_schulz(polar_express=True)`` against the
    iteration written out (wide, tall, square; past the table's end the last
    quintic repeats); closer to U V^T than the fixed quintic on a spread
    spectrum; Muon's step with it; off, unchanged.
    """
    table = _polar_express_table(len(POLAR_EXPRESS_RAW) - 1)
    np.testing.assert_allclose(
        np.array(table[:6]), np.array(POLAR_EXPRESS_RAW[:6]), rtol=1e-13
    )
    np.testing.assert_allclose(
        np.array(table[6]), np.array(POLAR_EXPRESS_RAW[6]), rtol=1e-10
    )
    # the last is Newton-Schulz's own quintic, fixed point 1
    assert POLAR_EXPRESS_RAW[-1] == (15 / 8, -10 / 8, 3 / 8)
    for raw, used in zip(
        POLAR_EXPRESS_RAW[:-1], POLAR_EXPRESS_COEFFS[:-1], strict=True
    ):
        np.testing.assert_allclose(
            used, (raw[0] / 1.01, raw[1] / 1.01**3, raw[2] / 1.01**5), rtol=1e-15
        )
    assert POLAR_EXPRESS_COEFFS[-1] == POLAR_EXPRESS_RAW[-1]
    # the five quintics on scalars: [1e-3, 1] / 1.01 into about [0.84, 1.12]; the fixed one stalls
    s = np.geomspace(1e-3, 1, 2001) / 1.01
    pe, ns = s.copy(), s.copy()
    for a, b, c in POLAR_EXPRESS_COEFFS[:5]:
        pe = a * pe + b * pe**3 + c * pe**5
    for _ in range(5):
        ns = NS_COEFFS[0] * ns + NS_COEFFS[1] * ns**3 + NS_COEFFS[2] * ns**5
    assert 0.83 < pe.min() and pe.max() < 1.13, (pe.min(), pe.max())
    assert ns.min() < 0.5, ns.min()

    # MLX's float32 matmuls sit ~1e-3 off a float64 reference for the fixed
    # quintic too; Polar Express's first quintic (8.3, -23.6, 17.3) amplifies
    # that 2-3 times (the paper's code runs it in bfloat16)
    tol = 1e-2 if BACKEND == "mlx" else 2e-4
    rng = np.random.default_rng(0)
    for shape in ((16, 32), (48, 12), (24, 24)):
        k = min(shape)
        u, _ = np.linalg.qr(rng.standard_normal((shape[0], k)))
        v, _ = np.linalg.qr(rng.standard_normal((shape[1], k)))
        sv = np.geomspace(1e-3, 1, k)
        g = (u * sv) @ v.T
        for steps in (5, 10):
            got = to_numpy(
                newton_schulz(asarray(g.astype(np.float32)), steps, polar_express=True)
            )
            np.testing.assert_allclose(got, _polar_express_numpy(g, steps), atol=tol)
        on = to_numpy(newton_schulz(asarray(g.astype(np.float32)), polar_express=True))
        off = to_numpy(newton_schulz(asarray(g.astype(np.float32))))
        target = u @ v.T
        err_on, err_off = (
            np.linalg.norm(on - target, 2),
            np.linalg.norm(off - target, 2),
        )
        assert err_on < 0.7 * err_off, (shape, err_on, err_off)
        # directions inside the fitted interval land near 1
        along = np.einsum("ji,jk,ki->i", u, on, v)
        inside = sv / (np.linalg.norm(sv) * 1.01) >= 1e-3
        assert inside.sum() >= k // 2
        assert np.all((0.83 < along[inside]) & (along[inside] < 1.13)), (
            shape,
            along[inside],
        )
        np.testing.assert_array_equal(
            to_numpy(newton_schulz(asarray(g.astype(np.float32)), polar_express=False)),
            off,
        )

    # Muon: the step is lr * scale * the Polar Express update; off, the fixed quintic's
    lr = 0.1
    for shape in ((12, 20), (20, 12)):
        x = rng.standard_normal(shape).astype(np.float32)
        gr = rng.standard_normal(shape).astype(np.float32)
        scale = 0.2 * max(shape) ** 0.5
        for flag in (False, True):
            p = Param(asarray(x))
            p.grad = asarray(gr)
            Muon([p], lambda step: lr, nesterov=False, polar_express=flag).step()
            want = x - lr * scale * to_numpy(
                newton_schulz(asarray(gr), polar_express=flag)
            )
            np.testing.assert_allclose(to_numpy(p.value), want, atol=1e-6)
        assert not np.allclose(
            _step_once(Muon, x, gr, polar_express=True),
            _step_once(Muon, x, gr),
            atol=1e-4,
        )
        np.testing.assert_array_equal(
            _step_once(Muon, x, gr, polar_express=False), _step_once(Muon, x, gr)
        )


def check_wsd_schedule() -> None:
    for shape in ("sqrt", "linear"):
        s = WSDSchedule(
            1.0, warmup=10, total_steps=100, decay_steps=20, min_lr=0.1, shape=shape
        )
        assert s(0) == 0.0 and s(5) == 0.5 and s(10) == 1.0  # linear warmup
        assert s(50) == 1.0 and s(79) == 1.0  # stable
        assert abs(s(80) - 1.0) < 1e-12 and abs(s(100) - 0.1) < 1e-12
        assert s(500) == s(100)  # stays at min_lr after the run
        decay = [s(t) for t in range(80, 101)]
        assert all(a >= b for a, b in itertools.pairwise(decay)), (
            "lr went up during decay"
        )
    # 1 - sqrt decays faster at first than linear
    sq = WSDSchedule(1.0, 0, 100, 20, shape="sqrt")
    lin = WSDSchedule(1.0, 0, 100, 20, shape="linear")
    assert sq(85) < lin(85)
    # decaying over the whole post-warmup range is allowed
    WSDSchedule(1.0, warmup=10, total_steps=100, decay_steps=90)
    for bad in ({"decay_steps": 0}, {"decay_steps": 95}, {"shape": "cos"}):
        args: dict[str, Any] = {
            "max_lr": 1.0,
            "warmup": 10,
            "total_steps": 100,
            "decay_steps": 20,
        } | bad
        try:
            WSDSchedule(**args)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad}")


def main():
    ok = True
    for check in (
        check_newton_schulz,
        check_muon_update_rms,
        check_muon_momentum,
        check_muon_rejects_vectors,
        check_muon_converges,
        check_muon_state_round_trip,
        check_split_muon_params,
        check_cautious_wd,
        check_polar_express,
        check_wsd_schedule,
    ):
        try:
            check()
            print(f"{check.__name__}: ok")
        except Exception as e:  # noqa: BLE001 - report every failing check
            ok = False
            print(f"{check.__name__}: FAIL {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
