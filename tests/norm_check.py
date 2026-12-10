"""Check that LayerNorm and RMSNorm refuse an input with the wrong number of features.

python -m tests.norm_check
NNKIT_BACKEND=numpy python -m tests.norm_check

A last axis of 1 would otherwise broadcast silently against the per-feature
gain and bias (``LayerNorm(8)`` on (10, 1) returned (10, 8)); any other wrong
size failed already. RMSNorm without a gain has no per-feature parameter, so
any size still works. Exits non-zero if any check fails.
"""

import numpy as np

from nnkit.base import BACKEND, normal, to_numpy
from nnkit.layers import LayerNorm, RMSNorm

D = 8


def refused(f) -> None:
    try:
        f()
    except ValueError:
        return
    raise AssertionError("not refused")


def check_layer_norm() -> None:
    """The right size works; 1 and D + 1 features are refused."""
    assert to_numpy(LayerNorm(D).forward(normal(1.0, (10, D)))).shape == (10, D)
    refused(lambda: LayerNorm(D).forward(normal(1.0, (10, 1))))
    refused(lambda: LayerNorm(D).forward(normal(1.0, (4, 5, D + 1))))


def check_rms_norm() -> None:
    """With a gain as LayerNorm; without one, any size works and keeps its shape."""
    assert to_numpy(RMSNorm(D).forward(normal(1.0, (10, D)))).shape == (10, D)
    refused(lambda: RMSNorm(D).forward(normal(1.0, (10, 1))))
    refused(lambda: RMSNorm(D).forward(normal(1.0, (10, D + 1))))
    y = to_numpy(RMSNorm(D, gain=False).forward(normal(1.0, (10, 3))))
    assert y.shape == (10, 3) and np.allclose((y * y).mean(axis=-1), 1.0, atol=1e-3)


def main() -> int:
    ok = True
    for check in (check_layer_norm, check_rms_norm):
        try:
            check()
            print(f"[nnkit/{BACKEND}] {check.__name__}: ok")
        except Exception as e:  # noqa: BLE001 - report every failing check
            ok = False
            print(f"[nnkit/{BACKEND}] {check.__name__}: FAIL {type(e).__name__}: {e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
