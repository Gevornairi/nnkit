"""Compile a forward (and backward) pass with ``mx.compile``: MLX only, unchanged elsewhere."""

from collections.abc import Callable
from typing import Any

from . import backend
from .backend import BACKEND, grad_enabled, xp
from .module import CACHE_ATTRS, Module


def compile_fn(fn: Callable[..., Any], *modules: Module) -> Callable[..., Any]:
    """``fn`` compiled with ``mx.compile``, which fuses its many small elementwise steps.

    ``fn(*args)`` runs forward and backward passes of ``modules`` and returns
    arrays (or lists, tuples and dicts of them). The result is the same,
    typically faster, and computed by one compiled graph per distinct input
    shapes. On NumPy and CuPy ``fn`` is returned unchanged.

    nnkit layers keep their state as attributes, but a compiled function must
    be pure, so every call passes that state in and back out:

    - in: every ``Param``'s value and gradient and every ``Buffer`` of
      ``modules`` and every module reachable from them (registered children
      and module attributes, such as a ``MultiHeadAttention``'s ``RoPE2D``),
      the attributes each layer lists in ``call_inputs`` (RoPE tables), and
      MLX's random state, so DropPath draws new masks on every call and
      ``seed()`` before a call still reproduces it;
    - out: the gradients, buffers, attributes in ``call_outputs`` (attention's
      ``max_score``, MoE's ``load``) and the random state.

    Everything else a call leaves on a layer is reset to None: the backward
    caches, dropout masks and ``attn_weights``. So a backward must run inside
    the same compiled function as its forward; one called after it raises.

    Rules, each checked where it can be:

    - Pass every array that changes between calls as an argument; arrays
      ``fn`` reads from elsewhere are fixed into the graph when it's traced.
    - Python numbers in ``args`` are part of the graph too: each new value
      compiles again, so pass a value that changes every call (a random scale)
      as an array.
    - Set ``call_inputs`` before the call (``RoPE2D.set_grid``): setting one
      inside raises, since the trace would fix its value.
    - Don't call ``seed()`` inside (raises); seed before the call.
    - Train/eval mode and ``no_grad`` are read at each call and compile a
      separate graph each, so switching between them is safe.
    - Layers that copy to the host during forward can't be traced: MoE's sparse
      dispatch (use ``dispatch="dense"``), and KV-cached decoding, whose cache
      is not a module.
    - Compiled functions don't nest.
    """
    if BACKEND != "mlx":
        return fn

    mods = _reachable(modules)
    params = _unique(p for m in mods for p in m._params)
    buffers = _unique(b for m in mods for b in m._buffers)
    ins = [(m, a) for m in mods for a in m.call_inputs]
    outs = [(m, a) for m in mods for a in m.call_outputs]
    written = {(id(m), a) for m, a in outs}  # call inputs a call may replace
    touched: dict[tuple[int, str], tuple[Module, str]] = {}  # attributes a trace set

    def pure(mode, values, grads, bufs, in_values, *args):
        """Runs only while MLX traces it: every array here is a placeholder.

        ``mode`` (no_grad, train/eval of each module) is unused: as a Python
        value it keys the trace, so each mode gets its own graph.
        """
        before = [(m, dict(vars(m))) for m in mods]
        try:
            for p, v, g in zip(params, values, grads, strict=True):
                p.value, p.grad = v, g
            for b, v in zip(buffers, bufs, strict=True):
                b.value = v
            for i, (m, a) in enumerate(ins):
                if str(i) in in_values:
                    setattr(m, a, in_values[str(i)])
            backend._tracing = True
            try:
                out = fn(*args)
            finally:
                backend._tracing = False
            for i, (m, a) in enumerate(ins):
                if (id(m), a) in written:
                    continue
                if getattr(m, a, None) is not in_values.get(str(i)):
                    raise RuntimeError(
                        f"{type(m).__name__}.{a} was set inside a compiled function: "
                        "set it before the call (e.g. RoPE2D.set_grid), so every call reads it"
                    )
            new_outs = {
                str(i): getattr(m, a)
                for i, (m, a) in enumerate(outs)
                if isinstance(getattr(m, a, None), xp.array)
            }
            return out, [p.grad for p in params], [b.value for b in buffers], new_outs
        finally:
            for m, old in before:
                for a, v in vars(m).items():
                    if (a not in old or old[a] is not v) and _holds_array(v):
                        touched[(id(m), a)] = (m, a)

    compiled = xp.compile(pure, inputs=[xp.random.state], outputs=[xp.random.state])

    def call(*args):
        if backend._tracing:
            raise RuntimeError("compiled functions don't nest")
        values = [p.value for p in params]
        grads = [p.grad for p in params]
        bufs = [b.value for b in buffers]
        in_values = {
            str(i): v
            for i, (m, a) in enumerate(ins)
            if (v := getattr(m, a, None)) is not None
        }
        mode = (grad_enabled(), tuple(m.training for m in mods))
        new_grads, new_bufs, new_outs = grads, bufs, {}
        try:
            out, new_grads, new_bufs, new_outs = compiled(
                mode, values, grads, bufs, in_values, *args
            )
        finally:
            # also after a failed trace, so no layer keeps a placeholder
            for m, a in touched.values():
                setattr(m, a, None)
            # also non-array state (dropout's identity marker, PatchEmbedding's shape),
            # so a backward outside the compiled call raises
            for m in mods:
                for a in CACHE_ATTRS:
                    if getattr(m, a, None) is not None:
                        setattr(m, a, None)
            for p, v, g in zip(params, values, new_grads, strict=True):
                p.value, p.grad = v, g
            for b, v in zip(buffers, new_bufs, strict=True):
                b.value = v
            for i, (m, a) in enumerate(ins):
                if str(i) in in_values:
                    setattr(m, a, in_values[str(i)])
            for i, v in new_outs.items():
                m, a = outs[int(i)]
                setattr(m, a, v)
        return out

    return call


def _reachable(roots: tuple[Module, ...]) -> list[Module]:
    """``roots`` and every module reachable through their attributes, depth-first, each once."""
    seen: set[int] = set()
    out: list[Module] = []

    def visit(m: Module) -> None:
        if id(m) in seen:
            return
        seen.add(id(m))
        out.append(m)
        for v in list(vars(m).values()):
            for c in v if isinstance(v, (list, tuple)) else (v,):
                if isinstance(c, Module):
                    visit(c)

    for r in roots:
        visit(r)
    return out


def _unique(items) -> list:
    seen: set[int] = set()
    return [x for x in items if not (id(x) in seen or seen.add(id(x)))]


def _holds_array(v) -> bool:
    if isinstance(v, xp.array):
        return True
    if isinstance(v, (list, tuple)):
        return any(_holds_array(x) for x in v)
    if isinstance(v, dict):
        return any(_holds_array(x) for x in v.values())
    return False
