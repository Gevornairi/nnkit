# nnkit

A from-scratch neural network toolkit with hand-written `forward` and `backward` passes, running on the Apple GPU (mlx), NVIDIA GPUs (cupy, CUDA) or CPU (numpy).

Built as the shared foundation for from-scratch paper implementations (`transformer-remastered`, `dino-remastered`, etc.).

## Installation

```sh
uv add git+https://github.com/Gevornairi/nnkit --tag vX.Y.Z --extra cuda
```

Replace `vX.Y.Z` with a release from the [changelog](#changelog) (the latest is at the top), and drop `--extra cuda` on a Mac. Pinning a tag keeps a project on a known version while `main` moves on.

For co-developing nnkit alongside a paper repo, point `[tool.uv.sources]` at a local checkout instead:

```toml
nnkit = { path = "../nnkit", editable = true }
```

## Backend

The backend is chosen from environment variables when `nnkit` is first imported:

| Variable | Values | Default |
| --- | --- | --- |
| `NNKIT_BACKEND` | `mlx`, `cupy`, `numpy` | `mlx` |
| `NNKIT_DTYPE` | `float32`, `float64` (NumPy or CuPy) | `float32` |

## Subpackages

- **`nnkit.base`**: Array backend (`mlx` / `cupy` / `numpy`) with helpers such as `scatter_add` and `top_k_indices`, `Module`, `Param`, `Buffer` (non-trainable state saved in checkpoints), `KVCache` (per-layer keys/values for incremental decoding), and attention masks (`padding_mask`, `causal_mask`, `chunked_causal_mask`, `sliding_window_mask`, `document_causal_mask` for packed sequences, `decoder_mask`), `no_grad()` (forward passes that keep no activations, for inference), and `compile_fn` (forward and backward passes under `mx.compile` on MLX, with parameters, gradients, buffers and the random state passed through each call; a no-op on NumPy and CuPy).
- **`nnkit.activations`**: `GELU` (exact, via `erf`), `SiLU`, `sigmoid`, `sigmoid_backward`, `softcap`, `softcap_backward` (logit soft-capping), `softmax`, `log_softmax`, `softmax_backward`.
- **`nnkit.layers`**: `Linear` (optional bias), `CosineLinear` (cosines to unit class centres, for margin losses), `Embedding` (optional √d scaling), `Dropout`, `L2Norm` (unit length), `RMSNorm` (optional gain), `RoPE`, `SwiGLUFeedForward`, `TiedProjection` (output logits from an `Embedding`'s table), `MoEFeedForward` (shared + top-k routed experts, sigmoid gating on the expert output or, as in Llama 4, its input, bias-based load balancing, sparse dispatch), `MultiHeadAttention` (with GQA/MQA, KV-cached decoding, QK-Norm with or without a learned gain, iRoPE temperature scaling, differential attention, gated attention, ViT-style q/v/o biases, and a per-head `max_score` for monitoring logit growth), `EncoderLayer`, `DecoderLayer`. For vision transformers: `PatchEmbedding` (channels-last image to row-major patch tokens), `Conv2d` (channels-last convolution with any kernel, stride and zero padding, as im2col and a matmul, on every backend; the same weight layout as `PatchEmbedding`), `RoPE2D` (DINOv3 axial 2-D RoPE, prefix tokens unrotated, box jitter via `set_grid`), `LayerNorm`, `BatchNorm` (batch statistics in training, running statistics in eval, saved as buffers), `LayerScale`, `DropPath` (stochastic depth), `GELUFeedForward`. For detection: `DeformableAttention` (single-scale deformable cross-attention, as in LW-DETR's decoder: a few bilinearly sampled points per head around a reference point or box).
- **`nnkit.losses`**: `LabelSmoothingLoss`, `arcface_loss` and `AdaFaceLoss` (margin losses on cosines, for recognition heads), `z_loss` (keeps the softmax normaliser near 1), `soft_cross_entropy` (DINO/iBOT self-distillation), `koleo_loss` (KoLeo feature spreading), `gram_loss` (DINOv3 Gram anchoring), `GRPOLoss` with `group_advantages` and `token_logp` (group-relative policy optimisation, with an optional KL penalty to a frozen reference model), `sigreg_loss` with `random_directions` (LeJEPA's sketched isotropic Gaussian regulariser; `groups` for LeVJEPA's per-group directions), `view_invariance_loss` (LeJEPA's prediction term). For detection: `sigmoid_bce` (per-class, with soft targets, weights and a mask for unlabelled classes), `sigmoid_focal_loss`, `box_l1_loss`, `giou_loss`.
- **`nnkit.optimisers`**: `AdamW` (with global-norm gradient clipping), `Muon` (orthogonalised momentum for weight matrices, with `newton_schulz` and `split_muon_params`; optionally Polar Express's per-step quintics, `polar_express`), both with optional cautious weight decay (`cautious_wd`), `CosineSchedule`, `NoamSchedule`, `WSDSchedule` (warmup, stable, short decay).
- **`nnkit.training`**: `Prefetcher` (builds batches on a background thread from any `make_epoch(rng)` function), `packed_batches` (language-model windows cut from a packed `doc EOS doc EOS ...` token stream, with `document_ids` for `document_causal_mask`), `save_checkpoint` / `load_checkpoint` (model, optimizer state and arbitrary metadata in one `.npz`), `read_checkpoint_metadata`, `sample_batch` (batched temperature sampling from a KV-cached model), and self-distillation teachers: `ema_update` (EMA teacher), `sinkhorn_knopp` (balanced teacher targets).

## Gradient Check

```sh
# Central finite differences in float64 on CPU
NNKIT_BACKEND=numpy NNKIT_DTYPE=float64 uv run python -m tests.gradcheck
# Central finite differences in float64 on an NVIDIA GPU
NNKIT_BACKEND=cupy NNKIT_DTYPE=float64 uv run python -m tests.gradcheck

# MLX autodiff on Apple GPU
uv run python -m tests.gradcheck

# Checkpoint round trip and prefetcher
uv run python -m tests.training_check

# KV-cached decoding matches the uncached forward
uv run python -m tests.cache_check

# Attention mask patterns
uv run python -m tests.mask_check

# RoPE2D, patch order, Conv2d against a loop convolution, Sinkhorn-Knopp, EMA, DropPath, GELU, KoLeo and SIGReg properties
uv run python -m tests.vision_check

# Packed-stream batching for language models
uv run python -m tests.packing_check

# Optimisers and learning-rate schedules
uv run python -m tests.optim_check

# Deformable attention and the detection losses (gradients, sampling, compile_fn)
uv run python -m tests.detection_check
NNKIT_BACKEND=numpy NNKIT_DTYPE=float64 uv run python -m tests.detection_check

# no_grad keeps no activations and changes no output (train and eval mode)
uv run python -m tests.no_grad_check

# compile_fn gives the plain results and leaves no stale state (MLX)
uv run python -m tests.compile_check

# BatchNorm: statistics, running statistics, modes, checkpoints and compile_fn
uv run python -m tests.batchnorm_check
NNKIT_BACKEND=numpy NNKIT_DTYPE=float64 uv run python -m tests.batchnorm_check

# KoPE: phase rotation in attention, the Kuramoto step and phase mixing
uv run python -m tests.kope_check
NNKIT_BACKEND=numpy NNKIT_DTYPE=float64 uv run python -m tests.kope_check
```

## Changelog

Every release is a git tag. Newest first; **Changed** marks behaviour that code built on an earlier version may notice.

### v0.22.0 (2026-12-22)

- Margin losses for recognition heads (ommata's face head, R8 step 4), new, nothing else changed. `layers.CosineLinear(d_in, n_classes)`: cosines between the unit-length inputs and the unit-length columns of its weight, with its backward through both normalisations; `norms` keeps the inputs' lengths. `losses.arcface_loss(cos, labels, scale=64, margin=0.5)` (Deng et al., CVPR 2019): the true class's logit `s cos(theta + m)`, and past `theta = pi - m` InsightFace's fallback `cos(theta) - m sin(m)`, so a badly wrong sample still gets a gradient. `losses.AdaFaceLoss(scale=64, margin=0.4, h=0.333, t_alpha=0.01)` (Kim et al., CVPR 2022; its code MIT): the true class's `s (cos(theta - m z) - (m z + m))`, `z = clip(h (|f| - mu) / (sigma + eps), -1, 1)` from the feature norm against the batch norms' running mean and standard deviation (moved first in each training call; 20 and 100 at the start; `state` / `load_state`); z = -1 is ArcFace, 0 CosFace; the target angle clipped to [eps, pi - eps] without a gradient there. Both return the mean loss and its gradient w.r.t. the cosines. Checked: `tests/margin_check` (both losses against their formulas written out, AdaFace's ArcFace and CosFace ends, the running statistics, central-difference gradients in float64 either side of ArcFace's fallback and at AdaFace's clipped angles, `CosineLinear`'s output, norms and both gradients) on NumPy float32 and float64 and MLX; ten broken versions each caught.

### v0.21.0 (2026-12-22)

- `Muon(..., polar_express=False)` and `newton_schulz(..., polar_express=False)`: Polar Express (Amsel, Persson, Musco & Gower, arXiv 2505.16932; its code MIT), a minimax-optimal odd quintic per Newton-Schulz step in place of the fixed `(3.4445, -4.7750, 2.0315)`, the same matmuls. The coefficients are the paper's Appendix A table (`POLAR_EXPRESS_RAW`, fitted to singular values in [1e-3, 1]; steps past the table repeat the last, Newton-Schulz's own quintic), with its safety factor on all but the last (`a / 1.01, b / 1.01**3, c / 1.01**5`, `POLAR_EXPRESS_COEFFS`) and the input divided by its Frobenius norm times 1.01, as the paper's code does. After 5 steps, singular values above 1e-3 of the input's Frobenius norm end in about [0.84, 1.12], where the fixed quintic leaves them in about [0.47, 1.20]; on matrices with spread spectra the update's spectral distance from U V^T roughly halves. Off (the default), both are unchanged, bit for bit (Muon and AdamW, 6 steps, float32 and float64 and MLX, against v0.20.0). Checked: `tests/optim_check`'s `check_polar_express` (the table recomputed from the paper's algorithm, rows 1-6 within 1e-13 relative; the safety factor; the iteration against a float64 write-out, wide, tall and square, 5 and 10 steps; closer to U V^T than the fixed quintic; Muon's step with it); eight broken versions each caught. On MLX, float32 matmuls sit ~1e-3 from a float64 reference for either iteration, Polar Express's first quintic amplifying it 2-3 times (the paper runs it in bfloat16).

### v0.20.0 (2026-12-21)

- `Muon(..., cautious_wd=False)` and `AdamW(..., cautious_wd=False)`: Cautious Weight Decay (Chen et al., arXiv 2510.12402), the decay applied only where the update and the weight agree in sign, `x -= lr * (u + weight_decay * (u * x >= 0) * x)` entry by entry, `u` Muon's orthogonalised update or Adam's `m_hat / (sqrt(v_hat) + eps)`; the same `weight_decay`, and AdamW still decays only 2+-dim parameters. The mask is `optimisers.muon.cautious`. Off (the default), both optimizers are unchanged, bit for bit (Muon and AdamW with clipping and decay, 6 steps, float32 and float64, against v0.19.0). Checked: `tests/optim_check`'s `check_cautious_wd` (Muon and AdamW, wide and tall, against the rule written out; where the signs disagree the weight moves by the update alone; nothing to mask at `weight_decay` 0; a zero update decays; AdamW's 1-D parameters undecayed); five broken versions each caught.
- **Changed:** `BatchNorm`, `LayerNorm` and `RMSNorm` (with a gain) refuse an input whose last axis isn't `d_model`, with a `ValueError` naming the layer, the size expected and the input's shape. A last axis of 1 used to broadcast silently against the per-feature statistics and parameters (`BatchNorm(8)` on (10, 1) filled all 8 running statistics with one value); other wrong sizes already failed. `RMSNorm` without a gain has no per-feature parameter and still takes any size. Checked: `tests/batchnorm_check` (the wrong sizes, both modes) and the new `tests/norm_check`.

### v0.19.0 (2026-12-09)

- `BatchNorm(d_model, eps=1e-5, momentum=0.1, affine=True)`: per-feature normalisation over every axis but the last, so (N, d) and (B, T, d) inputs both work. Training mode uses the batch's statistics and moves the running statistics by `momentum`, the variance unbiased, as PyTorch's `BatchNorm1d` does; eval mode uses the running statistics and updates nothing. The update happens in every training-mode forward, `no_grad` included, so a recompute should call the layer once. The running statistics are `Buffer`s: `state` saves them, `load_state` restores them and `compile_fn` carries them. The backward is hand-written for both modes. Checked: `gradcheck` (affine or not, training and eval), and `tests/batchnorm_check` (the statistics and running updates written out in NumPy, eval, `no_grad`, checkpoints, refused inputs, `compile_fn` on MLX).

### v0.18.0 (2026-12-08)

- `sigreg_loss(..., groups=1)`: with `groups` > 1 each batch's rows are split into that many equal groups in order, each projected on its own random directions (`directions` then (groups, d, n_slices)), and the characteristic function is averaged over the whole batch before the penalty: LeVJEPA's distributed SIGReg, where each GPU draws its own directions (Liu et al., arXiv 2612.06223, Eq. 3 and Appendix C), on one device. The target is still N(0, I); the spread of the discrepancy between directions weighs 1 / groups as much. `groups=1` (the default) is unchanged, bit for bit. Checked: `gradcheck` (3 groups), and `vision_check` against the statistic written out, equal to the shared form when every group has the same directions, a collapse test and bad group counts refused.

### v0.17.0 (2026-12-04)

- `Conv2d(c_in, c_out, kernel=3, stride=1, padding=kernel // 2, bias=True)`: channels-last 2-D convolution written as im2col (the kernel's shifted, strided views concatenated along channels) and a `Linear`, so it runs on MLX, CuPy and NumPy alike; the backward puts each view's gradient back onto its strided positions and returns the input's gradient. Weights are (kernel² · c_in, c_out) in `PatchEmbedding`'s order, so kernel = stride = p without padding is a patch embedding. `out_size(h, w)` gives the output map's size.
- `gradcheck` covers six kernel, stride and padding cases with the image's gradient, `vision_check` compares it with a direct loop convolution and with `PatchEmbedding`, and `no_grad_check` and `compile_check` include it.

### v0.16.0 (2026-12-02)

- KoPE (Kuramoto oscillatory phase encoding), off by default: `MultiHeadAttention.forward(phases=...)` rotates queries, keys and (with `phase_values`, the default) values by per-token phases instead of RoPE, and `backward_phases` returns their gradient too (`backward` keeps its two-value return and raises after such a forward). `KuramotoCoupling` and `KuramotoStep` move the phases between layers, `PhaseMix` mixes them per head, and `RoPE2D.phases()` gives the starting phases.
- `_phase_cache` joins `CACHE_ATTRS`, so `drop_caches` and `compile_fn` clear it.
- `tests/kope_check` checks every gradient, the exact properties and `compile_fn`.

### v0.15.1 (2026-12-02)

- A backward after `Module.drop_caches()` now raises for `Dropout` and `DropPath` even when their last forward was the identity (eval mode, `p = 0`); before, it returned `dy`. Their identity marker now lives in `_mask`, so `drop_caches` clears it.
- `compile_fn` resets non-array state after each call too (dropout's identity marker, `PatchEmbedding`'s input shape), so a `DropPath` backward outside the compiled call raises instead of silently returning `dy` after a switch between train and eval graphs.
- `MultiHeadAttention`'s docstring says to run KV-cached decoding under `no_grad`.
- `compile_check` and `no_grad_check` cover both cases.

### v0.15.0 (2026-12-02)

- `no_grad` now covers the places inference still kept activations:
  - `Dropout` and `DropPath` keep no mask under `no_grad`, so train-mode inference (rollouts, MC dropout) no longer holds attention-sized dropout masks.
  - `MoEFeedForward` experts that get no tokens drop the caches an earlier forward left, and sparse dispatch keeps no per-expert inputs and outputs under `no_grad`.
  - `PatchEmbedding` keeps no input shape under `no_grad`.
  - `sample_batch` runs `step` under `no_grad`, so prefill and decoding keep no activations.
  - A KV-cached attention forward keeps no gate cache.
- `Module.drop_caches()` frees every backward cache in a module tree; `CACHE_ATTRS` lists the attributes it clears.
- **Changed:** `Dropout` / `DropPath` `backward` raises after a `no_grad` forward or with no forward, like every other layer, instead of returning `dy`. An identity forward (eval mode, `p = 0`) still passes `dy` through.
- **Changed:** forwards under `no_grad` no longer add to `MoEFeedForward.load`.
- `tests/no_grad_check.py` runs the dropout layers in train mode and covers `PatchEmbedding`, unrouted MoE experts and `sample_batch`.

### v0.14.0 (2026-12-01)

- `DeformableAttention`: single-scale deformable cross-attention, as in LW-DETR's decoder: a few bilinearly sampled points per head around a reference point or box.
- Detection losses: `sigmoid_bce` (per-class, with soft targets, weights and a mask for unlabelled classes), `sigmoid_focal_loss`, `box_l1_loss`, `giou_loss`.
- `tests/detection_check.py`: gradient checks, sampling against its definition, and `compile_fn`.

### v0.13.0 (2026-12-01)

- `compile_fn(fn, *modules)`: forward and backward passes under `mx.compile`, traced once per input shape and mode. Parameters, gradients, buffers, declared call inputs (RoPE tables) and MLX's random state go in; gradients, buffers, declared call outputs (`max_score`, MoE `load`) and the random state come out. Train/eval and `no_grad` each get their own graph. A no-op on NumPy and CuPy.
- Arrays a trace leaves on layers are reset to `None`, and `set_grid()` or `seed()` inside a compiled function raise.
- On an M1 Max, a ViT-S training chunk runs 1.20x faster and `no_grad` inference at 224 px 1.5x faster, with the same results.
- `tests/compile_check.py`.

### v0.12.0 (2026-12-01)

- `no_grad()` and `grad_enabled()`: forwards inside `with no_grad():` store nothing for backward and drop caches left by an earlier forward. Outputs are unchanged; a backward afterwards raises.
- **Changed:** `MultiHeadAttention.attn_weights` is `None` after a forward under `no_grad`.
- `tests/no_grad_check.py`.

### v0.11.0 (2026-11-12)

- `MultiHeadAttention.max_score`: each head's largest unmasked score from the last forward, for monitoring the logit growth that QK-Norm caps at √d_k.
- Gradient check for a ViT block with differential attention and `RoPE2D`.

### v0.10.0 (2026-11-12)

- LeJEPA losses: `sigreg_loss` with `random_directions` (pushes each batch of embeddings towards an isotropic Gaussian with the sliced Epps-Pulley statistic) and `view_invariance_loss` (pulls every view towards the global views' mean).

### v0.9.0 (2026-11-12)

- Vision layers: `PatchEmbedding`, `RoPE2D` (DINOv3 axial 2-D RoPE), `LayerNorm`, `LayerScale`, `DropPath`, `GELUFeedForward`, `GELU`.
- An optional bias on `Linear`, and q/v/o biases on `MultiHeadAttention`.
- Self-distillation: `soft_cross_entropy` (DINO/iBOT), `koleo_loss`, `gram_loss`, `ema_update`, `sinkhorn_knopp`.
- CuPy backend for NVIDIA GPUs (`NNKIT_BACKEND=cupy`), with a `cuda` extra.
- `tests/vision_check.py`.

### v0.8.0 (2026-11-02)

- `KVCache` and `MultiHeadAttention.forward(..., kv_cache=...)` for incremental decoding; `RoPE.forward(x, offset)`. A cached forward saves nothing for backward.
- `sample_batch`: batched temperature sampling from a KV-cached model, greedy at temperature 0.
- GRPO: `GRPOLoss` (with an optional k3 KL penalty to a frozen reference), `group_advantages` (GRPO, or Dr. GRPO with `scale_std=False`), `token_logp`.
- `tests/cache_check.py`.

### v0.7.0 (2026-10-27)

- Packed-stream batching for language-model pretraining: `window_starts`, `packed_batch` / `packed_batches`, and `document_ids` for `document_causal_mask`.
- `tests/packing_check.py`.

### v0.6.0 (2026-10-26)

- `Muon` optimiser (Newton-Schulz orthogonalised momentum, scaled to match AdamW's update RMS) with `split_muon_params`.
- `WSDSchedule`: warmup, stable, then a short linear or 1 − √ decay.
- `z_loss`: keeps the softmax normaliser near 1.
- Gated attention: `MultiHeadAttention(gate="elementwise" | "headwise")`.
- `tests/optim_check.py`.

### v0.5.0 (2026-10-22)

- Masks: `chunked_causal_mask`, `sliding_window_mask`, `document_causal_mask`.
- `Embedding(scale=False)` and `TiedProjection` (output logits from the embedding table, sharing its gradient).
- `MoEFeedForward(gate_input=True)`: Llama 4's gating on the expert input.
- `tests/mask_check.py`.

### v0.4.0 (2026-10-20)

- `MoEFeedForward`: shared + top-k routed experts, sigmoid gating, optional gate normalisation, bias-based load balancing (`update_bias`), sparse dispatch with `dispatch="dense"` as the reference.
- `Buffer` (non-trainable state saved in checkpoints), `Module.buffers()` and `Module.modules()`, `top_k_indices`.
- `sigmoid` / `sigmoid_backward` and `softcap` / `softcap_backward` (logit soft-capping).
- **Changed:** `load_state` checks parameter and buffer counts and shapes separately and rejects mismatched architectures; checkpoints without buffers still load.

### v0.3.0 (2026-10-20)

- `MultiHeadAttention`: QK-Norm (after RoPE without a gain, before RoPE with `qk_norm_gain`), Llama 4's NoPE temperature scaling (`attn_scale_alpha` / `attn_scale_floor`), and differential attention (`diff_attn`, with `diff_lambda_init`).
- `RMSNorm(gain=False)` and `L2Norm`; `EncoderLayer` / `DecoderLayer` pass `qk_norm` through.

### v0.2.0 (2026-10-19)

- `nnkit.training`: `Prefetcher` (batches on a background thread, producer errors re-raised), `save_checkpoint` / `load_checkpoint` / `read_checkpoint_metadata` (model, optimizer state and metadata in one `.npz`).
- `tests/training_check.py`.

### v0.1.0 (2026-10-19)

- First release: MLX / NumPy backend, `Module`, `Param`, attention masks (`padding_mask`, `causal_mask`, `decoder_mask`).
- `SiLU`, `softmax`, `log_softmax`; `Linear`, `Embedding`, `Dropout`, `RMSNorm`, `RoPE`, `SwiGLUFeedForward`, `MultiHeadAttention` (GQA/MQA), `EncoderLayer`, `DecoderLayer`.
- `LabelSmoothingLoss`; `AdamW` (global-norm clipping), `CosineSchedule`, `NoamSchedule`.
- `tests/gradcheck.py`.
