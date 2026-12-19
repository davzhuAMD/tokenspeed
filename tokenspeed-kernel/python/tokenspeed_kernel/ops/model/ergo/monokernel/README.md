# Ergo decode monokernel

This directory holds the Ergo op: the post-attention half of each MoE decoder
layer as one launch. The design and its invariants are in
[`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md).
The general API, how a runtime seam calls the ops, and the steps to add a
model are in the
[Qwen4-Exp ops' README](../../qwen4_exp/monokernel/README.md). The gfx950
kernel, its stages and its placement are in
[`gfx950/monokernel/ergo/layer.py`](../../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/ergo/layer.py).

## The ops

Every launch runs on all 8 ranks of the TP8 group at once (the routed experts
EP8), and the ranks exchange values through the Iris symmetric heap
(`bases`). Attention runs on the regular path before the launch.

| Op | Packs or runs |
|---|---|
| `prepare_ergo_layer(max_rows, tensors, world, rank)` | Packs one layer of one rank from the regular modules' tensors (by role; the experts in checkpoint layout, read in place). Returns `None` when no kernel serves `max_rows` and `world` on this platform. |
| `ergo_layer_buffers(layer, max_rows, device)` | Allocates the buffers a launch hands on between its kernels (FFN input, int64 top-8, the route table of the rank's experts, the routes). One set serves every layer; allocate it once where persistent buffers belong (serving: the memory saver's `workspace` region) and pass it to every compile and decode. |
| `ergo_layer_compile(layer, *, ...)` | Compiles a launch for its operands without running it. A launch polls its peers for about a minute before it traps, so every rank compiles each launch shape before any rank launches it. |
| `ergo_layer_decode(layer, *, z, h, h_out, a_out, next_gain, scratch, step, bases, layer_index, chain, buffers, front)` | One step for the rows of one or more requests, up to 56 rows on gfx950 (a decode row each, or a DSpark verify's `chain` tokens). `z` is the rank's attention output, `h` / `h_out` its owned FP32 residual columns, `a_out` the next layer's whole BF16 input, normed with `next_gain`. It runs two launches around the regular path's EP8 expert projections (the split), which outpace the in-launch expert stages. The first launch also writes the projections' route table, so they run without a plan launch; the second normalizes and sums the routes as `expert_norm_combine` does, bit for bit. A layer prepared with `experts_in_launch` (MFMA-block weights, tiled scales) instead runs as one launch with the projections in it, the same bits. With `front` (an `ErgoFront`, at the rows in `layer.front_rows`) the second launch ends with the next layer's attention front instead of writing `a_out` (see below). |

**The next layer's front.** A layer packed with the next layer's attention
front (`prepare_ergo_layer`'s `next_front`: that layer's `wqkv` shard, its
q/k norm gains and its RoPE table) can end its launch with that layer's q, k
and v (`ErgoFront`), bit for bit the regular QKV projection and prologue's,
at the rows in `FusedDecodeLayer.front_rows`: on gfx950 5-16, where the
regular projection's decode GEMM splits K eight ways. The launch then writes
no `a_out`; the next layer writes k and v to its cache with
`PagedAttention.store_prepared` and attends. With `ErgoFront.cache` (that
layer's `PagedAttention.write_target`, a native BF16 or unit-scale FP8 cache)
the launch also writes k and v into their cache slots, and the next layer
attends without `store_prepared` (`--ergo-monokernel-kv-write`). The launch
rounds q, k and v once to the dtype each is read in, as the prologue's store
does, so the runtime folds while attention reads BF16 queries, or FP8
queries over an FP8 cache the launch writes (`front_folds`).

The caller owns the values that every launch of a step shares:

- The mailbox scratch buffer, of at least each packed layer's
  `scratch_pairs` int64 pairs, at the same offset of the Iris symmetric heap
  on every rank. Nothing clears it.
- The device step counter, which changes once per forward inside the CUDA
  graph. The launches of one forward alternate the parity of `layer_index`
  (the peer regions' copy), across forwards too: an even count of layers
  launches every step.

## Tests

- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_ergo_layer_gfx950.py`:
  the launch on 8 ranks against the regular path, stage by stage, both the
  test variant (parity check, stuck records) and the served one (through
  these ops).
- `test_ergo_layer_ops_gfx950.py` in the same directory: the packing. The
  served launch through the ops runs in `test_ergo_layer_gfx950.py`.
- `test_ergo_front_gfx950.py` in the same directory: the folded front's
  stages on one GPU against `mm` and `qk_norm_rope`, with `torch.equal`.
