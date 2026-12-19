# Ergo decode monokernel

These kernels run the post-attention half of one Ergo MoE decoder layer as one
persistent launch per rank of a TP8 group (attention TP8, routed experts EP8,
shared expert TP8), for the rows of a decode step: one decode row each, or
the consecutive tokens of a DSpark verify (`Plan.chain`). The row count is a
compile-time parameter: up to 56 rows for the split's launches (eight
DSpark-6 verifies, `MAX_ROWS`), 16 for the single launch, whose in-launch
expert stages serve no more (`LAYER_MAX_ROWS`). Attention runs on the
regular path before the launch. They use the building blocks in
[`../README.md`](../README.md), which also gives the launch contract and the
rules for writing a stage.

## Kernels

| Kernel | Layer |
|---|---|
| `gluon_ergo_layer_gfx950` | The post-attention half of an MoE layer, sliding or global: the two halves are the same. One kernel runs any of the plans below; it skips the stages its plan lacks. |

`layer.py` holds the kernel, its plans and their launchers, and the packing
(`pack_layer`):

| Plan | Launcher | Stages |
|---|---|---|
| `layer_plan` | `launch_gluon_ergo_layer_gfx950` | The whole half in one launch, the experts included. |
| `front_plan` | `launch_gluon_ergo_layer_front_gfx950` | The split's front: o_proj through the shared expert's up projection, then the FFN input and the top-8 copied out (`handoff.py`). |
| `back_plan` | `launch_gluon_ergo_layer_back_gfx950` | The split's back: for a layer packed with `experts_in_launch` first the rank's expert projections (`xroutes.py`), then the shared down projection, this rank's routed local sum of the experts' routes put to its owners, the FFN boundary; then `a_out`, or with `fold_front` the next layer's attention front (`front.py`). |
| `fused_plan` | `launch_gluon_ergo_layer_fused_gfx950` | The half in one launch for a layer packed with `experts_in_launch`: the front's stages up to the shared expert's up projection and rplan's route table, the expert projections (`xroutes.py`, which wait for the FFN input in `xin` and rplan's flag), then the back's stages. |

Serving runs the split: `tokenspeed_kernel/ops/model/ergo/monokernel/`
registers `prepare_ergo_layer`, `ergo_layer_compile` and `ergo_layer_decode`.
The decode op runs the front launch, the regular path's EP8 expert
projections (`relu2_moe_routes`), then the back launch. Those projections
outpace the in-launch expert stages. The packing records the order of the
experts' E8M0 scales (`expert_scale_layout`): checkpoint rows, or the
regular path's tiled blocks (`Relu2ScaleLayout.TILES`, served with
`--ergo-expert-scale-tiles`), which both the split's projections and the
in-launch expert stages read. It also records the order of the packed
weights (`expert_weight_layout`): checkpoint rows, or MFMA blocks
(`Relu2WeightLayout.BLOCKS`, served with `--ergo-expert-weight-blocks`),
which the split's projections read and the single launch's in-launch
expert stages refuse. The back launch's `rsum` normalizes and
sums the routes as `expert_norm_combine` does, bit for bit, on 8 tasks a row
rather than that kernel's one program a row. The two launches share the
layer's tag and peer copy. Every plan lays the scratch out alike, so the back
launch reads what the front launch wrote.

A layer packed with `experts_in_launch` (served with
`--decode-monokernel-experts-in-launch`, which needs the MFMA-block weights)
serves as one launch with the projections in it instead (`fused_plan`;
`xroutes.py`): the same
16-row tiles, MFMA chains and K order as `gluon_relu2_moe_routes_gfx950`, so
the routes are its bits. It reads the weights in `Relu2WeightLayout.BLOCKS`
order straight into the MFMA operand registers (the K loop of
`gluon_relu2_moe_routes_blocks_gfx950`) and the scales in TILES order. The
split then takes two launches a layer instead of four, and the fused launch
one: there the projections start once rplan's table is up, inside the launch
that computed it.

## Stages

In plan order; each module's docstring gives the details.

| Stage | Module | Work |
|---|---|---|
| code | `code_warm` | Read the launch's own code into every XCD's L2. |
| oproj | `oproj` | The rank's o_proj slice of the attention output `z` (global memory), BF16 partials put to each owner's `red`. |
| bnd1, bnd2 | `attn_boundary` | AR1 in rank order, the post-attention norm, the gated FP32 residual, the FFN-input norm (one exchange of partial sums), then the FFN input as words + flags in every rank's `xin` / `xflag`. |
| router, topk | `route` | The replicated router over 8 slices of `xin`, then the top-8 of every row into `route`. |
| shu, sha, shd | `shared` | The TP8 shared expert: up, ReLU², down; FP32 partials to each owner's `red2` (kind 0). |
| eup, edown, ecomb | `experts` | The rank's 32 EP8 experts: up GEMV + ReLU², down GEMV, per-expert norm, weighted FP32 sum to each owner's `red2` (kind 1). A rank with no local route puts zeros. |
| fb1, fb2, fb3 | `ffn_boundary` | AR2/AR3 in rank order, the shared norm, the post-FFN norm, the gated residual (`h_out`) and the next layer's input norm (two exchanges of partial sums); the next input as words + flags in every rank's `xnext` / `nflag`. |
| xout | `ffn_boundary` | Copy every owner's part of the next input into `a_out` once its flags are up. |
| qkv | `front` | Instead of xout, at 5-16 rows: the next layer's QKV projection over owner `s`'s K slice of `xnext` (task `8 h + s`, one MFMA chain, one split of the regular decode GEMM; its weight loads wait for this rank's shd). Each head's last arriving task (an arrival counter) then runs the head's split-order sum, per-head norm and RoPE as the prologue runs them, into `q` / `k` / `v`. |
| xcopy, rplan, rsum | `handoff` | The split's hand-offs: the FFN input and the route table out to tensors (front); the routed local sum of the experts' routes (`expert_norm_combine`'s, bit for bit) into the owners' `red2` kind 1 (back), with each row's top-8 read from the front launch's `route` pairs. After in-launch projections rsum first polls every CTA's `xdnd` flag and reads the routes past the caches. |
| xup, xdown | `xroutes` | In the back launch with `experts_in_launch`, before shd: each CTA loops over its share of the (tile, column block) tasks of the up, then the down projection. An up task stores its ReLU² rows write-through and raises its `xupf` flag; a down task polls its tile's 32 up flags, reads the activations past the caches and stores its routes write-through. A CTA raises its `xdnd` flag after its down tasks. |

`red` and `red2` are declared once in the plan. Every value passes from stage
to stage through mailbox puts and polls. The split's plans hold no regions of
the single launch's expert stages, and that launch's plan none of xroutes'.

**Rows past 16.** A row computes the same bits at any row count. The GEMV
stages (oproj, router, shu, shd) multiply 16-row MFMA blocks of the rows on
the same weight tiles, in the same K order (`bf16.gemv`); their activation
rows take `2 KiB` of LDS each (130 KiB at 56 rows). The stages that split a
row in 8 column blocks or owner ranks (bnd, fb, xcopy, xout) run two of them
a task past 32 rows (`layer._blocks`): they stay in one round of tasks, and
a row's blocks share one exchange. rsum keeps one owner a task and runs in
two rounds past 32 rows (a CTA runs tasks `task + i * 256` one after
another); it polls nothing. rplan's route scan keeps consecutive routes in
each thread's registers, so it runs once per level, not once per register.

## Contract

- Rank `r` owns hidden columns `1024 r ..`. The launch reads each row's
  attention output of the rank's 8 heads (`z`, BF16 `[rows, 1024]`) and its
  owned FP32 residual (`h`, `[rows, 1024]`). It writes the owned FP32
  residual after the layer (`h_out`) and the next layer's whole BF16 input
  (`a_out`, `[rows, 8192]`), normed with the next layer's input gain. A back
  launch that folds the next layer's front writes that layer's `q`
  (`[rows, 1024]`), BF16 `k` and `v` (`[rows, 128]`) instead of `a_out`
  (`FrontOutputs`; its weights in `LayerWeights.front`, `pack_front`). It
  folds only at `FRONT_FOLD_ROWS` (5-16), where the regular QKV GEMM
  (`gluon_mm_a16w16_medium_gfx950`) splits K eight ways in 1024-wide
  slices, so q, k and v are its and the prologue's bits. With
  `FrontOutputs.cache` (`FrontCache`, compile-time `FRONT_KV`) the key and
  value heads also store their rows into the next layer's cache slots,
  addressed as the GQA prologue's store addresses them. `q` and the cache are
  BF16, or E4M3 under a unit-scale FP8 cache (whose decode reads FP8
  queries): each store rounds once from the FP32 norm and rotation (the
  value head from its BF16 GEMM output) as the prologue's store converts
  them, so an FP8 `q` requires the cache write (`store_prepared` would
  convert BF16 k and v rows a second time).
- The mailbox tag is `step * 64 + layer + 1`. The peer regions' copy is
  `layer & 1`. Layers 1 to 62 launch every step (an even count), so the copy
  alternates from one launch to the next, across steps too.
- The step counter is a device tensor and the layer index a runtime argument:
  one binary per (rows, chain) serves every layer, and the decode graph
  captures the launches.
- The launcher's docstring lists every operand.

## Placement

`BASES` in `layer.py` is the first cut:
- o_proj runs on CTAs 0-127 and the boundary tasks from CTA 128, so their
  polls do not wait behind o_proj's weight streams.
- The router and the shared expert's up projection issue their weight loads
  on o_proj's CTAs while the boundary runs.
- A top-8 CTA issues its shu task's weight loads before the top-8: they land
  while it waits for the logits, so its shu task, the shared expert's last,
  waits only for `xin`.
- The experts run in rounds over the whole grid.

A trace of a steady-state launch (a graph of back-to-back launches with cold
weights) shows where to move a stage. At 7 rows the front, through the
top-8, ends about 20 µs in. Under EP8 the launch then waits for the rank
with the most local routes.

## Tests and benchmarks

- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_ergo_layer_gfx950.py`
  runs on 8 ranks and checks each stage against the regular path:
  - the single launch with the parity check and stuck records, the served
    split through the ops, and the vendor split, up to 56 rows for the split;
  - back-to-back launches, bit for bit;
  - a rank with no routes, at 7 and 56 rows;
  - the split with the experts in its back launch, with and without the
    fold, past 16 rows, and on a rank with no routes, bit for bit the
    regular projections' routed partials;
  - the served op at 1 to 56 rows after one compile each: no compile, and
    every row bit for bit the 56-row launch's.
- `tokenspeed-kernel/benchmarks/amd/gfx950/ergo/monokernel/layer_bench.py`
  times the single launch, the split and the regular chain on 8 ranks with
  cold weights. `--routing FILE --sample k` replays recorded production
  routing; `--from-rows N` takes the first rows of recorded steps of `N`
  rows. `split_trace.py` prints the split's stage timeline from the
  launches' trace stamps (`--experts-in-launch` for xroutes). `front_bench.py`
  times the split followed by the next layer's regular front (the QKV GEMM
  and the prologue) against the folded one (the prologue's K/V write only),
  in ABBA rounds. `xroutes_bench.py` times the folded split around the
  regular projections against the one with the projections in its back
  launch, in ABBA rounds, after checking that both give the same bits.
- `test_ergo_front_gfx950.py` runs the qkv stage (with the heads' steps) on one GPU
  against `mm` and `qk_norm_rope` with `torch.equal`, and under an FP8
  cache against `gqa_prologue`'s FP8 query and cache bytes; the 8-rank file
  checks the folded front of the split and the served op, both caches.
