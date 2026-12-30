# BM1690E benchmark design

The suite runs the same inputs on TPU-Kernel and RV Tensor (RV). Each backend
compiles its own device program through the [shared engine](../operators/common.py).
Both programs must match the same PyTorch CPU reference before the runner
accepts a latency measurement.

[Run the suite](../README.md) · [Workload catalog](../catalog/README.md) ·
[Published results](EVALUATIONS.md)

## Workload selection

The [manifest](../catalog/workloads.jsonl) records each case's dimensions,
precision, and origin. Shapes from [FlashInfer-Bench, §3.2](https://arxiv.org/html/2601.00227v1#S3.SS2) cover matrix
sizes, sequence lengths, and head counts seen in inference traces.
[DeepBench](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h) provides convolution shapes. The suite generates the tensor
values locally from fixed seeds.

Controlled cases vary one parameter at a time. For example, a GEMM sweep
keeps the weight matrix fixed and changes the number of input rows. Other
cases exercise partial tiles, partially filled cache pages, repeated indices,
and odd numbers of packed weights. The [definitions](../catalog/definitions.json)
specify the tensor layouts, supported precisions, and source revisions.

## What each operator measures

### Dense and quantized operators

- **[Matrix multiplication](../operators/gemm.py)** varies the row count,
  reduction length, and tile boundaries. The kernel loads tiles directly
  from the input matrices, accumulates in FP32, and writes valid rows and
  columns to the final output. Four shapes compare two reduction tile sizes.
  See the [Roofline model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) for the relationship between data movement
  and arithmetic intensity.
- **[RMSNorm and residual addition](../operators/norm.py)** sweep row counts
  at fixed width and include widths with a partial final tile. The kernel
  computes the sum of squares, reciprocal root mean square, and weighted
  result in FP32. The fused variant first adds the residual in FP32 and
  returns both the normalized output and the updated residual in the input
  precision. Both variants use shapes from the [FlashInfer reference](https://github.com/flashinfer-ai/flashinfer/blob/74fb3fb8a64cd36b8f4452a5ef1a7f865eef013e/flashinfer/trace/templates/norm.py).
  See [RMSNorm](https://arxiv.org/abs/1910.07467).
- **[SwiGLU feed-forward network](../operators/ffn.py)** varies token count
  and includes the intermediate width from [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json). One kernel
  computes the gate and up projections, [SwiGLU activation](https://arxiv.org/abs/2002.05202), and down
  projection. Intermediate activations stay in local memory.
- **[W4A16 matrix multiplication](../operators/w4a16.py)** varies the
  quantization group size for a fixed matrix shape. An odd reduction length
  tests the last packed byte. The device reads packed weights, zero points,
  and FP16 scales, assembles the parameters, unpacks and dequantizes the
  weights, and computes the product. TPU-Kernel adds the group results
  explicitly. RV accumulates them in the matrix multiplication. See [AWQ](https://arxiv.org/abs/2306.00978).
- **[2D convolution](../operators/conv2d.py)** covers different window sizes,
  strides, groups, and partial channel tiles. The runner allocates two device
  workspaces before launch. The kernel pads the input, reorders weights,
  extracts strided windows, accumulates each group in local memory, and writes
  the NCHW output.

### Attention and indexing

- **[Grouped-query attention (GQA) prefill](../operators/gqa_prefill.py)**
  holds the query head count fixed while varying the number of key/value
  heads. The kernel maps each query head to its key/value head, computes
  scaled dot products, applies softmax, and accumulates the weighted values.
  Causal cases align the queries with the end of the key sequence. The device
  builds the mask from each query position and the prefix length.
  See [GQA](https://aclanthology.org/2023.emnlp-main.298/) and [PyTorch scaled dot product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
- **[Paged GQA decode](../operators/paged_device.py)** varies page size,
  physical page order, and per-request cache length. The kernel reads valid
  key/value rows through the page table and updates the running maximum,
  softmax denominator, and weighted output for each tile. See [PagedAttention](https://arxiv.org/abs/2309.06180).
- **[Multi-head latent attention (MLA) decode](../operators/paged_device.py)**
  varies cache length at fixed latent and positional widths. The kernel adds
  and scales the two dot products, applies softmax over valid rows, and
  computes the weighted sum of the latent vectors. See [DeepSeek-V2, §2.1](https://arxiv.org/html/2405.04434v5#S2.SS1).
- **[Compressed sparse attention (CSA) decode](../operators/csa.py)** compares
  a full search, a search over supplied candidates, and reuse of supplied
  row IDs. Attention combines selected rows and the local window. Each
  head has an extra score that contributes only to the softmax denominator.
  See [DeepSeek-V4.1-Flash, §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3), the [indexer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/4dd75a8b448d95ae8e284d5c5a1e4b8808bd583b/inference/model.py), and the
  [attention kernel](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/4dd75a8b448d95ae8e284d5c5a1e4b8808bd583b/inference/kernel.py).
- **[MiniMax Sparse Attention (MSA) prefill](../operators/msa.py)** compares
  blocks of 64 and 128 tokens and tests partially visible blocks. The kernel
  reserves the query's block, ranks earlier blocks by their maximum indexer
  score, and pads unused slots with `-1`. It reads only selected history and
  the visible prefix of the current block. When all visible blocks fit, the
  kernel skips ranking. See [MSA, §3](https://arxiv.org/html/2606.13392v2#S3) and the [block selection tests](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/tests/smoke/test_sparse_topk_forced.py).
- **[Row gather](../operators/gather.py)** compares sequential reads, random
  reads across the table, and repeated reads from the first 64 rows. The
  host checks bounds before timing. The device uses the supplied indices
  directly.

For both paged operators, the host checks page table and length shapes, data
types, request lengths, and active page IDs before timing. The device resolves
the original page table and reads only valid tokens on the last page.

Both sparse attention kernels use [device Top-K](../../tilelang/language/customize.py)
when selection requires ranking. Ties favor the lower ID. The kernels return
the selected IDs in ascending order. CSA sorts candidate IDs before scoring
and expects strictly increasing IDs in reuse mode.

### Recurrence, routing, and residual mixing

- **[Gated Delta Network (GDN)](../operators/gdn.py)** varies batch size,
  sequence length, and state width. The device maps each value head to its
  query and key heads and applies decay and state updates in FP32 for every
  token. It returns the output in the value tensor's precision and the final
  FP32 state for the next call. See [Gated Delta Networks, §3](https://arxiv.org/html/2412.06464v3#S3).
- **[Mixture of experts (MoE)](../operators/moe.py)** compares balanced and
  concentrated routing at fixed token and expert counts. One case selects 8
  of 256 experts. The device selects experts, applies softmax to the selected
  scores, groups tokens by expert, computes the SwiGLU projections, and
  combines the weighted outputs. See [sparse MoE](https://arxiv.org/abs/1701.06538) and the [Qwen3.6
  configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json).
- **[mHC residual mixing](../operators/mhc.py)** uses four residual streams,
  varies token count at width 5,120, and tests a partial tile at width 5,121.
  Input preparation applies the [coefficient transform and Sinkhorn
  normalization](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/4dd75a8b448d95ae8e284d5c5a1e4b8808bd583b/inference/kernel.py) before timing. The [device implementation](https://github.com/TongmingLAIC/tilelang-tpu/commit/1aae578e423bd78f12f27a6f60afd14198393bee)
  computes the pre-mix and residual update in one launch. It accumulates in
  FP32 over tiles of up to 512 columns and returns two BF16 outputs. The
  mixing matrix indexes the source stream before the destination stream,
  following the [PyTorch reference](https://github.com/deepseek-ai/TileKernels/blob/c1cf914a82e6901c679445f872051ce44ac2cc63/tile_kernels/torch/mhc.py).

## Correctness checks

1. The [fixture generator](../operators/reference.py) creates inputs with
   seeds 73 and 2026. Both backends use the same tensors for each seed.
2. The [CModel runner](../run/__init__.py) compares outputs with the CPU
   reference. Indices and row-gather outputs must match bit for bit. Other
   outputs must match the expected shape and data type, be finite, and pass
   the [elementwise and normalized error checks](../validation.py).
3. For device timing, a separate worker loads one kernel per task. The
   PCIe runner verifies the build, inputs, reference outputs, and generated
   sources against the matching CModel records. It checks board health before
   and after each task.
4. The [native runner](../run/native.py) checks the first output against the
   reference before warmup. After sampling, the last output must pass the
   reference check and match the first output byte for byte. The runner also
   checks that the inputs are unchanged.

Additional [edge cases](../check_edges.py) cover partial cache pages, repeated
and out-of-range indices, GDN state continuity, attention sinks, causal block
selection, mHC matrix orientation, and both fused RMSNorm outputs.

## Timing methods

| Option | Clock | Measured interval |
| --- | --- | --- |
| `--timing device` | Device | From the first operator instruction through completion of all computation and internal transfers. Inputs and outputs stay on the device. |
| `--timing call` | Host | From submission through receipt of the outputs, including host work, transfers, module loading and unloading, and device execution. |
| `--timing registered` | Host | The case's registered scope. A `resident` case measures launch and synchronization with resident buffers. A `complete` case measures the full call. |

Specify `--timing device` explicitly to reproduce the published measurement
boundary. With an explicit `--backend`, the default is `call`. Otherwise the
default is `registered`.

For the [published measurements](EVALUATIONS.md), each task ran one validation
launch, five warmups, and 15 measured launches. The runner alternates backend
order between seeds. Each table entry is the mean of the two per-seed
medians. The reporter pairs backends within a batch. If several batches have
both results, it reports the median across those shared batches.
See [repeated measurements and aggregate statistics](https://google.github.io/benchmark/user_guide.html).

### Device timestamps

Each participating core reads the RISC-V `time` counter with `rdtime` after
backend initialization and before the first operator instruction. The
second read follows `tpu_poll()` on TPU-Kernel or `rvt_sync_i()` on RV, after
all computation and internal transfers complete. At 50 MHz, latency in
microseconds is `(max(end_ticks) - min(start_ticks)) / 50`. This excludes
module loading, host transfers, host waits, and validation.

The [instrumentation](../../benchmark/tpu_ops/device_clock.py) records both
timestamps for each core. The [device code](../../benchmark/tpu_ops/device_clock.h)
waits for all cores to finish timing before returning the records. The
[validator](../run/device_timing.py) checks the core count, interval bounds,
and ordering across launches, then recomputes latency from the raw ticks.

### Clock calibration

The initial SG2260E calibration used driver 2.0.0. Its `aks-cdm-tp.dtb` device
tree specifies a 50 MHz timebase at `/cpus/timebase-frequency`. Comparing
elapsed ticks with elapsed `CLOCK_MONOTONIC` time on each core gave
49.9990–50.0014 MHz. Comparing elapsed times on the same core avoids offsets
between cores. In nine four-core launches per backend, the four timestamp
intervals around a common synchronization point overlapped on every launch.
Each core wrote to a separate output region.

The calibration kernel gathered 64 rows of 128 FP32 elements from a table of
1,024 rows. The outputs passed validation in all three experiments.

| Cores | Gathers per core per launch | TPU-Kernel median (µs) | RV median (µs) |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 2.40 | 3.76 |
| 1 | 32 | 42.88 | 110.32 |
| 4 | 2 | 4.98 | 11.34 |

The [operator measurements](EVALUATIONS.md) use one core. The results page
records the separate clock check for that run.

## Tiling policy

The suite uses fixed tiles. [GEMM](../operators/gemm.py) normally uses up to
`64 × 128 × 128` elements along M, N, and K for FP16 and BF16. Short K
dimensions and FP32 use smaller tiles. The `wide_k` schedule increases the
K tile to 256. [W4A16](../operators/w4a16.py) reads weights in quantization
groups along K. The benchmark does not search schedules with the
[autotuner](../../tilelang/autotuner/__init__.py). The
[TPU compilation pipeline](../../tilelang/engine/phase.py) currently disables
automatic software pipeline planning.
