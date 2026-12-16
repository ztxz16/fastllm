# CUDA expert-cache building blocks

The cache metadata, record transport, and routing reductions are separate from
the model and quantization adapter. They use ordinary CUDA operations, with no
dispatch based on an SM version. Runtime launch choices use cache capacity,
record size, and device resource limits.

## Enabling the cache

Hybrid CLI startup also supports opt-in [automatic memory planning](hybrid-auto.md)
with `--moe_cuda_cache auto` and `--moe_cpu_cache auto`. Numeric defaults and
the native cache APIs retain their existing behavior.
Use `--auto` to also select devices, TP/PP, resident experts, chunk size and threads.

Standard MoE layers can cache native FP16 or BF16 experts with a NUMA-enabled
build. Both projections must use the same weight type. The indexed CUDA kernels
read the original 16-bit rows, including interleaved gate/up rows, directly
from the resident records. The KV data type is independent of the expert type.

On Linux with CUDA VMM, an automatically sized partial expert cache can
borrow unused blocks from persistent paged KV pools on the same GPU. The startup
message `Elastic KV` reports the available capacity. The cache gives blocks
back before KV writes and can borrow free blocks again at the next prefill.
Live prefixes remain protected. Fixed budgets, exclusive exchange and
streaming KVMem do not enable borrowing.

With TP, each GPU can borrow independently for GGUF, NVFP4, FP8, FP16 and
BF16 experts. This works for separate expert groups and for a shared group
that assigns whole experts to individual GPUs. Growth stops once a GPU can
hold all its assigned experts. Shared groups without a partition and groups
that split individual experts across GPUs keep their regular cache.
The `MoE cache after warmup` message only reports startup growth. Check
for `Elastic KV` on each device to confirm borrowing.

Use `--moe_cuda_cache 5g` (alias `--moe-cuda-cache`) with CUDA compute and
host/NUMA experts, or call `ftllm.llm.set_moe_cuda_cache(5 << 30)` before model
loading. Zero disables the cache by default. The budget covers expert records
on each CUDA device that runs the cache;
KV cache, common weights, workspaces and cache metadata are separate. Sizes
use binary units and must fit in uint64. No cache-specific environment
variables or experimental kernel switches are required. CUDA Graph uses the
existing application setting.

For unequal free memory, `FASTLLM_MOE_CUDA_CACHE_BYTES_<device>` overrides the
budget on that logical CUDA device (after `CUDA_VISIBLE_DEVICES` remapping).
Values are unsigned decimal **bytes**, without unit suffixes; unset or empty
inherits the CLI/API budget. Zero disables that device's cache; invalid or
overflowing values disable it with a warning. The global CLI/API budget must
still enable cache preparation and hold at least 16 expert records. Device
budgets are read when each cache is first used; change them before launching
the model. For example, 12 GiB on logical GPU 0 and 2 GiB on logical GPU 1:

```sh
FASTLLM_MOE_CUDA_CACHE_BYTES_0=12884901888 \
FASTLLM_MOE_CUDA_CACHE_BYTES_1=2147483648 \
ftllm server /path/to/model --device "{'cuda:0':1,'cuda:1':1}" \
  --moe_device numa --moe_cuda_cache 2g
```

The general adapters run SwiGLU experts for one to nine tokens with FP32, FP16
or BF16 activations. The V4.1 adapter has a separate BF16 contract:

| Expert weights | Host/cache record | Compute requirements |
| --- | --- | --- |
| GGUF `Q*`, `IQ*`, F32/F16/BF16 | Original ordinary GGUF blocks, including their embedded scales | Each projection width must contain complete quantization blocks; mixed gate/down types and different layer widths are supported |
| `NVFP4_BLOCK_16_E4M3` | Packed E2M1 weights, planar E4M3 block scales, global scales | Existing compact NVFP4 adapter |
| `FP8_E4M3` | Original E4M3 bytes and FP32 block-scale arrays for gate/up and down | Hidden/intermediate widths and column scale blocks divisible by 4 |
| `FP8_E4M3_BLOCK_128` | Original interleaved 128-byte weight blocks and FP32 scales | Hidden/intermediate widths divisible by 128 |
| GLM 5.3 / DeepSeek V4.1 `FP8_E4M3_BLOCK_128` | Native NUMA gate/up row pairs; 128 E4M3 bytes followed by one FP32 scale | BF16 scored decode and small-batch verification; widths divisible by 128; GLM also reuses resident weights during multi-row prefill |
| GLM 5.3 `NVFP4_BLOCK_16_E4M3_PACKED` | Native NUMA gate/up row pairs, packed E2M1 values, inline E4M3 block scales and per-row global scales | BF16 decode, 2–9-row verification and NUMA-assisted multi-row prefill; hidden/intermediate widths divisible by 128 |
| DeepSeek V4.1 `NVFP4_BLOCK_32_E8M0` | 16 packed E2M1 bytes and one UE8M0 scale per 32 weights | BF16 decode and 2–8-row verification; NUMA weights and widths divisible by 32 |
| DeepSeek V4.1 Q2_K gate/up + Q4_K down | Registered NUMA Q2_K_R4/Q4_K_R4 blocks, retaining cross-interleaved gate/up rows | BF16 decode and 2–8-row verification; widths divisible by 256 |

The scored FP8 adapter shares cache admission, NUMA storage and temporary
uploads with the general FP8 backend. It reads registered rows directly,
without a second host weight snapshot or dequantized resident weight copy.
Projection results round to BF16; clamp and route scores are applied before
down-activation FP8 quantization (128 values for GLM, 32 for V4.1). V4.1
retains its input quantization. Ordinary FP8 models such as Qwen retain the
general adapter's arithmetic. FP8 checkpoint weights become packed block-128
records during NUMA registration; no additional model-name or GPU-architecture
switch is needed.

The generic GGUF adapter accepts Q2_0, Q4_0/Q4_1, Q5_0/Q5_1,
Q8_0/Q8_1, Q2_K–Q6_K, IQ1_S/IQ1_M, IQ2_XXS/IQ2_XS/IQ2_S,
IQ3_XXS/IQ3_S, IQ4_NL/IQ4_XS, and F32/F16/BF16. Gate/up and down
may have different types; layers share an LRU pool with the largest record
stride, while each layer retains its own shapes, types and down offset.
Experts within a layer must have matching projection layouts. Gate/up rows
use ordinary concatenated `[gate, up]` order. CPU R4/interleaved layouts are
not admitted as ordinary GGUF blocks.

Temporary streamed experts can instead retain NUMA's gate/up row interleave
and IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS R4 packing. The projection kernels read these
layouts directly, without a separate restoration kernel or a second weight
copy in host memory. Quantized values and projection arithmetic are unchanged.
Selection uses each projection's type, shape and batch dispatch; unsupported
R4 formats or batches retain lossless restoration. Persistent cache entries
remain canonical: promotion from a temporary NUMA record restores it in VRAM
without transferring the expert over PCIe again. GLM GGUF also reads its
IQ2_XXS/IQ2_S gate and IQ3_XXS/IQ4_XS down NUMA layouts directly, using its
own Q8_K/BF16 projections, clamp and score placement. V4.1 retains its
specialized path.

The GGUF fast path quantizes input and SwiGLU activations to Q8_1 and uses
DP4A integer dots for Q2_0, IQ1_M, IQ2_XXS, IQ2_XS and IQ2_S projections.
Each warp computes one output row; a block shares the activation and codebook.
Both projection types must be supported, widths must contain complete blocks,
and widths above 24,576 use the floating-point fallback. A per-device workspace
is allocated before graph capture and reused across layers and batch rows.
For hidden size 2,560 and intermediate size 640 it uses 353,600 bytes, separate
from the expert-record budget. Other formats retain the register-dequantized
floating-point kernels. Selection depends on projection types, dimensions and
available workspace, without an environment override. Q8_1 activation
quantization changes numerical results and can change generated tokens.

Both paths accumulate in FP32 and round projection/SwiGLU results to the
activation type. With registered NUMA weights, GGUF also uses the existing
hybrid decode scheduler: resident experts run on CUDA, while misses can be
split between CPU workers and streamed CUDA execution. Tensor parallel decode assigns expert ownership
across its GPUs and reduces unweighted per-expert results once. Each GPU has
its own cache budget; for example, `--moe_cuda_cache 2g` with two GPUs allows
approximately 4 GiB of expert records in total.
The low-level cache hit/miss counters describe CUDA cache lookups/refills;
hybrid CPU-only routes do not all reach those lookups. Use the expert-parallel
CPU/GPU route counters to measure the fraction of all routes served by GPUs.

Eager expert-parallel planning reads a mapped host residency mirror updated
by the GPU LRU kernel, including during graph replay. Each rank drains its
stream before reading the mirror, so prefill and ordinary cache calls may
safely change residency between decode calls. Devices without a host mapping
retain the device-lookup fallback. This removes the per-layer lookup kernel
and residency readback without changing slot ownership or eviction policy.
For single-row decode, NUMA gate/up jobs run while the caller submits CUDA
expert work; down-projection jobs retain their gate/up completion dependency.
The independent shared branch is submitted before cache admissions, so a
future-token refill does not hold up that branch. Multi-row CPU subsets keep
their existing grouped/row-wise scheduling.

The CPU adapter accepts its existing Q8_0, Q8_1, Q8_K and Q8_K32 activation
formats. Q8_0 SwiGLU quantization is fused into complete 32-value blocks;
other formats use the ordinary whole-row quantizer. CPU shard boundaries and
GEMM task boundaries must meet the corresponding block/row alignment rules.
FP32 hybrid decode and small batches reuse the FP8/NVFP4 scheduling paths;
unsupported CPU layouts or input types retain the existing fallback.

For plain CPU placement, the cache can borrow contiguous, immutable NVFP4
gate/up and down weights with 1-by-16 scale blocks, 128-aligned expert
dimensions and standard SwiGLU. Keep the tensors and their scales alive
until cache release. Cache misses stage only the requested experts in a
bounded transfer buffer. Placement through the NUMA backend keeps its registered
layout, including unbound CPU placement used for CPU/GPU split decode.

Adapters that cannot borrow registered NUMA storage take an immutable mapped host snapshot before destructive repacking.
This fallback adds host RAM usage, approximately the number of experts times the largest
record stride, in addition to CPU expert storage. Pure GPU expert execution
with on-demand refills remains available through the cache operator without
NUMA registration. Decode and verification batches of up to nine rows use
the cache; larger prefill batches retain the configured CPU/NUMA backend.

### Single-GPU expert exchange

Qwen4 can use a single GPU cache for both prefill and graph decode with
`--moe_device cpu` or a supported NUMA placement. Set
`FASTLLM_MOE_EXCHANGE=auto` before loading to distribute compact experts
between host memory and GPU slots within the configured expert-cache budget.
Supported sources include compact NVFP4, native FP16, block-scaled E4M3
and supported canonical GGUF expert pairs. Layers with different GGUF
gate/up or down encodings share the byte budget across compatible pools.
An exclusive GPU slot owns its expert payload and releases the original host
allocation. An eviction transfers that payload to the incoming expert's former
host allocation. NVFP4 can stage exclusive slots during loading. Other formats
release their host payloads during cache preparation. Exchange is opt-in.
Ineligible layouts and placements keep their existing weight storage.

For FP16, block-scaled E4M3 and GGUF, eager prefill groups routes by expert.
The GPU reads its resident experts in place. The CPU can compute cold experts
while the GPU stages and computes the rest. The split uses measured worker
completion and GPU time, with separate estimates for small batches and bulk
prefill. Host workers reuse each unpacked weight row across routed tokens.
When the host operator is unavailable, the GPU handles the selected experts.
The pinned scratch holds activations and partial sums and is reused across
layers in the same expert pool.

`FASTLLM_NVFP4_PIN_MB=auto` registers eligible host ranges within the
available budget (automatic with exchange). A numeric MiB limit caps
registration, and zero selects staged transfers. Unmapped experts can
still refill the cache. With CUDA Graph enabled, supported single-token
routes can run CPU experts alongside the GPU path. Set
`FASTLLM_NVFP4_CPU_SPLIT=0` to disable CPU routing.

## GGUF dynamic decode and verification

Ordinary GGUF experts registered with NUMA can overlap resident GPU work,
PCIe copies of uncached experts, and CPU work. The scheduler uses per-layer
measurements of CPU time, resident/staged GPU time, transfer time and host
submission cost; occasional probes refresh a path that has stopped receiving
work. No fixed-split environment variable is needed. A staged expert executes
as soon as its own transfer and preceding GPU work finish. Staging uses
separate temporary records and does not admit or evict cache entries.

Single-row decode first measures the no-upload CPU baseline, keeps observed
CPU costs by route count, and periodically refreshes that baseline. CPU worker
completion timestamps separate CPU preparation/compute from callback-only
GPU submission stalls; submission cost overlaps the active CPU workers in
the planner. Scored GGUF decode uses the ordinary NUMA row workers with an
output-route map, preserving BF16 rounding, clamp and route-score boundaries
without constructing the multi-row verifier's per-expert task lists. Unscored
GGUF decode, including Qwen Flash-Next, keeps its specialized subset workers
and uses the same corrected timing and single-row planner. Small scored GGUF
verification batches with per-route output (up to 32 rows, subject to decode
kernel support) reuse these exact workers one input row at a time. The first
CPU row launches its workers before submitting GPU work; all-GPU batches still
submit once. Both scored and unscored GGUF verification measure worker CPU
time without callback-only stalls. Verification retains separate estimates
for each layer and row count and charges uploads per unique expert. Other
formats and larger batches retain their grouped path.

Single-GPU FP32 verification accepts two to nine rows. It groups misses by
expert identity, gives all routes of one expert the same CPU/GPU owner, and
copies each staged expert once even when several tokens select it. Experts
with more reused routes are considered first. Transfer cost is charged per
unique expert; compute cost per route. Estimates are kept separately for each
layer and verifier row count. CPU expert arithmetic and cache admission retain
their existing paths. Shared NUMA record layouts and multi-GPU verification
keep their previous resident-GPU/CPU routing.

Single-row decode reuses the Q8 input prepared by resident GPU experts when
computing staged experts. Verifier rows only reuse that scratch for consecutive
routes of the same input row. Qwen's independent shared expert is submitted
while the single-row NUMA jobs and expert transfers are active. GLM GGUF
ordinary decode starts and ends its frequency policy once per CUDA device per
token; speculative/replay calls retain their existing routing.

A zero per-device budget also supports this streamed path for ordinary GGUF
with registered NUMA experts. It allocates metadata and temporary staging
buffers, but zero resident slots and zero resident expert payload. The global
CLI/API budget must still enable preparation; `--moe_cuda_cache 0` by itself
retains its existing behavior of disabling the cache backend. For example:

```sh
FASTLLM_MOE_CUDA_CACHE_BYTES_0=0 \
ftllm server /path/to/model --device cuda --moe_device numa --moe_cuda_cache 2g
```

Check `llm.get_moe_cuda_cache_stats(0)` for actual `payload_bytes` and `slots`.
For the execution split, subtract snapshots from
`llm.get_moe_cuda_cache_route_stats(0)` taken between requests. Those counters
include single-GPU hybrid decode, ordinary GGUF and compact GLM batched verification,
including CPU routes; they exclude prefill, multi-GPU expert parallelism and
pure-GPU mode. Reading them synchronizes the device. A temporary GPU expert
counts as GPU execution, but not as a resident cache hit.

### Global frequency admission for single-token decode

The ordinary Qwen4/GLM GGUF and GLM 5.3 compact NVFP4 hybrid paths observe all layers before
selecting admissions at the end of a token or GLM verification batch. Candidates compete for a global
budget by their heat gain over an eligible resident in the same physical slot
partition. There is no rotating layer eligibility or one-admission-per-layer
limit. Copies run on an admission stream after current cache readers finish;
subsequent cache users wait for the payload and residency publication together.
Candidate and resident ordering is maintained incrementally in indexed heaps.
Decode does not sort all candidates or rebuild resident indices every token.
Scores retain the same float decay and cutoff; in-place heap repairs preserve
expert/slot tie ordering when decay rounds previously different scores together.
Prefill uses its bulk admission path. Compact GLM MTP verification uses the same
global frequency policy; ordinary GGUF verification, thread-TP expert parallelism
and other non-GGUF adapters keep their existing admission policies.

GLM 5.3 NVFP4 uses the same per-layer measured CPU/GPU miss split and per-expert
DMA pipeline as GGUF decode. Resident and temporary records both keep NUMA's
compact gate/up interleave, so DMA copies the original row shards without a
restoration kernel, expanded weights or another host weight snapshot. Its
existing BF16 rounding, routed scores, clamping and block-128 activation
quantization remain in the GLM adapter. Global admissions use this native DMA
path after current readers finish. Layer-partitioned dual-GPU inference advances
and closes the policy once per device per ordinary decode token.

GLM's NUMA backend also prepares streaming when `--moe_cuda_cache 0`, keeping
temporary uploads available without resident slots. Per-device zero-budget
overrides have the same effect. Compact GLM verification can use this path too.

Compact GLM verification supports two to nine rows through the common batched
hybrid dispatcher. A repeated expert has one CPU/GPU owner across rows and is
uploaded once; each temporary expert begins computation after its own DMA.
Resident experts stay on GPU. Per-layer, per-row-count CPU, resident GPU,
temporary GPU and PCIe timings select the missed experts to offload. The CPU
retains grouped expert GEMMs; GPU submission overlaps its gate/up worker queue.
GLM's BF16 boundaries, score placement, block-128 activation quantization and
expert-ordered reduction are retained. Larger batches keep the prefill path.

When MTP is enabled, a compatible compact draft expert table joins the existing
cache budget. Target verification and compatible draft calls advance the global
frequency policy, with admissions after readers complete. BF16 draft expert
weights keep their existing execution path; the GLM NVFP4 checkpoint used in
testing has BF16 draft experts. This covers one GPU per layer, including
layer-partitioned dual-GPU models; GLM thread-TP expert parallelism is unchanged.
Compressed MLA supports learned DSA with MTP and rank-local rollback. Expanded attention uses the dense backend; see the [GLM guide](glm5.md).

With frequency caching active, compact GLM verification can also use the other
GPUs whose caches have already been initialized for the same model. This applies
to 2–9 rows in a layer-partitioned model; attention placement and single-token
decode retain their existing paths. Resident routes prefer the origin GPU and
then another GPU holding that expert. Each unique miss has one CPU/GPU owner,
chosen from measured NUMA, GPU, PCIe and host-staged activation/result costs.
Uploads and kernels run on each GPU while the shared NUMA worker pool runs its
subset. P2P is not required. Per-expert results are gathered before the existing
ordered BF16 reduction, rather than reducing GPU-local partial sums.

The helper reuses the model's original pinned NUMA records and existing cache;
it does not admit foreign-layer experts or duplicate host weights. One reusable
temporary workspace is kept per GPU across origin-device changes. Cache
frequency observation/admission remains on the layer's origin GPU. Cooperative
route counters charge GPU work to its executing device and CPU work/call count
to the origin, so summing devices counts every route and layer exactly once.
Single-GPU and unsupported layouts keep their previous dispatchers.

For greedy GLM MTP, `--mtp_min_p` (0–1, default 0) optionally truncates a draft
chain before admitting a candidate whose full-vocabulary probability is below
the threshold. The existing acceptance-based depth limit still applies; the
threshold itself stays fixed. A rejected first candidate leaves the next step
on ordinary target decode, while later truncation restores the draft KV cache
to its committed prefix. Zero disables the confidence reduction, and sampled
generation keeps its existing behavior. Verbose request completion reports
verified/accepted draft counts and confidence checks/stops; accepted counts
include the final verified batch even if the output limit truncates its delivery.

GLM NVFP4 NUMA-assisted prefill reuses the resident compact records with the
existing multi-row projection and activation kernels. Selected admissions are
uploaded directly into cache slots; other misses retain temporary uploads and
next-expert prefetch. Active resident experts are protected from eviction until
their readers finish. For a layer-partitioned model, only the GPU owning that
layer's output admits new experts, so assist GPUs do not spend their decode
cache budget on another GPU's layers. Prefill fills use the same global heat
policy as GGUF and remain resident when ordinary decode begins.

This prefill path also estimates CPU/GPU placement from normal layer execution,
including transfer and compute overlap. It starts with a small CPU subset and
GPU work from the same layer, without rebuilding synthetic CPU/GPU calibration
curves as successive layers increase the busiest expert's row count. This
placement policy also applies with no expert cache; explicit `FT_EXPERT_LIMIT`
continues to override automatic placement. No new tuning variable is required.

Configure before loading a model. These options have both underscore and hyphen
spellings, and are applied to newly created cache policies:

| CLI option | Default | Meaning |
| --- | ---: | --- |
| `--moe_cache_half_life` | `128` | Heat half-life in decode steps; `0` disables decay |
| `--moe_cache_update_interval` | `1` | Update every N decode steps; decay accounts for N steps |
| `--moe_cache_max_replacements` | `96` | Maximum admissions per update across all layers, including empty-slot fills; `0` disables decode admission |
| `--moe_cache_max_bytes` | `0` | Additional byte limit per update, such as `30m`; `0` means unlimited bytes within the expert-count limit |
| `--moe_cache_min_heat` | `1` | Minimum candidate heat |
| `--moe_cache_margin` | `1` | Require candidate heat > resident heat × factor + margin |
| `--moe_cache_factor` | `1` | Resident heat multiplier, at least 1 |
| `--moe_cache_min_residence` | `0` | Minimum decode steps before an admitted expert may be evicted |
| `--moe_cache_prefill_prior` | `0` | Fraction of rescaled prefill heat retained at decode start, in [0,1]; resident weights remain cached |
| `--moe_cache_rank_by_bytes` | off | Rank by heat gain divided by the candidate's actual record bytes |

The byte limit applies to each update, not each token when the update interval
exceeds one. It charges the compact record copied, including when a tiny cache
uses oversized shared slots. Empty slots do not require a positive replacement
gain, but still consume the count and byte budgets. A slot is replaced at most
once per update. Limits do not apply to prefill fills or temporary GPU execution
of uncached experts, which are separate from admission.

For a hard 30 MiB update limit:

```sh
ftllm server /path/to/model.gguf --device cuda --moe_device numa \
  --moe_cuda_cache 10g --moe_cache_max_bytes 30m --moe_cache_rank_by_bytes
```

The Python API exposes the same settings without environment variables:

```python
from ftllm import llm
llm.set_moe_cuda_cache(10 << 30)
llm.set_moe_cache_policy(
    half_life=128, update_interval=1, max_replacements=96,
    max_bytes=0, min_heat=1, margin=1, factor=1,
    min_residence=0, prefill_prior=0, rank_by_bytes=False,
)
# Load the model after configuration.
```

C++ callers can include `moe_cache_config.h` and use
`SetMoeCacheConfig(MoeCacheConfig{...})`. Existing caches retain their configuration.
The effective policy is logged when a cache is initialized. Higher admission
budgets can improve hit rate while increasing PCIe traffic; benchmark decode
throughput as well as resident-route hit rate when tuning these settings.

## GPU-resident GGUF experts

SwiGLU decode and small batches use these fused kernels when every routed
expert in a layer is already on the same GPU. This path is enabled automatically
for ordinary GGUF tensors with matching layouts within each layer and FP32,
FP16 or BF16 activations. It does not need an expert-cache budget. Larger batches
use grouped MMQ where supported. Shared experts inside the same operator,
repacked layouts and incompatible placements retain the existing operator paths.

A layer uploads only its gate/up and down pointers: 8 KiB for 512 experts.
The kernels read route IDs and scores directly on CUDA, without copying route
IDs back to the CPU or duplicating the weights. Q8-supported formats use the
same five-kernel DP4A sequence as the cache; other supported formats use the
floating-point fused kernels. Scratch storage belongs to the invocation, and
pointer tables are invalidated when any participating tensor moves, frees its
storage or is destroyed. Warm the layer before CUDA Graph capture so its
pointer table already exists.

Cached, resident and streamed experts select their supported kernels
automatically. Different reduction orders can change generated tokens;
the optimized and fallback paths are not guaranteed to be bitwise identical.

For a Qwen4-Exp target GGUF without embedded MTP weights, attach a
`qwen4exp-mtp` GGUF using `--draft /path/to/mtp.gguf --mtp 3`.
The auxiliary file uses HF `mtp.*` tensor names, raw HF norm weights, and
packed `gate_up_proj` / `down_proj` expert tensors. Loading splits the expert
axis while retaining ordinary quantized blocks and applies the norm offset
once. Target and draft host expert tables share the same GGUF LRU pool and
expert-record budget; draft dense weights and verifier state use additional
memory. The existing Qwen4 MTP generation constraints still apply.

Qwen4 hybrid PP can pipeline chunked prefill with greedy MTP and CPU
embedding (`--low_gpu_mem`). The final stage updates draft KV for each chunk,
retains the target hidden row needed at the next chunk boundary, and joins
target request state before the final proposal and prefix snapshot. This also
supports exact QSA KV streaming. CUDA embedding, sampling, restored prefixes
and other unsupported pipeline configurations retain serial prefill.

After warmup, read or reset counters outside timed inference:

```python
from ftllm import llm
before = llm.get_moe_cuda_cache_stats(device=0, reset=True)
# Run the measured requests here.
after = llm.get_moe_cuda_cache_stats(device=0)
print(after["hit_rate"], after["payload_bytes"], after["slots"])
```

The query synchronizes the selected CUDA device and aggregates prepared
cache groups. Reset clears hits/misses while preserving cached weights and
LRU ages. Report actual `payload_bytes`, since free-memory reservation can
reduce the requested capacity. Route counters follow the shared LRU's
convention: each unique missing expert in a row counts one refill miss;
additional duplicate routes count as hits. Invalid expert IDs are excluded.
The API raises an error on builds without GPU cache statistics.

Records remain quantized; FP8 is not expanded to BF16 in the cache. FP8 slot
pointer tables share one allocation before capture: two weight tables for
packed block128, plus two scale tables for native E4M3. The existing indexed
gate/up/down kernels read them. Cache lookup and refill produce slot IDs on the GPU, so
changing routes do not require a per-token host pointer upload. All dependent
computation runs on `cudaStreamPerThread`; asynchronous admission streams publish
an event dependency before subsequent cache reads.

Model integration is available in DeepSeek V4.1 (described below) and the
Qwen4-Exp backbone used by Qwen3.8-Flash-Next. Qwen4-Exp prepares cache sources before deferred NUMA registration, borrowing supported pinned layouts and taking a snapshot for other layouts.
Prefill and unsupported layouts
retain the configured MoE backend. CPU-only and ROCm builds do not enable this
NVIDIA CUDA adapter. A model must prepare its expert tables and call the cache
dispatch/release interfaces to use the adapter; the CLI flag alone does not
add integration to other model implementations.

Qwen4-Exp / Qwen3.8-Flash-Next also supports the cache with thread-level TP:

```sh
ftllm server /path/to/Qwen3.8-Flash-Next --tp 2 \
  --moe_device numa --moe_cuda_cache 4g
```

For supported FP32 NUMA decode and verifier batches of up to nine rows,
individual experts are assigned across the TP ranks by expert ID modulo rank
count. Rank 0 supplies one
authoritative routing decision. Each GPU computes its resident expert subset
of the same layer; rank 0 computes the remaining routes once on NUMA. The
existing TP reduction combines these partial results and the shared-expert
slices. Shared experts launch after routing copies so their GPU work can
overlap the NUMA subset. Recurring cold routes are admitted at most one per
GPU per layer call, subject to measured copy cost; cold routes still execute
on NUMA for the current call. A device with no usable cache leaves its routes
on NUMA without disabling the other devices. A verifier snapshots cache
residency for all rows before admitting cold experts, so every occurrence of
an expert has the same owner. Supported NVFP4 NUMA subsets group rows by expert
to reuse weight reads; other CPU configurations retain row-wise computation.
GPU rows use the existing expert kernels, with admissions deferred until all
resident rows have completed. Rank contributions use fused FP32 multiply-adds
for weighted accumulation, including when all routes execute on NUMA.

The byte budget applies to each device. Ordinary TP decode retains its dense
CUDA Graph segments while expert dispatch runs outside capture. Cache warmup
precedes startup KV budgeting. Larger prefill batches and unsupported EP shapes retain
the rank-zero host-expert path and its existing cache eligibility.
`--moe_device_layers` can keep some expert layers on CUDA; those resident
layers are excluded from host-cache preparation. Disabling the cache preserves
the original rank-zero host-expert execution.

Measure throughput with the cache both enabled and disabled: refill and host
routing overhead can outweigh the saved CPU work. Qwen's existing NVFP4 hybrid
path uses FP32 CUDA activations and BF16 NUMA activations. Changing the measured
CPU/GPU split can therefore change logits and greedy tokens, including between
repeated requests; cache enablement does not promise bitwise CPU equivalence.
NUMA prefill also selects CPU/GPU experts by timing when the cache is disabled.
For numerical comparisons, set the existing `FT_EXPERT_LIMIT=0` in both runs
to assign prefill experts to GPU whenever GPU assistance is supported. Use
`FT_GPU_PREFILL=0` to hold these experts on CPU. These are diagnostic settings,
not recommended throughput settings.

To distinguish backend precision from implementation errors, compare expert
operators with identical inputs and routes before comparing whole-model logits.
Check the fused gate/SiLU and down projections against independently dequantized
weights, then check weighted rank contributions and the TP sum separately.
Small activation differences can cross a top-k routing boundary and replace an
expert, amplifying the difference in later layers.

Qwen4-Exp MTP verifier batches of up to nine tokens can use the cache and become
eligible for CUDA Graph when the remaining graph requirements are satisfied.
Larger batches retain the configured MoE backend. Eligible target and host draft expert tables share the cache budget. GPU-resident draft experts use the GPU backend. Decode/verification graph eligibility still depends on shape, layout and TP capabilities; enabling the cache alone does not guarantee graph execution.

For supported compact NVFP4 host tables assigned entirely to NUMA, preparation
copies only original E4M3/global scales, invokes the model's NUMA registration
callback, then borrows its pinned block-16 shards. Refill restores compact GPU
records without rounding. With the cache enabled, complete 32-row tiles place
packed weights before their FP32 scale plane (`NVFP4_BLOCK_16_PLANAR`), using
exactly the same storage size. CPU kernels and CUDA hybrid-prefill Linear read
this layout directly with the existing arithmetic and scratch buffers. Shards
without complete tiles keep the inline layout; gate/up and down may differ.
The cache is published only after all shards validate. Failure or an exception
releases the temporary snapshot; unsupported layouts retain a full snapshot.
Repeated preparation reuses the group, preserving graph source addresses.
Borrowed weights must remain alive until the model releases the cache.

For Qwen3.8-Flash-Next-NVFP4 the borrowed layout retains about 7.03 GiB of original scales outside the NUMA weight storage. No full snapshot is allocated during loading,
though individual tensor conversions still need temporary storage. Planar
weight ranges let refill use contiguous 16-byte loads without transferring
inline FP32 scales; narrow or inline shards use 4-byte loads. Cache capacity,
LRU replacement and configuration are unchanged. NUMA warmup also returns
freed allocator pages on the final pass when all weights are already registered;
this cleanup runs during warmup, outside request execution.

For a native FP8 checkpoint, keep `--dtype auto` and use CUDA compute with
`--moe_device numa --moe_cuda_cache 5g`. The same byte budget holds fewer FP8
experts than NVFP4 experts of the same shape. Capacity and performance should
be measured per format. The mapped host snapshot also occupies system RAM in
addition to storage used by the fallback backend.

## DeepSeek V4.1

Use CUDA for the main model and shared experts, and NUMA for the routed experts.
Both original NVFP4 and the Q2_K/Q4_K mixed export support this cache. A dual-GPU
configuration with 8 GiB of cache on each device is:

```sh
FT_NUMAS=1 numactl -C 0-31 -m 0 \
  ftllm server /path/to/DeepSeek-V4.1-Flash \
  --device "{'cuda:0':1,'cuda:1':1}" --moe_device numa --threads 30 \
  --moe_cuda_cache 8g
```

The cache borrows registered, pinned NUMA block-32 or Q2_K_R4/Q4_K_R4 weights,
without a separate host weight snapshot. The shared scheduler measures CPU/GPU compute and refill costs
to choose disjoint expert subsets, preferring resident experts. Resident experts
can remain on CPU when that gives a better split. A cache is not a guaranteed
speedup: route reuse, capacity and PCIe transfers matter.

Single-token decode and single-request DSpark verification with 2–8 BF16 rows
automatically use the hybrid cache. Verify groups all rows for each expert on
one backend, preserving CPU weight reuse, and offloads only resident groups.
It admits at most one recurring cold expert after GPU computation when estimated
CPU work can cover the copy. Verify has independent per-device buffers and cost
estimates while sharing the decode cache and LRU state. Ordinary prefill, CUDA
Graph outside TP and unsupported shapes retain the configured backend.
The draft model does not use this routed-expert cache.

TP single-token decode and single-request DSpark verification with 2–8 rows
also support the hybrid cache, including segmented CUDA Graph execution:

```sh
FT_NUMAS=1 FASTLLM_CUDA_GRAPH=1 numactl -C 0-31 -m 0 \
  ftllm server /path/to/DeepSeek-V4.1-Flash \
  --tp 2 --moe_device numa --threads 30 \
  --moe_cuda_cache 8g --dspark 5
```

Layers distribute their cache ownership across TP devices. Routing copies finish
before shared-expert work launches, allowing it to overlap the CPU expert subset.
Results for every verify row use CPU staging and replica upload without requiring
peer access. Cache work stays outside graph capture and preserves captured tensor
addresses. Unsupported inputs or unprofitable splits fall back before launching
shared work, so the shared expert runs exactly once on either path.

Eager TP DSpark verification with 2–8 rows reuses one workspace across candidate
counts and requests. Per-weight activation quantization buffers stay alive
through event-ordered device dispatch, and both devices finish before the
workspace lock is released. Long prefill keeps synchronous dispatch. Set
`FASTLLM_DSV41_DISABLE_TP_VERIFY_ASYNC=1` to compare with the synchronous eager
verification path without changing CUDA Graph or expert-cache settings.

Expert math preserves V4.1 block-32 FP8 activation quantization, SwiGLU clipping,
route weighting before down-input quantization and per-expert BF16 rounding.
Results accumulate in ascending expert-ID order in FP32 before final BF16
rounding. CPU/GPU reduction can still introduce floating-point differences.
For Q2_K/Q4_K, the GPU reads the existing R4 packing directly and encodes FP8-rounded
activations as GGML Q8_K using the signed maximum. Gate/up rows retain their NUMA
interleaving, and route scores are applied before the intermediate FP8/Q8 boundary.
The single-row CPU subset reuses the grouped GGML V4.1 preparation used by verification.
The `cuda_v41_q2_moe_cache` test covers top-6 routes, eviction, CPU/GPU splits,
zero inputs and scores, and SwiGLU clipping against NUMA and a scalar reference.
The block-32 GPU prefill GEMM also accumulates into FP32 before its BF16 cast,
preventing reduced-precision cuBLAS partial reductions. Source NVFP4 experts
are registered before their first GPU prefill use, including when startup
warmup is skipped. Keeping the default warmup moves this one-time packing
cost out of the first request; `--moe_cuda_cache 0` disables the GPU cache.

Optional diagnostics and tuning (the defaults require no environment flags):

| Variable | Meaning |
| --- | --- |
| `FASTLLM_DSV41_MOE_CACHE_MODE=gpu` | Pure GPU expert execution for single-token decode and DSpark verification/draft batches on CUDA/PP, including native MXFP4, block-128 FP8, GGUF and EXL3 experts. Misses refill from host weights; batch routes are deduplicated and grouped on GPU. Verification chunks are bounded by eight rows and the current layer's cache partition; the partition must fit at least one row's top-k. Full decode/verify graphs and batched DSpark draft graphs retain device-side routing, refill, grouped compute and reduction; replay starts no CPU expert dispatcher. Captured scratch is shared by compatible bounded shapes and kept separate from resizable eager scratch. Default `hybrid`; this option does not select TP/EP. |
| `FASTLLM_DSV41_MOE_CACHE_PREFETCH=N` | Hybrid-mode single-token admission interval, default 31; adjusted to be coprime with the layer count. Zero disables hybrid admission for both decode and verify. Positive values enable cost-controlled verify admission each call. Pure GPU mode always demand-refills missing experts. |
| `FASTLLM_DSV41_MOE_CACHE_GPU_EXPERTS=N` | Override the measured split for diagnostics: 0–top-k decode routes, or up to 15 resident verify groups. Unset uses the scheduler. |
| `FASTLLM_DSV41_MOE_CACHE_TRACE=1` | Per-device route, residency and admission counters every 1024 calls, for decode and verify. |

Hybrid residency is resident routes divided by all routes; GPU-selected hits
alone do not measure the whole workload. Pure mode reports actual cache hits
and misses, synchronizing at entry and at reporting intervals. Pure mode can
be slower when demand refill dominates.

## Disk-backed multilevel cache

`MergeMOE` models can retain a budgeted subset of disk-backed experts in RAM
and VRAM:

```sh
FT_NUMAS=1 numactl -C 0-31 -m 0 \
  ftllm server /path/to/DeepSeek-V4.1-Flash \
  --device "{'cuda:0':1,'cuda:1':1}" --moe_device disk --threads 30 \
  --cuda_shared_expert true --moe_cuda_cache 4g --moe_cpu_cache 32g
```

`--moe_cpu_cache` sets the process-wide RAM budget; `--moe_cuda_cache` sets
VRAM **per GPU**. Both default to zero. A GPU hit executes on that GPU, a RAM
hit executes on CPU, and a miss loads the expert from disk. Cold prefill can
stream missing experts through CUDA; `FT_GPU_PREFILL=0` disables this path.
`FASTLLM_DISK_MOE_GPU_PREFILL_MIN_TOKENS` sets its minimum batch size (default 32).
NUMA-cache modes and per-device environment overrides do not apply
to this backend.

Gate/up and down weights are cached together. Replacement prefers the lowest
batch-normalized frequency score, then the least recently used entry. Scores
halve every 4096 expert lookups. RAM replacement requires a second visit and
a strictly hotter candidate; CUDA promotion also requires a second visit,
admits at most one expert per layer invocation, and requires a score advantage
greater than 16 for replacement. Promotion releases the RAM copy, increasing
combined coverage; another GPU can load it again if needed.

Budgets cover retained expert payload, excluding other model weights, KV/Engram
tables, metadata and temporary buffers. Computation stages at most 256 rows
per expert. V4.1 single-token decode uses two disk readers and queues at most
eight missing experts within 128 MiB of weight payloads; one oversized expert
may still run. Other paths retain their one- or two-expert read-ahead windows.
The reusable CPU weight workspace holds at most four buffers of 16 MiB each.
Cache reads default to `O_DIRECT` where available; `FASTLLM_DISK_DIRECT_IO=0` selects buffered reads. Shrinking or
disabling a cache releases excess entries, and model unload releases its
entries. On glibc, retired buffers are periodically returned to the OS.
The old `FASTLLM_DISK_MOE_GPU_PREFILL` and `FASTLLM_DISK_NO_CACHE` aliases
are removed; use `FT_GPU_PREFILL` and `FASTLLM_DISK_DIRECT_IO`, respectively.

For V4.1 batches of up to eight tokens, resident NVFP4 GPU experts are submitted
before the independent CPU batch and gathered once. Results retain each route's
BF16 rounding boundary and are accumulated in expert-ID order. GPU cache
replacement waits for the resident work to finish, and rejected promotions
skip weight packing. Shared GPU experts can overlap disk MoE work on a single GPU.

CUDA residency supports compact NVFP4 with block-32 UE8M0 scales, block-128
FP8 (native or packed), FP32, FP16 and BF16. Other formats use CPU execution.
GLM GGUF also supports canonical IQ2_XXS/IQ2_S gate/up with IQ3_XXS/IQ4_XS
down projections and BF16 activations. Disk and RAM retain the original IQ
blocks; CPU execution does not copy or R4-repack them. IQ2/IQ3 use native
Q8_K dots, while IQ4_XS preserves the model's BF16 down-input arithmetic.
This path prefetches up to two missing experts. For batches whose per-route
FP32 output fits in 64 MiB, resident GPU experts are submitted together,
overlap CPU computation, and return their results in one transfer. Reduction
keeps expert-ID order and duplicate routes. Larger batches retain bounded
streaming execution. GPU replacement waits until borrowed records finish;
the frequency policy and per-layer admission limit remain unchanged.
`KimiK3RoutedExperts` does not use this cache. V4.1 retains its quantization,
route-weight placement and ordered reduction; CPU/CUDA matrix products can
have floating-point rounding differences.

Python callers can set budgets with `llm.set_moe_cpu_cache(bytes)` and
`llm.set_moe_cuda_cache(bytes)` before loading. `llm.get_disk_moe_cache_stats()`
returns cumulative `cpu_hits`, `cuda_hits`, `misses`, `disk_bytes`, `uploads`,
`cpu_evictions` and `cuda_evictions`, plus current `cpu_bytes` and `cuda_bytes`
(summed across GPUs). Hits count token/expert routes, including disk-backed
shared experts; GPU hits are excluded from CPU hits. Use snapshot differences
for request statistics. `disk_bytes` counts checkpoint payload read on misses,
`uploads` counts retained GPU promotions, and evictions include explicit
capacity changes and model unload.

## Metadata: `fastllm-cuda-expert-cache.cuh`

`ExpertCacheView` owns no memory. The caller supplies a global key-to-slot map,
slot keys, 64-bit last-use timestamps and a step counter. Initialize both maps
to -1 and the other arrays to zero. Hit/miss counter pointers are optional.

`EnsureExpertCache<MaxQueries>` accepts an expert-ID list and a `keyBase` for its
table. It returns slots in the original route order, plus the unique missing
expert IDs and destination slots. Missing IDs are relative to `keyBase` and
sorted by ID. Repeated IDs copy once; invalid IDs return slot -1. A request
protects all its resident experts before selecting victims. LRU ties select
the lowest slot number, so results are deterministic. Counters count valid
routes minus unique misses as hits, including duplicate routes served by one
fill.

Choose the block size once using `ExpertCacheThreads`. Small caches keep ages
in registers. Larger caches scan metadata in tiles; they do not require shared
memory proportional to cache capacity. The default query bound is 64 and can
be changed by template instantiation. The NVFP4 adapter currently uses 16.
Keys and slots are signed 32-bit IDs; timestamps are unsigned 64-bit values.

The caller provides valid map/output allocations and enough slots for the
request. All updates and dependent copies/compute for one cache must be ordered
on a stream or through graph dependencies. This is not a concurrently writable
multi-stream cache. Resetting the timestamp requires resetting its metadata.

## Record transport: `fastllm-cuda-record-copy.cuh`

`RecordCopyView` describes source/destination pointers, independent record
pitches, and bytes to copy per record. `CopyRecords` reads its count on the GPU
and flattens work over records and byte units. It makes no allocations or host
readbacks, so changing miss counts work inside a captured graph.

Aligned records use 16-byte loads/stores. Other layouts use byte copies, with
no padding or tail overread. The ordinary path uses 32-bit division; large
batches use 64-bit indexing. Records are opaque: FP32, FP16, BF16, packed
quantized values, scale arrays and auxiliary data have identical copy semantics.
Sources may be device memory or mapped pinned host memory. Source storage must
stay alive until GPU work completes, destination IDs must be distinct, and
source/destination ranges must not overlap.

Call `RecordCopyConfiguration` once per layout/device. The concurrency target
is capped by device resource capacity, without naming an architecture. Layout
alignment remains an adapter choice: the current adapters align complete records
to 128 bytes to avoid repeated misalignment at record boundaries.

## Routing: `fastllm-cuda-ordered-reduce.cuh`

`OrderedBlockReduce<N>` preserves the descending-stride FP32 reduction tree,
using warp shuffles for its last five levels. All physical block threads must
participate; at least N threads are required. N is a power of two of at least
32, and scratch storage has N+1 floats. The distinct result cell permits
consecutive reductions to reuse scratch safely.

`WarpArgMax<Items>` separates value reduction from index reduction for finite
keys, preferring the lowest index on ties. All 32 lanes participate and own
contiguous slices of the row. Callers retain their NaN handling and any legacy
tie-resolution rules. Input types can convert to FP32 before these helpers;
changing the source precision does not silently change the accumulation type.

The router includes a 512-expert/top-10
shape specialization. Its dispatch checks shape and dtype, not model name.
It keeps the original softmax arithmetic, normalization, and legacy tie path.
Other router shapes retain their existing implementations. Reusing these
helpers in a new specialization requires checking that model's reduction and
tie semantics; the helpers do not automatically optimize every shape.

## Adding a model or quantization format

1. Define a record layout and host packing, including weights, scales and any
   format-specific metadata. Register separate groups for incompatible layouts.
2. Allocate cache metadata/records and use `keyBase` to distinguish expert tables.
3. Run `EnsureExpertCache`, then `CopyRecords`, on the compute stream. No dtype
   branch is needed in either building block.
4. Supply gate/up/down compute for the new record layout and activation type.
   This is the format-specific part. `fastllm-moe-cache.cu` manages the shared
   cache/record lifecycle and compact NVFP4 compute; FP8 slot compute reuses
   the indexed kernels in `fastllm-moe-fp8.cu`. Keep a new format's scales and
   layout checks in its adapter rather than in LRU or record transport.
5. Validate route IDs, weights and full generated sequences against that model's
   reference, then benchmark its shapes and target GPUs.

## Standalone checks

The three standalone kernel tests and an adapter integration test are available
through the existing `UNIT_TEST` CMake option:

```sh
cmake -S . -B build -DUSE_CUDA=ON -DUNIT_TEST=ON
cmake --build build --target cuda_expert_cache_test cuda_ordered_reduce_test cuda_record_copy_test cuda_moe_cache_test
ctest --test-dir build -L cuda --output-on-failure
```

From the repository root, build each test with the architecture of the test GPU:

```sh
nvcc -O3 -std=c++17 -arch=sm_120 -Iinclude/devices/cuda test/basic/test_cuda_expert_cache.cu -o /tmp/cache_test
nvcc -O3 -std=c++17 -arch=sm_120 -Iinclude/devices/cuda test/basic/test_cuda_ordered_reduce.cu -o /tmp/reduce_test
nvcc -O3 -std=c++17 -arch=sm_120 -Iinclude/devices/cuda test/basic/test_cuda_record_copy.cu -o /tmp/copy_test
/tmp/cache_test
/tmp/reduce_test
/tmp/copy_test
```

The cache test compares requests and complete state with an independent CPU
LRU reference, including duplicates, invalid IDs, multiple table bases, graph
replays, large capacities, and crossing the 32-bit timestamp boundary. It also
accepts a 16-int-per-row route trace and a slot count. `--quick` limits generated
request counts for sanitizer runs.

The reduction test compares FP32/FP16/BF16 softmax results bitwise with the
original shared-memory tree across row widths and logical block sizes. It also
checks argmax ties and partial rows. The copy test checks mapped-host and device
sources, different pitches, alignment, tails, guards, graph replay, changing
counts, and both index widths.

The adapter integration test links the real runtime and checks FP32/FP16/BF16,
known expert outputs, cache eviction, graph replay, disabled/insufficient
budgets, scale validation, hidden-width validation and release. NVFP4 covers
aligned and odd widths; FP8 covers its supported layouts. Random FP8 tests
compare gate and output bytes against the original all-resident GPU backend
for FP16/BF16, including two layer tables, repeated expert IDs, changing inputs
and scores, eviction and both eager execution and graph replay.
Layered model checks exclude CUDA-resident tables, initialize per-device caches,
and verify release/reprepare when the first registered host table is not layer 0.
On two GPUs, expert-parallel tests compare summed rank outputs against independent
CPU/GPU expert references, including duplicate routes, zero/negative scores,
asymmetric cache budgets, reversed device order and collective fallback.
An all-CPU routing case checks fused accumulation against a scalar reference.
Verifier checks include transitions between one, four and nine rows and
compare grouped NUMA values with independent single-row expert outputs.

`test/benchmark/qwen4_tp_short_requests.py` exercises a real Qwen checkpoint
with 512/2040-token inputs, 1/2/8-token outputs and repeated cache/MTP switches.
It checks the TP/NUMA prefill handoff without per-operator synchronization,
which would mask premature cross-thread reuse of CUDA temporary buffers.

Shared-NUMA NVFP4 cases compare gate/output bytes with a full snapshot across
NUMA shard counts, verifier sizes, eviction and eager/graph replay, including a
2560-by-640 expert. They cover distinct gate/up scales, invalid shards,
registration exceptions, retries and reuse of an already-active cache. Planar
and mixed-layout shards use the same full-snapshot oracle. CUDA Linear tests
compare FP32/FP16/BF16 outputs bitwise with the inline layout, including bias,
odd widths and GEMV/GEMM batch sizes. `nvfp4_planar_test` checks equal storage,
packing and CPU outputs with and without AVX512-BF16 across row-tile boundaries.

Architecture compilation and execution are distinct checks: compiling these
tests for another SM does not establish its runtime correctness or performance.

GPU-resident GGUF experts also accept 1–32 input rows with CUDA routing tensors.
The batched gate/up, down and reduction kernels retain each row's single-token
expert order and rounding. Q8 activations and partial results use caller-owned
scratch sized for the actual row and route counts; weights remain packed.
`cuda_gguf_moe_cache_test` checks all 24 admitted GGUF formats against a CPU
oracle and compares batched results bitwise with individual rows, including
four-row MTP verification, invalid/duplicate routes and graph replay.
With `USE_NUMAS`, its `--hybrid` mode checks CPU subsets against serial
GEMM/quantization and bounds the combined CPU/GPU result using independent
per-expert outputs. It covers mixed formats and widths across layers,
single-device and two-device execution, and duplicate/zero/negative routes.
For larger resident prefill batches, NVIDIA SM75+ can group routes on the GPU
and reuse packed expert tiles with MMQ. Gate/up supports Q2_0 and IQ2_XXS/XS/S;
IQ1_M gate/up retains its Q8 dot fallback. Down supports Q2_0 and IQ2_XXS/XS/S.
The path accepts up to 4096 rows subject to route and workspace limits, without
a persistent dequantized weight copy or host route synchronization. Q2_0 K
tails, including 320-column TP shards, are masked before loading weights.
Other types/shapes retain the ordinary prefill fallback. Large-batch MMQ is
checked against independent CPU gate/up and down oracles: changed accumulation
order can cross a later Q8 rounding boundary. It does not promise bitwise equality
to single-row inference; the 1–32-row decode/verifier path remains unchanged.
Set `--chunked_prefill_size` above 32 to use this path (for example, 512 or
1024, subject to available activation/workspace memory).
`cuda_gguf_moe_grouped` covers uneven groups, all routes selecting one expert,
empty groups, graph replay, three activation types and actual TP shards.
`cuda_data_device_test` requires two GPUs and checks source-device CPU reads
and CUDA clones while the caller is on the other GPU. These checks protect
CPU embedding handoffs and MTP checkpoints without per-operator synchronization.

Qwen4-Exp GGUF checkpoints support resident tensor parallel experts with
`--tp 2 --moe_device cuda:0,1 --moe_cuda_cache 0`. Gate/up rows and down columns
use the same intermediate slice, aligned to the down weight's GGUF block and
the 32-value Q8 activation block. A 640-wide Q2_0 expert therefore splits into
320 columns on each rank without dequantizing or requantizing its weights.
Packed GGUF output heads split by vocabulary row. CPU token embeddings share
one immutable host table across ranks; `--low_gpu_mem` keeps that policy explicit
when CUDA Graph is enabled. CUDA embedding operators honor `lockInCPU`.

Resident eager TP2 reductions use peer access for aligned FP32/FP16/BF16
tensors up to 288 KiB. Each thread reads its packed inputs before either rank
overwrites them, so the reduction supports in-place storage and changing
temporary addresses. Captured execution, larger messages and unsupported peer
topologies retain NCCL. Topology, tensor size, alignment and capture state
determine eligibility automatically.
`cuda_gguf_tp_shards_test` checks packed byte conservation and independent CPU
expert results on both ranks, including 320/320 splitting and four-row MTP.
`cuda_tp2_reduce_test` queues changing shapes, alternating buffers, in-place
and separate outputs, and delayed rank streams without intermediate host
synchronization. It also checks collective rejection and recovery for an
unaligned destination, and dtype-rounded residual additions with changing
inputs and delayed peer streams.

The V4.1 `cuda_dsv41_moe_cache_test --dual` integration test uses an independent
FP8/BF16 dense oracle for CPU subsets, hybrid/pure decode and 2–8-row verify.
It covers all 4096 FP4 code/scale combinations, repeated and zero-weight routes,
cold admission, eviction, CPU/GPU prefill, unregistered NVFP4 cold startup,
asymmetric budgets and GPU 0/1/0 output
movement. `--dual --verify-only` limits it to multirow verification.

## GGUF NUMA GPU-assisted prefill

NUMA prefill retains its CPU/GPU expert scheduler. For supported 33–4096-row
batches, each GPU worker uploads its selected expert subset into reusable
scratch and calls the grouped packed-weight MMQ kernels. CPU-selected experts
continue to run on NUMA. The GPU restores IQ2_XXS/XS/S R4 and cross-SwiGLU row
layouts without modifying host weights or retaining a second model snapshot.
Q2_0 gate/up weights are also supported; down weights use Q2_0 or
IQ2_XXS/XS/S. IQ1_M retains per-expert GEMM for host prefill: the current
grouped IQ1_M gate kernel uses per-route DP4A and loses batch weight reuse.
FP32, FP16 and BF16 activations are accepted on NVIDIA SM75 or newer.

DeepSeek-V4.1's BF16 Q2_K gate/up + Q4_K down pair also uses this streamed
path, including Q2_K_R4/Q4_K_R4 NUMA weights. Admission checks the model's
block-32 activation contract, formats, shapes and workspace capacity instead
of excluding every V4 model. The adapter retains BF16 projection rounding,
SwiGLU clipping, route scores before the down-input BF16/FP8 boundary, and
ascending expert-ID reduction. Both projections use signed-max GGML Q8_K
quants with FP32 scales. The shared MMQ tile loop uses V4.1 loaders and MMA
fragments that form integer activation sums instead of rounding scale/sum
metadata to half precision. Matrix accumulation can still change rounding
relative to the NUMA scalar oracle; bitwise CPU/GPU equality is not promised.
V4 block-128, shared experts inside this operator,
and other format/activation combinations retain the per-expert fallback.
The V4.1 GGUF fallback also applies the required down-input FP8 boundary.

V4.1 CPU input preparation fuses source conversion, FP8 quantization and
GGML encoding across the existing worker pool with reusable per-row scratch.
It skips the redundant pre-FP8 Q8 encoding when no unquantized shared expert
needs it. This preserves CPU/GPU expert scheduling and adds no environment
switch. `cuda_v41_q2_moe_prefill` checks both GPUs at 33, 65, 128, 408, 1023,
1024, 1041 and 4096 rows against NUMA and independent scalar references, including zeros,
negative/zero route scores, clipping, selected subsets, canonical/R4 weights,
NUMA shards, immutable inputs and rejection of unsupported math/shapes.
The `_small` and `_model_shape` tests cover cancellation-sensitive 256-wide
inputs and the model's 5120 × 2304 expert dimensions, respectively.

Scratch includes the current worker's restored packed weights, projection upload
staging, route metadata, grouped MMQ products and activations. V4.1 uses two staging
buffers so a high-priority stream can upload/restore down weights during gate/up
MMQ; an event gates the down projection. Other formats use one staging buffer.
V4.1 batches of at least 1024 rows use 64-row compute tiles while retaining
16-row route padding, with guarded reads for each expert's last tile. Scratch is reused across
layers on the same device, separately from the expert-cache payload budget.
Admission checks the entire selected subset, workspace size and available
memory before uploading weights. Shared experts inside the operator,
incompatible shapes/types, small decode batches, CUDA Graph capture and
insufficient memory retain the existing per-expert implementation.
Q8 activation quantization can change logits and generated tokens.

The grouped path quantizes each gate/up input token once and gathers packed Q8
blocks into the expert route layout. Its compact input reuses the product
buffer before matrix multiplication, so the persistent workspace size does
not grow. Gather and down-input quantization skip rows beyond the device-side
active route count while explicitly zeroing padding within active expert
tiles. Q2_0 tiles use aligned 16-bit loads and register byte permutations;
their MMA accumulation order and Q8 scale rounding remain unchanged.

The ordinary Q2_0 Dense path also accepts 1–8-row Q8/DP4A MMVQ for
FP32/FP16/BF16. It requires 64-column alignment and at most 32 KiB of staged
Q8 activation per block; other shapes retain the existing fallback. This
Dense change adds activation quantization and can change generated tokens.
Final deployment measurements are listed in the [Qwen4 benchmark](benchmarks/qwen4_exp_en.md#gpu-resident-gguf-experts).

`cuda_gguf_moe_host` checks the CPU R4 repacker against an independent decoded
weight oracle, cross/non-cross gate/up layouts, selected subset changes,
NUMA row shards, both GPUs, three activation types and immutable host storage.

### GLM compact NVFP4 disk hierarchy

With `--moe_device disk`, a GLM compact E4M3 NVFP4 checkpoint retains only
file offsets, raw scale locations and tensor multipliers during loading.
Routed experts are read with the disk backend's bounded direct-I/O buffers;
only requested experts are packed into the native compact NUMA/CUDA layout.
No full-model NUMA registration or expert warmup snapshot is created.
This path requires the NUMA backend and BF16 activations. Existing disk
fallbacks remain available for other weight formats.

`--moe_cpu_cache` bounds resident compact RAM payload **including the small
staging cache**, while `--moe_cuda_cache` remains a per-GPU payload budget.
Active CPU/GPU work, two read-ahead experts, non-MoE weights, activations and
runtime allocations are additional. These are not process RSS limits; leave
headroom and measure loading, prefill and decode high-water marks together.
For a 64 GiB process target, start with a 40 GiB RAM payload budget and validate
the complete workload before increasing it. CUDA allocations are independently
releasable on eviction. The input checkpoint is never modified.

Both tiers use `MoeFrequencyPolicy` and the existing `--moe_cache_*` controls
(half-life, update interval, replacement count/bytes, heat threshold, margin,
factor, minimum residence, prefill prior and byte ranking). Both tiers observe
all routes, preserving an expert's heat while it moves between RAM and CUDA.
Persistent host and CUDA payloads are exclusive: promotion removes the host
copy, and RAM candidates exclude CUDA residents. Decode admissions occur after
all registered MoE layers have been observed. CUDA plans first; evicted CUDA
records are copied back only if selected by the RAM frequency policy. Prefill
uses the same ownership rule with histogram admission and bounded lookahead.
Payloads are leased until arithmetic and transfers finish; changing a budget
invalidates the old tier state before it is rebuilt.

The bounded host staging area retains hot already-read candidates across
layers. When the RAM budget holds at least one expert, decode updates admit
only available RAM/staging records or selected CUDA victims, without initiating
disk reads merely to populate a cache. Candidate availability does not discard
frequency history, and updating it does not rebuild the policy's heaps. A RAM
budget smaller than one expert retains bounded disk-read fallback for CUDA
admission so that disabling RAM caching still allows the CUDA hot set to adapt.

A CUDA hit needs no disk or RAM payload. On a CUDA miss, RAM hits and demand
reads supply compact weights to NUMA or temporary CUDA execution selected by
the measured overlap scheduler. Resident CUDA work is submitted before disk
reads. The disk path currently uses the calling layer's GPU; it does not use
the separate multi-GPU verifier dispatcher. `get_disk_moe_cache_stats()` reports
RAM/CUDA hits, two-tier misses, source bytes read, uploads, evictions and retained
payload bytes. `disk_bytes` includes admission reads as well as demand reads;
use process I/O counters to measure physical reads and alignment overhead.
For the compact hierarchy, `cpu_cuda_overlap_bytes` measures retained duplicate
host/CUDA payloads; `cuda_demotions` and `cuda_demotion_bytes` count selected
CUDA-to-RAM transfers. Active call leases are not persistent cache ownership.
The original nine-value C statistics ABI is retained; the capacity-bounded v2
API adds the hierarchy counters and is used by the Python wrapper when present.

### GLM-5.3 GGUF hybrid tensor parallelism

GLM-5.3 GGUF supports `--device cuda:0 --tp 0,1 --moe_device disk`.
The TP degree must divide the KDA and MLA head counts, and shard widths must
respect the quantization-block alignment. Each rank owns its
attention heads, recurrent state and KV pages. Attention output, dense-FFN
and shared-expert down projections reduce their rank-local partial sums.
Routing executes on the owner rank. Routed host
experts are evaluated once, using a single process-wide RAM cache; TP does not
load a full host expert copy per rank. `--cuda_shared_expert true` is required. MTP placement and unsupported draft formats follow the [GLM deployment guide](glm5.md); prefix/history reuse is bypassed for hybrid TP. As with ordinary BF16 tensor
parallelism, partitioning changes floating-point accumulation and can change
generated tokens; it does not promise bitwise agreement with serial execution.

With `--moe_device numa`, single-token TP decode overlaps the owner rank's
shared expert with CPU routed experts and streamed GPU misses. Other ranks
submit their own shared projections and meet the owner at the FFN reduction.
CUDA submission threads use available cores outside the pinned NUMA expert
workers when the process CPU affinity allows it. Disk experts and multi-row
GPU assistance retain their pre-MoE coordination because they can use peer
GPUs; the cache policy and dynamic miss-allocation policy are unchanged.

For single-row TP reductions, successfully placed submission threads spin
for at most 1 ms before sleeping at the NCCL host rendezvous. This avoids
scheduler wakeups after short CPU MoE work without taking cores from the
expert workers. Both pre/post submission boundaries, error propagation and
timeouts remain active. Multi-row work and ranks without spare cores use
the default short spin followed by a condition-variable wait.

For the native GLM GGUF disk adapter, the TP owner searches resident experts
across all participating GPUs and launches their work before CPU misses.
Promotions select available capacity or the coldest eligible victim across
those GPUs, keeping the existing frequency admission policy. `--moe_cuda_cache`
still specifies the budget **per GPU**, while `--moe_cpu_cache` specifies one
shared RAM budget. For example, `--moe_cuda_cache 8g --moe_cpu_cache 48g` uses
16 GiB of CUDA expert payload across two ranks and 48 GiB of host payload.
Attention weights, KV state and workspaces are outside those budgets.
GGUF expert records retain their original IQ layout on disk, in RAM and in
the GPU cache; this path does not introduce R4 repacking.

The ordinary GGUF disk cache maintains frequency/recency min-heaps for RAM
and each GPU. Touches update resident keys incrementally; aging rebuilds a
heap once per epoch. This removes a full-model victim scan from repeated
promotions without changing admission or eviction order. GPU buffers are
released only after all resident expert work has been collected.
An admission can reuse an evicted GGUF record of exactly the same byte size
on the same device, avoiding a synchronous CUDA free/allocation pair. The
record is handed directly to its replacement; trimming and unloading still
release storage, and there is no additional GPU buffer pool outside the budget.

Native GLM GGUF CUDA expert projection accepts batches of input rows without
changing Q8_K quantization, BF16 rounding or expert-ID accumulation order.
Disk prefill submits all rows assigned to one temporary expert together;
resident-cache calls use bounded 32-row tiles (a tiling choice, not a model
batch-size limit). Both serial and TP execution use this path. The disk-cache
test compares batched per-route output bitwise against individual-row calls
for all four supported IQ gate/down pairs, on both GPUs, including absent
experts and zero/negative routing scores.

For GLM with `--moe_device numa`, `--moe_cuda_cache 0` disables resident
expert payloads while retaining the measured decode split between NUMA and
temporary GPU uploads. The same scheduler runs for serial layer placement
and on the host-expert owner of TP. CPU compute, PCIe transfer and staged GPU
compute timings determine the split; it is not a fixed number of experts.
Temporary upload/workspace buffers still use VRAM, but have zero persistent
expert slots and perform no cache admission. Supported GGUF layouts borrow
the registered NUMA weight shards; any required GPU layout restoration uses
bounded staging storage rather than a full host snapshot.

GLM GGUF NUMA hybrid inference with multiple TP devices distributes complete
cached experts across those devices by default for IQ2_XXS/IQ2_S gate/up and IQ3_XXS/IQ4_XS
down. Expert `e` belongs to `devices[e % devices.size()]`, using the configured
TP device order. Each GPU has its own frequency policy and cache budget, and
admits only its assigned experts. Replacement-count and upload-byte limits
apply per GPU. Different per-device capacities are allowed. No additional mode
flag or environment variable is needed when `--moe_cuda_cache` is enabled.

Both projections keep the native NUMA/R4 layout. A cache hit runs entirely on
its owner GPU, without exchanging intermediate gate/up activations between
cards. Each route's FP32 output is gathered for the existing ordered BF16
reduction; GPU-local partial reductions are not substituted. Cache misses
retain the CPU/multi-GPU dynamic dispatcher and may execute on any participating
GPU regardless of permanent cache ownership.

Decode and small-batch verify (up to 9 rows) observe routes on their owner and
update caches after the step. Large prefill uses the same ownership when
assigning GPU experts, fills native records during upload, and reuses them in
later chunks and decode. The GLM TP device list is also passed to the NUMA
prefill workers, so every owner GPU participates. Prefill cache publication
waits for the payload to be ready. Ordinary GGUF profiling calls on these same
weights fall back from the canonical-record streaming adapter; they must not
read native records as canonical data or overwrite native slots with restored
payloads. Zero-cache execution keeps dynamic miss offload without persistent slots.

Logical route counters count each expert invocation once.
`fastllm_moe_cuda_cache_ep_stats(device, values)` reports device count, local
slots, occupied local slots, local payload bytes, locally computed cache-hit
routes and cumulative whole-expert upload bytes. Hit routes can be summed across
GPUs; the per-device totals need not match.

### Qwen4 hybrid MTP graph capture

By default, single-GPU Qwen3.8-Flash-Next hybrid MTP owns graph segments
per request and verifier length. Workspace reservation is always enabled: the
eager warmup records pooled allocation sizes, then capture reserves sufficient
blocks outside capture before returning them to the graph pool. This avoids
relying on warmup scratch that another graph has since pinned. Capacity failure
falls back to eager execution. Reservation can increase temporary VRAM use; it
does not change the configured expert-cache budget.

The default limit remains one new segment per stage invocation. Short verifier
lengths may not finish capturing during a 1024-token response. Set the generic
capture budget to front-load more shapes during warmup:

```bash
export FASTLLM_CUDA_GRAPH_CAPTURE_BUDGET=8
```

The capture budget is clamped to 1–128. TP honors it for the first compatible
graph-reuse request; ordinary short-context or internal warmup requests retain
the one-segment limit. A reusable TP request defaults to eight if the variable
is unset. TP records allocation demand per rank and reserves each device's
workspace before all ranks enter capture. Larger values front-load capture work
into warmup and are not necessarily faster. Expert routing, weights, MTP
acceptance rules and the per-layer CPU/GPU synchronization are unchanged.

Validation should include complete generation and repeated timings without a
GPU profiler. CUDA Graph node tracing materially changes launch overhead and
should be used to inspect submission patterns, not to report production TPS.

### Reusing Qwen4 graphs between serving requests

For a single CUDA device, CUDA layer PP, or CUDA TP with MTP, graph-slot
reuse is enabled automatically for compatible requests. Use `--max_batch 1`,
fixed startup KV reservation, greedy text generation, and disabled
history/prefix caching. Set `FASTLLM_CUDA_GRAPH_CAPTURE_BUDGET` when the warmup
should capture more verifier lengths up front.

The first compatible request is the capture warmup. Run a representative full
request before timing or accepting production traffic so ordinary decode and
all required MTP verifier lengths have time to warm and capture. For the
16K-input/1K-output benchmark, use that complete shape as the warmup. This does
not capture every possible shape during model construction.

One model-owned serving slot (one cache per rank for TP) keeps the target/draft graphs, KV page tables,
linear-attention state allocations, QSA buffers and MTP checkpoint storage at
stable addresses. Finishing a successful request retains that slot and releases its logical KV
page references before the scheduler admits another request. Reusing it
clears token history, logical KV/QSA lengths, recurrent state and pending draft
outputs without moving captured storage. The existing pointer, dtype, shape
and capacity checks still guard replay.

After the first compatible request, target and draft capture are frozen for
that slot. Captured variants replay; unseen or invalidated variants run eager
without capturing during later requests. A too-short warmup can therefore
leave variants eager until the slot is retired and warmed again.

This implementation only reuses prompts at least as long as the QSA
indexer budget. Multimodal input, non-greedy generation, prefix/history
restore and short-context requests keep their existing paths. Target-only TP
keeps its existing cache-reuse behavior. An incompatible
request retires the idle slot before using the bounded KV pool. Cancellation,
request errors or forward exceptions discard the slot. The next compatible
request then starts a new warmup. At most one completed slot is retained;
its graph/workspace memory stays allocated between requests and must fit
alongside the configured expert cache and KV reservation.

`qwen4_gguf_test --graph-slot-reset` validates history reset, freeze
propagation and stable QSA/MTP checkpoint storage on the same or different CUDA
devices. PP synchronizes every participating device before resetting shared
request state; TP resets each rank’s target and draft state and returns its
logical KV pages before the next admission.

For PP with MTP, explicitly select CPU embedding before creating the model
(`ftllm.llm.set_cuda_embedding(False)`). Otherwise Graph mode defaults to CUDA
embedding, and the target’s first stage and the draft’s last stage can move
the same full embedding weight between GPUs. This is separate from expert
cache residency and from graph-slot reuse.

### Qwen4 TP MTP draft placement and sampling

TP MTP expert shards are kept resident on each rank’s GPU, outside the
target’s bounded expert cache. Target experts retain their CPU/NUMA policy.
The draft’s GPU weights and workspaces still count against the total device
memory budget.

For a canonical Q8_0 or Q6_K head, `FASTLLM_MTP_DRAFT_VOCAB` selects draft-only
vocabulary rows before the target head is split. The selected rows are then
partitioned across TP ranks with 256-row-aligned boundaries. Token mapping and
TopK tie ordering use the original subset-row positions. A subset too small
to give every rank an aligned shard retains the full-vocabulary TP path.
Target verification always uses the full vocabulary. TP sampling and
device-chained greedy proposals also keep the full draft head.

For single-GPU Qwen4 MTP with `FASTLLM_MTP_DRAFT_VOCAB`, set
`FASTLLM_DRAFT_QUANT=nvfp4_head` or `nvfp4` to convert the draft shortlist to NVFP4
on supported CUDA devices. The full Q6_K or Q8_0 target remains unchanged.
Only one draft shortlist is stored. Without this opt-in, or if the shape
is unsupported, the shortlist retains its GGUF encoding. Sampled proposals
use the actual draft distribution mapped back to target token IDs. Check
acceptance and tokens per second as well as time per round.

The draft Graph includes local TopK and confidence reduction. Each rank reads
back one compact tuple containing its row ID, local top probability and maximum
logit. The host merges candidates and reconstructs the global subset softmax
denominator without gathering full logits. Reuse and freeze rules above also
apply to these draft graphs.
