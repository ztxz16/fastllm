"""Opt-in startup policy for the shared hybrid capacity planner.

Scores rank configurations for interactive use. They are deliberately estimates,
not advertised throughput: routing locality and the real workload are unknown.
"""
import copy
import ctypes
import itertools
import json
import math
import os
from pathlib import Path

from . import hybrid_auto as memory


def muse_weight_dtype(quant):
    """Select the fallback dtype. Packed Muse layers retain their native format."""
    if quant.get("quant_method") == "fractional_q4" or quant.get("format") == "int-quantized":
        return "bfloat16"
    if quant.get("quant_method") == "modelopt":
        layers = (quant.get("quantized_layers") or {}).values()
        if ("NVFP4" in str(quant.get("quant_algo", "")) or
                any("NVFP4" in str(layer.get("quant_algo", "")) for layer in layers if isinstance(layer, dict))):
            return "bfloat16"
    weights = [group.get("weights") or {} for group in (quant.get("config_groups") or {}).values()]
    if any(w.get("type") == "float" and w.get("num_bits") == 4 for w in weights):
        return "bfloat16"
    if any(w.get("type") == "float" and w.get("num_bits") == 8 and
           w.get("block_structure") == [128, 128] for w in weights):
        return "fp8_e4m3"
    return "auto"


def apply_model_defaults(args, metadata):
    """Apply model-specific auto defaults before speculative setup/budgeting."""
    if metadata.get("general.architecture") == "deepseek41":
        metadata = memory.gguf.deepseek_v41_config(metadata)
    config = metadata.get("text_config", metadata)
    if not getattr(args, "auto", False):
        return
    family = config.get("model_type", metadata.get("model_type"))
    explicit = set(getattr(args, "_auto_explicit", ()))
    speculation = {"mtp", "dspark", "speculative_algorithm", "speculative_draft_model_path",
                   "draft_tokens", "speculative_num_draft_tokens", "speculative_dspark_block_size"}
    loop_model = metadata.get("model_type") == "sensenova_loop"
    muse = family in ("muse_glimmer", "muse_glimmer_text") or metadata.get("general.architecture") in (
        "muse-glimmer", "muse_glimmer")
    if muse or loop_model or family in ("qwen3_5", "qwen3_5_text"):
        if "max_batch" not in explicit and args.max_batch <= 0:
            args.max_batch = 1 if loop_model else 4
        if "cuda_embedding" not in explicit:
            args.cuda_embedding = True
        if (not muse and not loop_model and not explicit & speculation and not (args.mtp or args.dspark or args.speculative_algorithm or
                                                args.speculative_draft_model_path) and
                int(config.get("mtp_num_hidden_layers", 0)) == 1 and
                (Path(args.path) / "mtp.safetensors").is_file()):
            args.mtp, args.speculative_algorithm = 5, "mtp"
        return
    if family not in ("deepseek_v41", "deepseek_v41_text"):
        return
    if "speculative_dspark_confidence_threshold" not in explicit:
        args.speculative_dspark_confidence_threshold = 0.0
    if not explicit & speculation and not (args.mtp or args.dspark or args.speculative_algorithm or
                                           args.speculative_draft_model_path) and (
            config.get("gguf_architecture") != "deepseek41" or
            int(config.get("num_nextn_predict_layers", 0)) > 0):
        args.dspark, args.speculative_algorithm = 5, "dspark"
    if "fast_prefill" not in explicit:
        args.fast_prefill = True


def default_kv_dtype(model, metadata):
    """Pack V4.1's already fake-quantized KV without another rounding step."""
    if model.family == "muse_glimmer" or metadata.get("model_type") == "sensenova_loop":
        return "bfloat16"
    if model.family != "deepseek_v41":
        return "float16"
    config = metadata.get("text_config", metadata)
    # Match native V41EnvFlag: even the string "false" enables this debug flag.
    fake_quant_disabled = os.environ.get("FASTLLM_DSV41_DISABLE_FAKE_QUANT", "0") not in ("", "0")
    dim, index_dim = int(config.get("head_dim") or 0), int(config.get("index_head_dim") or 0)
    if (not fake_quant_disabled and
            dim > 0 and dim % 32 == 0 and index_dim > 0 and index_dim % 32 == 0):
        # Compressed KV: E2M1 + E4M3/16; index keys: E2M1 + UE8M0/32.
        # FP8 storage would use a different scale grid and is not lossless.
        return "fp4"
    return "float16"


def cuda_hardware():
    """Read visible CUDA ordinals, bandwidth bounds and peer access capability."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as error:
        raise ValueError("--auto requires the Linux NVIDIA CUDA driver") from error
    signatures = {
        "cuInit": [ctypes.c_uint],
        "cuDeviceGetCount": [ctypes.POINTER(ctypes.c_int)],
        "cuDeviceGet": [ctypes.POINTER(ctypes.c_int), ctypes.c_int],
        "cuDeviceGetAttribute": [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int],
        "cuDeviceGetPCIBusId": [ctypes.c_char_p, ctypes.c_int, ctypes.c_int],
        "cuDeviceCanAccessPeer": [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int],
    }
    for name, signature in signatures.items():
        fn = getattr(driver, name)
        fn.argtypes, fn.restype = signature, ctypes.c_int
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
        raise ValueError("--auto requires a visible CUDA GPU")
    devices, handles = {}, {}
    for ordinal in range(count.value):
        handle = ctypes.c_int()
        if driver.cuDeviceGet(ctypes.byref(handle), ordinal):
            raise ValueError("--auto cannot inspect CUDA device %d" % ordinal)
        handles[ordinal] = handle.value
        def attr(number, fallback):
            value = ctypes.c_int()
            return value.value if driver.cuDeviceGetAttribute(ctypes.byref(value), number, handle.value) == 0 and value.value > 0 else fallback
        bus = ctypes.create_string_buffer(32)
        pci = ""
        if driver.cuDeviceGetPCIBusId(bus, len(bus), handle.value) == 0:
            pci = bus.value.decode("ascii").lower()
        # sysfs is keyed by PCI identity, never by nvidia-smi's device index.
        link = 12e9
        try:
            path = Path("/sys/bus/pci/devices") / pci
            # Idle GPUs downshift their current PCIe generation. Budget with
            # the endpoint's negotiated-width/max-speed bound, not idle speed.
            speed = float((path / "max_link_speed").read_text().split()[0])
            lanes = int((path / "current_link_width").read_text())
            if speed > 0 and lanes > 0:
                link = speed * 1e9 * lanes / 8 * .8
        except (OSError, ValueError):
            pass
        devices[ordinal] = {"sm": attr(16, 40), "clock_khz": attr(13, 1000000),
                            "memory_bandwidth": 2 * attr(36, 5000000) * 1000 * attr(37, 256) / 8,
                            "link_bandwidth": link, "capability": attr(75, 7) * 10 + attr(76, 0)}
    peers = {}
    for a in devices:
        for b in devices:
            value = ctypes.c_int()
            peers[a, b] = a == b or (driver.cuDeviceCanAccessPeer(ctypes.byref(value), handles[a], handles[b]) == 0 and bool(value.value))
    return devices, peers


def cpu_threads():
    """Honor overrides; bound automatic workers by affinity and CPU quota."""
    if "FT_THREADS" in os.environ:
        return int(os.environ["FT_THREADS"])
    if "FASTLLM_NUMA_THREADS" in os.environ:
        nodes = max(1, len(list(Path("/sys/devices/system/node").glob("node[0-9]*"))))
        requested = int(os.environ.get("FT_NUMAS", "0"))
        if 0 < requested <= nodes:
            nodes = requested
        return int(os.environ["FASTLLM_NUMA_THREADS"]) * nodes
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)
    cores = set()
    for cpu in affinity:
        try:
            path = Path("/sys/devices/system/cpu/cpu%d/topology" % cpu)
            cores.add(((path / "physical_package_id").read_text(), (path / "core_id").read_text()))
        except OSError:
            cores.add((0, cpu))
    from .cpu_tuning import thread_limit
    return thread_limit(len(cores))


def topologies(args, explicit, hardware, gpu, family=None):
    from .util import _uses_thread_tp, _normalize_thread_tp_arg
    fixed_tp = args.tp if "tp" in explicit else os.environ.get("FASTLLM_TP", "")
    fixed_device = "device" in explicit and bool(args.device)
    if _uses_thread_tp(fixed_tp) or fixed_device:
        trial = copy.copy(args)
        trial.tp = _normalize_thread_tp_arg(fixed_tp) if fixed_tp else "off"
        if not fixed_device:
            trial.device = "cuda:0"
        mode, mapping = memory.devices(trial)
        yield trial.device, trial.tp, mode, mapping
        return
    by_capacity = sorted(gpu, key=lambda d: (-gpu[d]["free"], d))
    subsets = [(d,) for d in by_capacity]
    subsets += [tuple(sorted(by_capacity[:n])) for n in range(2, len(by_capacity) + 1)]
    for ids in subsets:
        if len(ids) == 1:
            yield "cuda:%d" % ids[0], "off", "pp", {ids[0]: 1}
            continue
        sm = [hardware[d]["sm"] for d in ids]
        divisor = math.gcd(*sm)
        mapping = {d: hardware[d]["sm"] // divisor for d in ids}
        if len(set(sm)) == 1:
            device = "cudapp=" + ",".join(str(d) for d in ids)
        else:
            device = repr({"cuda:%d" % d: weight for d, weight in mapping.items()})
        yield device, "off", "pp", mapping
        # V4.1 currently requires explicit TP opt-in. Other families retain
        # their automatic TP candidates and the existing capacity checks.
        if (family != "deepseek_v41" and "tp" not in explicit and not fixed_tp and
                (len(ids) == 2 or family == "qwen35" and len(ids) == 4) and
                len({hardware[d]["capability"] for d in ids}) == 1 and max(sm) <= min(sm) * 1.2):
            yield "cuda:" + ",".join(map(str, ids)), "cuda:" + ",".join(map(str, ids)), "tp", {d: 1 for d in ids}


def capacity_pp_topologies(model, costs, layouts, gpu):
    """Try contiguous expert partitions when compute-balanced PP cannot fit.

    Quantized layers need not have equal sizes. Minimize the largest fraction
    of a card occupied by resident experts; the capacity solver subsequently
    checks dense weights, KV, workspaces and host memory without relaxing them.
    """
    prefix = [0]
    for size in costs[0][:model.layers]:
        prefix.append(prefix[-1] + size)
    seen = {tuple(mapping.items()) for _, _, mode, mapping in layouts if mode == "pp"}
    for _, _, mode, mapping in layouts:
        ids = list(mapping)
        if mode != "pp" or len(ids) < 2:
            continue
        states = {0: (0., ())}
        for device in ids:
            next_states = {}
            for end in range(1, model.layers + 1):
                options = ((max(score, (prefix[end] - prefix[start]) / max(1, gpu[device]["free"])),
                            counts + (end - start,))
                           for start, (score, counts) in states.items() if start < end)
                best = min(options, default=None)
                if best is not None:
                    next_states[end] = best
            states = next_states
        for _, counts in states.values():
            divisor = math.gcd(*counts)
            weighted = {d: n // divisor for d, n in zip(ids, counts)}
            key = tuple(weighted.items())
            if key not in seen:
                seen.add(key)
                yield repr({"cuda:%d" % d: n for d, n in weighted.items()}), "off", "pp", weighted


def latency_score(candidate, model, costs, args, mode, mapping, hardware, peers):
    """Relative latency for a 4K prompt + 512 outputs; no model reload/search.

    Dense bandwidth, active expert traffic, PCIe streaming and TP collectives
    compete with chunk-dependent cache capacity. Cache locality is a smooth
    prior, not a measured cache hit rate. Keep this policy separate from safety.
    """
    experts, dense, common, _, _, _ = costs
    resident = sum(size for layer, size in enumerate(experts)
                   if memory.expert_layer(layer, model) < candidate["resident_layers"])
    if args.mtp and model.family == "qwen4":
        resident += sum(experts[model.layers:])
    host = sum(experts) - resident
    ids = list(mapping)
    single_bandwidth = min(hardware[d]["memory_bandwidth"] for d in ids) * .45
    bandwidth = single_bandwidth
    link = min(hardware[d]["link_bandwidth"] for d in ids)
    compute = min(hardware[d]["sm"] * hardware[d]["clock_khz"] * 1000 for d in ids) * 256
    if mode == "tp":
        bandwidth *= len(ids)
        compute *= len(ids)
        link *= len(ids)
    cpu_bandwidth = max(1, args.threads) * 1.0e9
    cache = candidate.get("moe_cuda_cache_per_device", dict.fromkeys(ids, candidate["moe_cuda_cache"]))
    covered = min(host, sum(cache.values()))
    hit = (covered / host) ** .6 if host else 1.
    active = min(1., max(model.topk, args.moe_experts) / model.experts)
    misses = host * active * (1 - hit)
    # CPU experts and streamed GPU misses overlap in the shared hybrid runtime.
    miss_time = misses / (cpu_bandwidth + link * .5)
    if args.moe_device == "disk" and host:
        ram_hit = min(1., candidate["moe_cpu_cache"] / host) ** .6
        miss_time += misses * (1 - ram_hit) / .8e9
    # Common tensors (notably the output head) are not uniformly TP sharded.
    dense_time = sum(dense) / bandwidth + common / single_bandwidth
    gpu_time = (resident * active + host * active * hit) / bandwidth
    if mode == "tp" and len(ids) > 1:
        peer = all(peers.get((a, b), False) for a in ids for b in ids)
        # Attention and MoE each merge their tensor-parallel output.
        communication = 2 * model.layers * (len(ids) - 1) * (24e-6 if peer else 65e-6)
    # PP only transfers the activation at stage boundaries.
    else:
        communication = max(0, len(ids) - 1) * 20e-6
    decode = dense_time + max(gpu_time, miss_time) + communication + model.layers * 20e-6
    prompt = min(4096, candidate["context_tokens"])
    chunk = candidate["chunked_prefill_size"]
    active_params = model.layers * 3 * model.hidden * model.intermediate * max(model.topk, args.moe_experts)
    prefill = prompt * (2 * active_params + sum(dense) + common) / compute
    prefill_covered = max(0, covered - candidate.get("prefill_workspace_loan_bytes", 0))
    prefill += max(0, host - prefill_covered) * math.ceil(prompt / chunk) / (link + cpu_bandwidth)
    prefill += math.ceil(prompt / chunk) * model.layers * 50e-6
    # Long single-request decode dominates this interactive default. Explicit
    # concurrency adds value to TP's parallel compute; it never changes capacity.
    return prefill + 512 * decode * max(1, args.max_batch)


def _deepseek_priority(candidate, model, backend=None):
    """Soft targets shared by topology-local and final candidate selection."""
    chunk = candidate["chunked_prefill_size"]
    # Fully resident experts need no additional cache. Otherwise fill the
    # per-GPU cache target before spending more memory on a larger chunk.
    cache = (3 * memory.GiB if candidate["resident_layers"] == model.layers
             else candidate["moe_cuda_cache"])
    # Disk streaming rereads/reuploads the active expert set once per chunk.
    # Reach the 4K interactive prompt before growing its cache. The capacity
    # solver accounts for route skew, pinned staging and the full context.
    streamed_disk = ((backend or candidate.get("moe_device")) == "disk" and
                     model.disk_prefill.get("streamed_mmq", False) and
                     chunk > 32 and
                     candidate.get("expert_transport_bytes_per_device", 0) > 0)
    # Once these targets are met, compare predicted latency. An unbounded
    # chunk preference otherwise discards a faster fully resident GPU plan
    # before its decode cost is considered.
    return memory.interactive_moe_priority(chunk, cache, 4096 if streamed_disk else 1024)


def _requested_qsa_pool(args, model):
    """Consume an explicit Qwen4 hot-cache size on the private planning copy."""
    from .util import _arg_enabled, _fastllm_env_flag_enabled
    if args.kvmem is None or model.family != "qwen4":
        return 0
    options = json.loads(args.kvmem)
    if (not isinstance(options, dict) or set(options) - {"resident_tokens", "host_mib"} or
            options.get("host_mib", "auto") != "auto"):
        raise ValueError("Qwen4 --auto expects --kvmem TOKENS; use manual placement for custom KVMem JSON")
    resident = options.get("resident_tokens")
    if type(resident) is not int or resident <= 0 or resident % 4:
        raise ValueError("Qwen4 --kvmem must be a positive multiple of 4")
    if not model.streamed_kv or args.atype != "float16" or _fastllm_env_flag_enabled("FASTLLM_SKIP_WARMUP"):
        raise ValueError("Qwen4 --kvmem requires supported QSA geometry, FP16 compute and warmup")
    # Qwen4 owns its recurrent checkpoints. Never enable the generic chat cache.
    if "cache_history" in getattr(args, "_auto_explicit", ()) and _arg_enabled(args.cache_history):
        if "prefix_cache" in args._auto_explicit and not _arg_enabled(args.prefix_cache):
            raise ValueError("Qwen4 --kvmem history reuse requires --prefix_cache true")
        args.prefix_cache = "true"
    if not resident <= args.max_context_length <= args.tokens <= args.max_context_length * args.max_batch:
        raise ValueError("Qwen4 --kvmem requires resident <= context <= tokens <= context * max_batch")
    args.cache_history = "false"
    return resident


def _grow_qsa_window(args, plan, native_context, solve):
    """Let one request borrow the shared pool, then grow the pool if it fits."""
    # Shorter native windows may still share a larger pool across requests.
    limit = min(max(native_context, args.max_context_length * args.max_batch), 1048576)
    trial = copy.copy(args)
    # Recheck the chosen placement only. A longer window must not demote
    # experts, shrink the prefill chunk, or reduce the serving batch.
    trial.moe_device_layers = plan["moe_device_layers"]
    trial.chunked_prefill_size = plan["chunked_prefill_size"]
    # Never go to 98% solely to grow the pool. If the initial batch
    # needs it, leave a margin for late graph captures on every rank.
    automatic_ratio = "gpu_mem_ratio" not in getattr(args, "_auto_explicit", ())
    ratio_limit = max(.95, plan["gpu_mem_ratio"])
    step = 32768
    low, high = args.max_context_length // step, (limit + step - 1) // step
    while low < high:
        mid = (low + high + 1) // 2
        window = min(mid * step, limit)
        trial.max_context_length = min(window, native_context)
        trial.tokens = max(args.tokens, window)
        try:
            candidate = solve(trial)
        except ValueError:
            high = mid - 1
            continue
        if automatic_ratio and candidate["gpu_mem_ratio"] > .95:
            headroom = min(budget - candidate["gpu_estimated_bytes"][d]
                           for d, budget in candidate["gpu_budget_bytes"].items())
            if candidate["gpu_mem_ratio"] > ratio_limit or headroom < 256 * memory.MiB:
                high = mid - 1
                continue
        low, plan = mid, candidate
    args.max_context_length = plan["context_tokens"]
    args.tokens = plan["total_tokens"]
    # Refine the chunk only after settling capacity. A failed optional
    # refinement must not discard the working window or increase the ratio.
    if args.chunked_prefill_size == "auto" and plan["moe_device_layers"] == 0:
        trial.max_context_length, trial.tokens = args.max_context_length, args.tokens
        trial.chunked_prefill_size = "auto"
        try:
            larger = solve(trial, refine_chunk=True)
        except ValueError:
            return plan
        if (larger["gpu_mem_ratio"] <= plan["gpu_mem_ratio"] and
                larger["chunked_prefill_size"] > plan["chunked_prefill_size"]):
            return larger
    return plan


def kv_residencies(args, model):
    """Supported exact streaming pools, without changing context capacity."""
    from .util import _fastllm_env_flag_enabled
    if (not model.streamed_kv or model.family != "qwen4" or args.kvmem is not None or
            args.atype != "float16" or
            not args.max_context_length <= args.tokens <= args.max_context_length * args.max_batch or
            _fastllm_env_flag_enabled("FASTLLM_SKIP_WARMUP")):
        return [0]
    # Preserve the placement policy for callers who did not request KVMem.
    prefix = args.prefix_cache or os.environ.get("FASTLLM_PREFIX_CACHE", "")
    history = args.cache_history
    if any(str(v).lower() not in ("false", "0", "off") for v in (prefix, history)):
        return [0]
    return [0] + [n for n in (32768, 16384, 8192) if n < args.max_context_length]


def full_kv_has_expert_room(candidate, model, costs, mode, mapping, mtp):
    """Full KV is roomy only if each GPU can also hold all its experts."""
    if "kvmem" in candidate:
        return False
    host = dict.fromkeys(mapping, 0)
    for layer, size in enumerate(costs[0]):
        if layer < candidate["resident_layers"] or (mtp and layer >= model.layers):
            continue
        devices = list(mapping) if mode == "tp" else [memory.layer_device(layer, model.layers, mapping)]
        for device in devices:
            host[device] += math.ceil(size / len(devices))
    cache = candidate.get("moe_cuda_cache_per_device", dict.fromkeys(mapping, candidate["moe_cuda_cache"]))
    return all(candidate["gpu_estimated_bytes"][d] + max(0, host[d] - cache[d]) <=
               candidate["gpu_budget_bytes"][d] for d in mapping)


def mixed_disk_plan(args, baseline, metadata, tensors, model, gpu, ram, ratio):
    """Keep the selected GPU prefix/chunk; maximize a contiguous NUMA prefix.

    The remaining disk weights must have the requested RAM cache coverage.
    This is metadata-only capacity arithmetic, not a throughput prediction.
    """
    trial = copy.copy(args)
    for name in memory.AUTO_OPTIONS:
        if getattr(trial, name) == "auto":
            setattr(trial, name, baseline[name])
    trial.gpu_mem_ratio = baseline["gpu_mem_ratio"]
    resident = baseline["resident_layers"]
    trial.moe_device, trial.moe_device_layers = "numa", model.layers - resident
    trial.moe_cuda_cache, trial.moe_cpu_cache = "auto", 0
    mode, mapping = memory.devices(trial)
    try:
        prepared, costs, _ = memory.prepare(trial, metadata, tensors, model, mode, mapping)
    except ValueError:
        return None  # Keep disk when the weight format has no host cache path.
    experts, dense, common, host, largest, snapshot = costs
    implicit_embedding = 0
    if not prepared.low_gpu_mem and not prepared.cuda_embedding:
        embedding_args = copy.copy(prepared)
        embedding_args.cuda_embedding = True
        implicit_embedding = max(0, memory.weight_costs(tensors, model, embedding_args)[2] - common)
    disk_transport = baseline["expert_transport_bytes_per_device"]
    disk_staging = baseline["expert_host_staging_bytes"]
    disk_workspace = baseline["workspace_bytes_per_device"] - disk_transport
    # Separate NUMA and disk upload rings persist together. Activation scratch
    # is reusable, so budget the larger backend workspace plus both rings.
    for boundary in range(model.layers - 1, resident, -1):
        kept = [size if memory.expert_layer(i, model) < boundary or i in getattr(model, "eager_expert_layers", ()) else 0
                for i, size in enumerate(experts)]
        disk_bytes = sum(experts) - sum(kept)
        if not disk_bytes:
            continue
        adjusted = (kept, dense, common + disk_transport,
                    host + disk_staging, largest, snapshot)
        try:
            capacity = memory.plan(prepared, model, adjusted, mode, mapping, gpu, ram,
                                   implicit_embedding_bytes=implicit_embedding, disk_experts=True)
        except ValueError:
            continue
        workspace = capacity["workspace_bytes_per_device"] - capacity["expert_transport_bytes_per_device"]
        extra_workspace = max(0, disk_workspace - workspace)
        cpu_cache = min(disk_bytes, capacity["host_budget_bytes"] - capacity["host_estimated_bytes"] - extra_workspace)
        cpu_cache = max(0, cpu_cache // memory.MiB * memory.MiB)
        if cpu_cache < math.ceil(disk_bytes * ratio):
            continue
        available = min(capacity["gpu_budget_bytes"][d] - capacity["gpu_estimated_bytes"][d] +
                        capacity["moe_cuda_cache"]
                        for d in mapping) - extra_workspace
        if available < 0:
            continue
        # Independent pools: retain a small host-expert cache and give the rest
        # to disk. Native per-device host overrides cannot exceed disk's scalar.
        host_cache = min(3 * memory.GiB, available // (2 * memory.MiB) * memory.MiB)
        record = math.ceil(max(kept[resident:model.layers], default=0) / model.experts)
        if host_cache < 16 * (record + 256):
            host_cache = 0
        disk_cache = min(disk_bytes, available - host_cache) // memory.MiB * memory.MiB
        host_cache = min(host_cache, disk_cache)
        checked = copy.copy(prepared)
        checked.moe_cuda_cache = host_cache
        adjusted = (kept, dense, common + disk_transport + extra_workspace + disk_cache,
                    host + disk_staging + extra_workspace + cpu_cache, largest, snapshot)
        try:
            plan = memory.plan(checked, model, adjusted, mode, mapping, gpu, ram,
                               implicit_embedding_bytes=implicit_embedding, disk_experts=True)
        except ValueError:
            continue
        front = {}
        for layer in range(resident):
            key = "cuda:%d" % memory.layer_device(layer, resident, mapping)
            front[key] = front.get(key, 0) + 1
        front["numa"] = boundary - resident
        result = dict(baseline, **plan)
        result.update(moe_device="disk", moe_device_layers=model.layers - boundary,
                      moe_cuda_cache=disk_cache, moe_cpu_cache=cpu_cache,
                      numa_layers=boundary - resident, disk_expert_bytes=disk_bytes,
                      disk_cpu_cache_ratio=cpu_cache / disk_bytes,
                      moe_cuda_cache_per_device=dict.fromkeys(mapping, host_cache),
                      autotune_placement={"front": front, "disk_layers": model.layers - boundary})
        result["expert_transport_bytes_per_device"] += disk_transport
        result["workspace_bytes_per_device"] += disk_transport + extra_workspace
        result["expert_host_staging_bytes"] += disk_staging
        checked.moe_device, checked.moe_device_layers = "disk", result["moe_device_layers"]
        checked.moe_cuda_cache, checked.moe_cpu_cache = disk_cache, cpu_cache
        return checked, result
    return None


def _resolve_dense_cuda(args, base, explicit, metadata, tensors, model, info, gpu, ram, numa, graph_enabled):
    """Prefer pure CUDA TP and the longest native context that fits batch 4."""
    target = (base.max_context_length if "max_context_length" in explicit else
              min(model.context, base.max_context_length))
    topology = list(topologies(base, explicit, info, gpu, family=model.family))
    if model.family == "muse_glimmer":
        # The draft borrows the target embedding and the unsharded vocabulary head.
        if model.dflash or base.kvmem:
            topology = [t for t in topology if len(t[3]) == 1 and t[2] != "tp"]
        else:
            topology = [t for t in topology if len(t[3]) == 1 or
                        (t[2] == "tp" and model.tp_kv_heads % len(t[3]) == 0)]
    loop_model = metadata.get("model_type") == "sensenova_loop"
    if loop_model:
        topology = [entry for entry in topology if len(entry[3]) == 1 and entry[2] != "tp"]
    elif not ({"tp", "device"} & explicit):
        parallel = [entry for entry in topology if entry[2] == "tp"]
        if parallel:
            topology = parallel
    topology.sort(key=lambda entry: len(entry[3]))
    rejection = "no supported CUDA topology"
    def attempt(context):
        nonlocal rejection
        for device, tp, mode, mapping in topology:
            trial = copy.copy(base)
            trial.device, trial.tp = device, tp
            trial.moe_device = base.moe_device or ("numa" if numa else "cpu")
            trial.ngram_device = base.ngram_device
            trial.max_context_length = context
            if "tokens" not in explicit:
                trial.tokens = context * trial.max_batch
            try:
                memory.validate_options(trial, model, explicit_kvmem=bool(
                    model.family == "muse_glimmer" and trial.kvmem))
                prepared, costs, notes = memory.prepare(trial, metadata, tensors, model, mode, mapping)
                result = memory.plan(prepared, model, costs, mode, mapping, gpu, ram,
                                     allow_full_gpu=True)
            except ValueError as error:
                rejection = str(error)
                continue
            result.update(device=device, tp=tp, moe_device=trial.moe_device,
                          ngram_device=trial.ngram_device, threads=trial.threads,
                          atype=trial.atype, kv_cache_dtype=trial.kv_cache_dtype,
                          max_context_length=context, tokens=trial.tokens)
            if notes:
                result["notes"] = notes
            return trial, result
        return None

    chosen = attempt(target)
    if chosen is None and "max_context_length" not in explicit and "tokens" not in explicit:
        # Capacity is monotone in context at a fixed batch/topology. Search
        # page-aligned lengths so the fallback is the longest that fits.
        low, high = 4096 // 128, (target - 1) // 128
        while low <= high:
            middle = (low + high) // 2
            candidate = attempt(middle * 128)
            if candidate is None:
                high = middle - 1
            else:
                chosen = candidate
                low = middle + 1
    if chosen is None:
        name = "Muse Glimmer" if model.family == "muse_glimmer" else "Qwen3.5"
        raise ValueError(f"--auto could not find a safe {name} CUDA TP configuration: " + rejection)
    trial, result = chosen
    for name in memory.AUTO_OPTIONS:
        if getattr(trial, name) == "auto":
            setattr(trial, name, result[name])
    for name in (*memory.AUTO_OPTIONS, "device", "tp", "moe_device", "ngram_device",
                 "threads", "atype", "kv_cache_dtype", "max_context_length", "tokens",
                 "max_batch", "cuda_embedding", "mtp", "speculative_algorithm"):
        setattr(args, name, getattr(trial, name))
    automatic = {
        "policy": "sensenova-loop-single-cuda" if loop_model else f"{model.family}-longest-context-pure-cuda-tp",
        "mtp": trial.mtp, "cuda_embedding": trial.cuda_embedding,
        "cuda_graph": graph_enabled,
        "gpu_memory_limit": result.get("auto_gpu_memory_limit"),
        "host_memory_limit": result.get("auto_host_memory_limit"),
        "force_ddr_limit": result.get("force_ddr_limit"),
    }
    if model.family == "muse_glimmer":
        if args.kv_cache_dtype in ("fp8", "fp8_e4m3") or not args.cuda_embedding:
            automatic["cuda_graph"] = False
    else:
        # Dense native MTP prepares the verification workspace on every rank.
        verify_graph_env = "FASTLLM_QWEN35_MTP_VERIFY_CUDA_GRAPH"
        native_mtp = not loop_model and (trial.speculative_algorithm or "mtp").lower() == "mtp"
        if not native_mtp and trial.mtp > 0 and trial.max_batch > 1:
            os.environ.setdefault(verify_graph_env, "0")
        automatic["mtp_verify_cuda_graph"] = os.environ.get(verify_graph_env, "1") != "0"
    result["automatic"] = automatic
    if hasattr(trial, "_cpu_thread_benchmark"):
        result["automatic"]["cpu_thread_benchmark"] = trial._cpu_thread_benchmark
    print("[auto] " + json.dumps(result, sort_keys=True), flush=True)
    return result


def standard_moe_calibration_pair(tensors, model):
    """Select an actual Gate/Up + Down format pair; never pad model dimensions."""
    by_name = {t.name: t for t in tensors}
    pairs = {}
    supported = {2, 6, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42}
    for gate in tensors:
        if gate.name.endswith('.ffn_gate_exps.weight'):
            prefix = gate.name[:-len('ffn_gate_exps.weight')]
            up = by_name.get(prefix + 'ffn_up_exps.weight')
            down = by_name.get(prefix + 'ffn_down_exps.weight')
            if not up or not down or up.kind != gate.kind or not gate.kind.startswith('gguf:') or not down.kind.startswith('gguf:'):
                continue
            pair = (int(gate.kind[5:]), int(down.kind[5:]))
            if not all(k in supported for k in pair):
                continue
            if (gate.shape[-1] != model.hidden or down.shape[-1] != model.intermediate or
                    up.shape != gate.shape):
                continue
            pairs[pair] = pairs.get(pair, 0) + gate.bytes + up.bytes + down.bytes
    if pairs:
        return max(pairs, key=pairs.get)
    # Keep block-16 E4M3 and block-32 E8M0 encodings distinct. The latter
    # uses the native NVFP4_BLOCK_32_E8M0 probe (1009), not a GGUF type.
    packed_fp4 = {-1: set(), 1009: set()}
    for weight in tensors:
        if (weight.kind not in ('U8', 'I8') or not weight.name.endswith('.weight') or
                not memory._is_routed_expert(weight.name) or len(weight.shape) < 2):
            continue
        prefix = weight.name[:-len('.weight')]
        scale = next((by_name[n] for n in (weight.name + '_scale_inv', weight.name + '_scale',
                     prefix + '.scale_inv', prefix + '.scale') if n in by_name), None)
        if not (scale and len(scale.shape) == len(weight.shape) and scale.shape[:-1] == weight.shape[:-1]):
            continue
        for probe, scale_kind, ratio in ((-1, 'F8_E4M3', 8), (1009, 'F8_E8M0', 16)):
            if scale.kind == scale_kind and scale.shape[-1] * ratio == weight.shape[-1]:
                packed_fp4[probe].add(weight.shape[-1] * 2)
    return next(((probe, probe) for probe, columns in packed_fp4.items()
                 if {model.hidden, model.intermediate} <= columns), None)


_QWEN_HYBRID_ENV = (
    "FASTLLM_QWEN38_HYBRID_GRAPH", "FASTLLM_QWEN38_PREFILL_DEQUANT",
    "FASTLLM_QWEN38_PREFILL_ARENA",
    "FASTLLM_QWEN38_PREFILL_REUSE", "FASTLLM_QWEN38_OWNED_PP", "FASTLLM_QWEN38_REMOTE_GRAPH",
)
_AUTO_QWEN_ENV_APPLIED = {}


def _qwen_hybrid_defaults(args, model, tensors, hardware, numa):
    # Graph availability follows placement and backend capability checks,
    # independently of CUDA architecture. Explicit environment values win.
    if (not numa or len(hardware) not in (1, 2) or
            (model.family, model.layers, model.hidden, model.intermediate,
             model.experts, model.topk) != ("qwen4", 48, 2560, 640, 512, 10) or
            args.moe_device in ("cpu", "disk")):
        return {}
    gguf = any(t.kind.startswith("gguf:") and memory._is_routed_expert(t.name)
               for t in tensors)
    # Native and GGUF weights share the hybrid graph paths.
    # Expert operators retain their runtime capability checks and fallbacks.
    defaults = {"FASTLLM_QWEN38_HYBRID_GRAPH": "1"}
    if len(hardware) == 2:
        defaults.update(FASTLLM_QWEN38_OWNED_PP="1", FASTLLM_QWEN38_REMOTE_GRAPH="1")
    # Prefill dequantization is independent of graph and vision placement.
    if any(device.get("capability") != 75 for device in hardware.values()):
        return defaults
    if memory._qwen_q8_rules(args) or gguf:
        defaults["FASTLLM_QWEN38_PREFILL_DEQUANT"] = "1"
    return defaults


def resolve(args, query_gpu, *, hardware=None, ram=None, use_numa=None):
    # Capacity planning reads the same dispatch switches as execution. Roll
    # back automatic switches if planning fails, so retrying another model
    # cannot inherit an incomplete configuration.
    previous = {key: os.environ.get(key) for key in _QWEN_HYBRID_ENV}
    owned = dict(_AUTO_QWEN_ENV_APPLIED)
    for key, value in owned.items():
        if os.environ.get(key) == value:
            os.environ.pop(key)
    _AUTO_QWEN_ENV_APPLIED.clear()
    try:
        return _resolve_impl(args, query_gpu, hardware=hardware, ram=ram, use_numa=use_numa)
    except BaseException:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        _AUTO_QWEN_ENV_APPLIED.update(owned)
        raise


def cuda_graph_enabled():
    from .util import _fastllm_env_flag_enabled
    return "FASTLLM_CUDA_GRAPH" not in os.environ or _fastllm_env_flag_enabled("FASTLLM_CUDA_GRAPH")


def _resolve_impl(args, query_gpu, *, hardware=None, ram=None, use_numa=None):
    """Resolve one --auto invocation transactionally, before model allocation."""
    path = Path(args.path)
    config_path = path / "config.json"
    family = None
    if config_path.is_file():
        with config_path.open() as stream:
            config = json.load(stream)
        family = config.get("model_type")
        if config.get("model_type") == "clover_moe":
            from .clover_config import resolve as resolve_clover
            trial = copy.copy(args)
            result = resolve_clover(trial, query_gpu, config, hardware=hardware, ram=ram)
            vars(args).update(vars(trial))
            return result
    elif path.suffix.lower() == ".gguf" and path.is_file():
        family = memory.gguf.read_gguf_metadata(path, {"general.architecture"}).get("general.architecture")
    if family == "inkling2_loop":
        from .inkling_config import resolve as resolve_inkling
        return resolve_inkling(args, query_gpu, hardware, ram, use_numa)
    if family == "hy_v4_flash":
        from .hy4_config import resolve as resolve_hy4
        return resolve_hy4(args, query_gpu, hardware, ram, use_numa)
    from .env import env
    from .util import _fastllm_env_flag_enabled
    graph_enabled = cuda_graph_enabled()
    explicit = set(getattr(args, "_auto_explicit", ()))
    ratio = getattr(args, "auto_disk_cache_ratio", 0.5)
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("--auto_disk_cache_ratio must be a finite number between 0 and 1")
    base = copy.copy(args)
    for name in memory.AUTO_OPTIONS:
        if name not in explicit:
            setattr(base, name, "auto")
    if "threads" not in explicit or base.threads == -1:
        base.threads = cpu_threads()
    if base.threads < 1:
        raise ValueError("--auto requires positive CPU threads")
    metadata, tensors, model = memory.model_inputs(base)
    apply_model_defaults(base, metadata)
    probe_cuda = hardware is None
    if probe_cuda:
        hardware = cuda_hardware()
    info, peers = hardware
    numa = env.use_numas if use_numa is None else use_numa
    hybrid_defaults = _qwen_hybrid_defaults(base, model, tensors, info, numa)
    if (("threads" not in explicit or args.threads == -1) and
            "FT_THREADS" not in os.environ and "FASTLLM_NUMA_THREADS" not in os.environ and
            model.hidden >= 1024 and model.intermediate >= 256):
        from .cpu_tuning import select_threads
        kinds = {}
        for tensor in tensors:
            if memory._is_routed_expert(tensor.name):
                kinds[tensor.kind] = kinds.get(tensor.kind, 0) + tensor.bytes
        dominant = max(kinds, key=kinds.get, default="")
        use_numa_calibration = ((env.use_numas if use_numa is None else use_numa) and
                                base.moe_device not in ("cpu", "disk"))
        numa_calibration = (use_numa_calibration and model.family == "deepseek_v41" and
                            dominant in ("gguf:12", "gguf:16", "gguf:17", "gguf:29"))
        # Standard calibration uses the actual quantization pair and exact
        # matrix dimensions. The scoped Qwen policy enables it before this
        # selection; a generic padded Q4_K GEMV undersizes the hybrid pool.
        # Other model/hardware policies retain their original calibration.
        pair = (standard_moe_calibration_pair(tensors, model)
                if use_numa_calibration and (hybrid_defaults or model.family == "deepseek_v41") else None)
        if model.family == "deepseek_v41" and pair not in ((-1, -1), (1009, 1009)):
            pair = None  # The existing V4.1 GGUF probe uses its dominant encoding.
        # Native NVFP4 uses the same packed weights with the model's own
        # activation/SwiGLU profile, rather than a Q4_K GEMV approximation.
        numa_calibration = numa_calibration or (
            use_numa_calibration and model.family == "deepseek_v41" and pair in ((-1, -1), (1009, 1009)))
        kind = pair[0] if pair else int(dominant[5:]) if numa_calibration else (16 if 'gguf:16' in kinds else 12)
        workload = ({"numa": True, "rows": max(1, base.max_batch) * (max(base.mtp, base.dspark) + 1),
                     "topk": model.topk} if numa_calibration or pair else {})
        if pair and model.family != "deepseek_v41":
            workload['down_type'] = pair[1]
        probes = {}
        for tensor in tensors:
            probe = tensor.calibration_override
            if probe is not None and memory._is_routed_expert(tensor.name):
                probes[probe] = probes.get(probe, 0) + tensor.bytes
        if probes:
            kind = max(probes, key=probes.get)
            workload = ({"numa": True, "rows": max(1, base.max_batch) * (max(base.mtp, base.dspark) + 1),
                         "topk": model.topk} if use_numa_calibration and model.family == "deepseek_v41" else {})
        base.threads, base._cpu_thread_benchmark = select_threads(
            model.hidden, model.intermediate, kind, base.threads, **workload)
    # Dense Qwen3's graph warmup currently hits stream-capture-unsupported
    # in the deferred CUDA pool. Keep its new auto adapter on eager CUDA;
    # an explicit environment override still opts into graph execution.
    disable_qwen3_graph = model.family == "qwen3" and "FASTLLM_CUDA_GRAPH" not in os.environ
    if disable_qwen3_graph:
        graph_enabled = False
    if (model.family == "deepseek_v41" and "cuda_slab" not in explicit and
            any(t.preserve_source and memory._is_routed_expert(t.name) for t in tensors)):
        # Thousands of standalone GGUF expert allocations waste CUDA pages.
        # Reuse the existing persistent weight slabs; explicit zero still wins.
        base.cuda_slab = 64
    if hybrid_defaults and "cuda_slab" not in explicit:
        # Native Qwen also retains 1,024 BF16 draft expert allocations.
        # Use the shared weight allocator before capacity planning, just as
        # GGUF does; explicit zero remains an opt-out with page overhead.
        base.cuda_slab = 64
    if base.max_batch <= 0:
        base.max_batch = 4 if model.dflash else 1
    if base.max_context_length <= 0:
        target = (model.context if model.family == "qwen35" else
                  1048576 if model.family == "deepseek_v41" else 131072)
        base.max_context_length = min(model.context, base.tokens if base.tokens > 0 else target)
    # The Qwen4 serving pool measures free VRAM after speculative warmup.
    # Size placement and warmup for interactive requests first, then let it
    # grow the shared pool, respecting explicit token and memory limits.
    dynamic_pool = (base.tokens <= 0 and args.max_context_length <= 0 and
                   not {"max_context_length", "tokens"} & explicit and base.kvmem is None and
                   base.auto_gpu_memory_limit is None and base.auto_host_memory_limit is None and
                   getattr(base, "force_ddr_limit", None) is None)
    if base.tokens <= 0:
        base.tokens = (min(4096, base.max_context_length) if model.dflash and dynamic_pool else base.max_context_length) * base.max_batch
    if "atype" not in explicit and model.family != "deepseek_v41":
        use_bf16 = model.family in ("glm5", "muse_glimmer") or metadata.get("model_type") == "sensenova_loop"
        base.atype = "bfloat16" if use_bf16 else "float16"
    if "kv_cache_dtype" not in explicit:
        base.kv_cache_dtype = default_kv_dtype(model, metadata)
    # Re-evaluate geometry with the selected defaults (explicit precisions win).
    kv_dtype = base.atype if base.kv_cache_dtype == "auto" and base.atype != "auto" else base.kv_cache_dtype
    dflash = model.dflash
    model = memory.geometry(metadata, kv_dtype, base.mtp, base.dspark)
    model.dflash = dflash
    gpu = {d: dict(query_gpu(d), capability=info[d].get("capability", 0), sm=info[d]["sm"]) for d in info}
    # Qwen4ExpModel::GetTensorMap uses the expert block scales as its NVFP4 marker.
    if model.family == "qwen4" and any(t.kind == "F8_E4M3" and ".mlp.experts." in t.name and
                                       t.name.endswith(".weight_scale") for t in tensors):
        if probe_cuda:
            from .llm import cuda_supports_compact_nvfp4_moe
        for d, card in gpu.items():
            card["compact_nvfp4_moe"] = (cuda_supports_compact_nvfp4_moe(d) if probe_cuda else
                                         info[d].get("compact_nvfp4_moe", False))
    # Release phase scratch only in the bounded single-NUMA, single-request
    # configuration covered by long-context regressions. Larger devices and
    # concurrent serving retain their previous workspace lifetime policy.
    if (hybrid_defaults and base.max_batch == 1 and len(gpu) == 1 and
            next(iter(gpu.values()))["total"] <= 24 * memory.GiB):
        hybrid_defaults["FASTLLM_QWEN38_PREFILL_REUSE"] = "1"
        if getattr(base, "dtype_config", ""):
            hybrid_defaults["FASTLLM_QWEN38_PREFILL_ARENA"] = "1"
    for key, value in hybrid_defaults.items():
        if key not in os.environ:
            os.environ[key] = value
            _AUTO_QWEN_ENV_APPLIED[key] = value
    ram = ram if ram is not None else memory.host_memory()
    host_shared = numa
    base._host_moe_shared = host_shared
    if model.family in ("qwen35", "muse_glimmer"):
        return _resolve_dense_cuda(args, base, explicit, metadata, tensors, model,
                                     info, gpu, ram, numa, graph_enabled)
    disk_supported = all(t.supports_disk for t in tensors if memory._is_routed_expert(t.name))
    backends = ["numa" if numa else "cpu"]
    if disk_supported:
        backends.append("disk")
    if model.family == "deepseek_v41" and numa:
        backends.insert(1, "cpu")
    if "moe_device" in explicit and base.moe_device:
        if not disk_supported and base.moe_device == "disk":
            raise ValueError("Expert storage format requires CPU, NUMA or resident CUDA storage")
        backends = [base.moe_device]
    elif getattr(base, "draft_gpu_resident", None) == 1:
        # Disk experts use a separate cache allocator. Do not replace the
        # useful host/GPU capacity error with an unsupported disk fallback.
        backends = [backend for backend in backends if backend != "disk"]
    tables = [base.ngram_device] if "ngram_device" in explicit else ["cpu", "disk"]
    table_bytes = sum(t.bytes for t in tensors if memory.is_lookup_table(t.name))
    if "ngram_device" not in explicit and table_bytes > max(4 * memory.GiB, ram["total"] // 10):
        # Huge sparse lookup tables add substantial startup IO/RAM, while the
        # existing disk path reads only requested rows and benefits from page cache.
        tables = ["disk", "cpu"]
    if model.family == "glm5" and "ngram_device" not in explicit:
        tables = ["cpu"]  # GLM has no PLE/Engram table.
    native_mtp = (model.family == "qwen4" and base.mtp > 0 and not model.dflash and graph_enabled and
                  base.kvmem is None and not _fastllm_env_flag_enabled("FASTLLM_SKIP_WARMUP"))
    choices = []
    rejection = "no supported CUDA topology"
    requested_pool = _requested_qsa_pool(base, model)
    paged_dflash = bool(model.dflash and not requested_pool)
    grow_qsa = requested_pool and args.max_context_length <= 0 and args.tokens <= 0
    auto_qsa_batch = (grow_qsa and model.dflash and args.max_batch <= 0 and
                      "gpu_mem_ratio" not in explicit)
    kv_options = [requested_pool] if requested_pool else kv_residencies(base, model)
    # Try full expert residency before reserving long-context KV. The native
    # warmup measures usable capacity; hybrid and streaming keep their budgets.
    resident_window = 0
    if (model.family == "qwen4" and dynamic_pool and kv_options == [0] and
            model.context > base.max_context_length and not _fastllm_env_flag_enabled("FASTLLM_SKIP_WARMUP")):
        resident_window = min(model.context, 1048576)
    for backend in backends:
        # Disk is a capacity fallback. Do not trade host-resident experts for IO
        # merely because an approximate cache-locality score looks favourable.
        for kv_resident in kv_options:
            previous_choices = len(choices)
            for table in tables:
                trial = copy.copy(base)
                trial.moe_device, trial.ngram_device = backend, table
                if backend == "cpu" and model.family != "qwen4" and not base._host_moe_shared and trial.moe_cuda_cache == "auto":
                    trial.moe_cuda_cache = 0
                memory.validate_options(trial, model, explicit_kvmem=bool(requested_pool))
                cached_costs = None
                implicit_embedding_bytes = None
                layouts = list(topologies(trial, explicit, info, gpu, family=model.family))
                def candidates():
                    yield from layouts
                    # Preserve the normal fast path. Before falling back to
                    # disk, also try partitions balanced by resident bytes.
                    if (model.family == "deepseek_v41" and not choices and
                            backend != "disk" and cached_costs is not None and
                            not {"device", "tp"} & explicit and not os.environ.get("FASTLLM_TP")):
                        yield from capacity_pp_topologies(model, cached_costs, layouts, gpu)
                for device, tp, mode, mapping in candidates():
                    if any(d not in gpu for d in mapping):
                        raise ValueError("--auto: selected CUDA ordinal is not visible")
                    trial.device, trial.tp = device, tp
                    try:
                        prepared, costs, notes = memory.prepare(trial, metadata, tensors, model, mode, mapping,
                                                                costs=cached_costs)
                        cached_costs = costs
                        if implicit_embedding_bytes is None:
                            implicit_embedding_bytes = 0
                            if (model.family in ("qwen4", "deepseek_v41") and graph_enabled and
                                    not prepared.cuda_embedding and not prepared.low_gpu_mem):
                                embedding_args = copy.copy(prepared)
                                embedding_args.cuda_embedding = True
                                implicit_embedding_bytes = memory.weight_costs(tensors, model, embedding_args)[2] - costs[2]
                        cpu_embedding = (model.family == "qwen4" and prepared.mtp > 0 and
                                         mode == "pp" and len(mapping) > 1 and
                                         not {"cuda_embedding", "low_gpu_mem"} & explicit)
                        prefer_cache = (model.family == "qwen4" and backend != "disk" and
                                        prepared.moe_device_layers == "auto" and prepared.moe_cuda_cache == "auto")
                        def rank(p, refine_chunk=not grow_qsa):
                            score = latency_score(p, model, costs, prepared, mode, mapping, info, peers)
                            # Keep full GPU execution when it fits. Otherwise
                            # prefer flexible caching; partial residency remains
                            # available when host memory cannot hold all experts.
                            placement = (2 if p["resident_layers"] == model.layers else
                                         int(p["resident_layers"] == 0 and p["moe_cuda_cache"] > 0)) if prefer_cache else 0
                            priority = (_deepseek_priority(p, model, backend) if model.family == "deepseek_v41"
                                        else (0, 0, 0))
                            chunk = 0
                            if requested_pool and p["resident_layers"] == model.layers:
                                chunk = p["chunked_prefill_size"]
                                priority = (min(chunk, 1024), 0, 0)
                            ratio_cost = p["gpu_mem_ratio"] if requested_pool else 0
                            return (priority, placement, -ratio_cost, chunk if refine_chunk else 0,
                                    -score, -p["host_estimated_bytes"], -p["resident_layers"])
                        # Native embeddings are much larger than packed GGUF
                        # embeddings. On a constrained hybrid GPU, CPU lookup
                        # can preserve prefill capacity and enlarge the expert
                        # cache without changing the table's representation.
                        native_hybrid_embedding = (
                            bool(hybrid_defaults) and
                            mode == "pp" and len(mapping) == 1 and backend != "disk" and
                            prepared.moe_cuda_cache == "auto" and
                            any((t.name in ("token_embd.weight", "embed.weight") or
                                 t.name.endswith("embed_tokens.weight")) and
                                t.kind in ("F16", "BF16", "F32") for t in tensors))
                        variants = [prepared]
                        if ((model.family == "deepseek_v41" or native_hybrid_embedding or model.dflash) and
                                not prepared.low_gpu_mem and not {"cuda_embedding", "low_gpu_mem"} & explicit):
                            low = copy.copy(prepared)
                            low.low_gpu_mem, low.cuda_embedding = True, False
                            variants.append(low)
                        planned = []
                        # Try a resident expert plan before falling back to hybrid inference.
                        # Native MTP can also replay a batch of requests on two TP ranks.
                        resident = None
                        mtp_tp = native_mtp and mode == "tp" and len(mapping) == 2
                        # A single GPU also measures its MTP pool after warmup.
                        # Keep the full-context hybrid plan as a fallback.
                        mtp_single = native_mtp and resident_window > 0 and len(mapping) == 1
                        if ((mtp_tp or mtp_single or (resident_window and not model.dflash and not base.mtp)) and
                                not kv_resident and prepared.moe_device_layers in ("auto", 0)):
                            resident = copy.copy(prepared)
                            resident.moe_device_layers = 0
                            if mtp_single and "gpu_mem_ratio" not in explicit:
                                # Only the resident plan sizes KV from free VRAM after MTP warmup.
                                resident.gpu_mem_ratio = .95
                            if mtp_tp and "cuda_slab" not in explicit:
                                # Bound allocation-page overhead for the small draft expert shards.
                                resident.cuda_slab = 16
                            variants.insert(0, resident)
                        def solve(candidate, *, refine_chunk=not grow_qsa):
                            return memory.plan(candidate, model, costs, mode, mapping, gpu, ram,
                                               rank=lambda p: rank(p, refine_chunk), allow_full_gpu=True, kv_resident=kv_resident,
                                               explicit_kvmem=bool(requested_pool),
                                               per_device_cache=model.family == "qwen4",
                                               implicit_embedding_bytes=0 if candidate.low_gpu_mem else implicit_embedding_bytes,
                                               hybrid_cpu_embedding=cpu_embedding)
                        for template in variants:
                            native_candidate = template is resident
                            batches = [template.max_batch]
                            if (model.dflash or (native_candidate and mtp_tp)) and args.max_batch <= 0:
                                batches = [4, 2, 1]
                            windows = [base.max_context_length]
                            if native_candidate and dynamic_pool:
                                if mtp_single:
                                    # Start with the normal KV budget. Jumping straight to 4K
                                    # can spend most of the eventual KV pool on a larger chunk.
                                    while windows[-1] > 4096:
                                        windows.append(max(4096, windows[-1] // 2))
                                else:
                                    windows = [min(4096, base.max_context_length)]
                            for batch, window in itertools.product(batches, windows):
                                variant = copy.copy(template)
                                variant.max_batch = batch
                                if model.dflash and args.tokens <= 0:
                                    variant.tokens = base.tokens // base.max_batch * batch
                                if grow_qsa and mode == "tp":
                                    # TP shares one logical pool. Start with room for one
                                    # long request and all hot slots, then grow it after
                                    # selecting a viable chunk and expert placement.
                                    variant.tokens = max(variant.max_context_length, batch * requested_pool)
                                if native_candidate and args.tokens <= 0:
                                    variant.tokens = window * batch
                                try:
                                    p = solve(variant)
                                except ValueError as error:
                                    rejection = str(error)
                                    continue
                                # Under hybrid memory pressure, CPU embedding frees
                                # space for chunk/cache; full GPU keeps normal mode.
                                hybrid = p["resident_layers"] < model.layers
                                low_preference = int(variant.low_gpu_mem) * (1 if hybrid else -1)
                                if native_candidate and dynamic_pool:
                                    p["planning_tokens"] = p["total_tokens"]
                                planned.append((p, variant, low_preference))
                                # Keep the hybrid fallback while trying smaller implicit
                                # DFlash batches that may still fit entirely on CUDA.
                                if not (paged_dflash and hybrid and template.moe_device_layers == "auto"):
                                    break
                        if not planned:
                            raise ValueError(rejection)
                        if native_hybrid_embedding and len(planned) > 1:
                            normal = next((p for p, v, _ in planned if not v.low_gpu_mem), None)
                            if normal is not None:
                                # Only prefer CPU lookup under measured memory
                                # pressure. Never shrink the prefill chunk, and
                                # preserve explicit small-chunk configurations.
                                def relieves_pressure(p):
                                    if normal["resident_layers"] >= model.layers:
                                        return False
                                    chunk = normal["chunked_prefill_size"]
                                    cache = normal["moe_cuda_cache"]
                                    gain = p["moe_cuda_cache"] - cache
                                    # A prefill loan is unavailable to expert
                                    # lookup during the prompt. Do not spend the
                                    # reclaimed cache on a GPU embedding while
                                    # that phase remains under memory pressure.
                                    prefill_cache = max(0, cache - normal.get("prefill_workspace_loan_bytes", 0))
                                    # The independently selected dense-Q8 profile
                                    # still benefits from CPU embedding at 22 GiB,
                                    # even after quantization enlarged its cache.
                                    if (hybrid_defaults and getattr(prepared, "dtype_config", "") and
                                            prepared.max_batch == 1 and
                                            next(iter(gpu.values()))["total"] <= 24 * memory.GiB):
                                        if (chunk <= 4096 and prefill_cache < 8 * memory.GiB and
                                                p["chunked_prefill_size"] >= chunk and gain >= memory.GiB):
                                            return True
                                    if prepared.mtp == 0:
                                        return (chunk <= 4096 and prefill_cache < 4 * memory.GiB and
                                                p["chunked_prefill_size"] >= chunk and gain >= memory.GiB)
                                    return (chunk <= 2048 and prefill_cache < memory.GiB and
                                            ((p["chunked_prefill_size"] >= 2 * chunk and gain >= 0) or
                                             (chunk >= 1024 and p["chunked_prefill_size"] >= chunk and
                                              gain >= memory.GiB // 2)))
                                planned = [item for item in planned if not item[1].low_gpu_mem or
                                           relieves_pressure(item[0])]
                        def variant_rank(item):
                            plan, _, low_preference = item
                            priority, *placement = rank(plan)
                            resident_first = bool(requested_pool or model.dflash) and plan["resident_layers"] == model.layers
                            return resident_first, plan["max_batch"], priority, low_preference, *placement
                        result, prepared, _ = max(planned, key=variant_rank)
                        if (auto_qsa_batch and mode == "tp" and result["resident_layers"] == model.layers
                                and result["max_batch"] > 1 and result["gpu_mem_ratio"] > .95):
                            # Keep the chunk and leave room for late graph captures.
                            single = copy.copy(prepared)
                            single.max_batch = 1
                            single.tokens = single.max_context_length
                            single.moe_device_layers = 0
                            single.chunked_prefill_size = result["chunked_prefill_size"]
                            try:
                                safer = solve(single)
                            except ValueError:
                                safer = None
                            if safer and safer["gpu_mem_ratio"] <= .95:
                                result, prepared = safer, single
                                notes.append("KVMem uses max_batch=1 for GPU headroom")
                        if grow_qsa:
                            result = _grow_qsa_window(prepared, result, model.context, solve)
                        if prepared.low_gpu_mem and (model.family == "deepseek_v41" or native_hybrid_embedding):
                            result["low_gpu_mem"] = True
                            notes.append("Hybrid uses CPU embedding to leave GPU memory for prefill and experts")
                    except ValueError as error:
                        rejection = str(error)
                        continue
                    result.update(device=device, tp=tp, moe_device=backend, ngram_device=table,
                                  threads=base.threads, atype=base.atype, kv_cache_dtype=base.kv_cache_dtype,
                                  max_context_length=prepared.max_context_length, tokens=prepared.tokens)
                    score = latency_score(result, model, costs, prepared, mode, mapping, info, peers)
                    if kv_resident:
                        notes.append("Exact QSA KV streaming leaves GPU memory for experts")
                    if notes:
                        result["notes"] = notes
                    roomy = model.family == "qwen4" and full_kv_has_expert_room(
                        result, model, costs, mode, mapping, prepared.mtp)
                    choices.append((score, copy.copy(prepared), result, roomy))
            # At long context prefer a 32K streaming pool unless full KV also
            # leaves room for every expert. Smaller pools are capacity fallbacks.
            if len(choices) > previous_choices and (kv_resident or base.max_context_length < 65536 or 32768 not in kv_options):
                break
        if choices:
            break
    if not choices:
        raise ValueError("--auto could not find a safe configuration: " + rejection)
    eligible = choices
    if resident_window or auto_qsa_batch or paged_dflash:
        eligible = [item for item in eligible if item[2]["resident_layers"] == model.layers] or eligible
    if model.dflash:
        largest_batch = max(item[2]["max_batch"] for item in eligible)
        eligible = [item for item in eligible if item[2]["max_batch"] == largest_batch]
    if model.family == "deepseek_v41":
        priority = max(_deepseek_priority(item[2], model) for item in eligible)
        eligible = [item for item in eligible if _deepseek_priority(item[2], model) == priority]
    if model.family == "qwen4":
        resident_tp = [item for item in eligible if item[2]["mode"] == "tp" and
                       len(item[2]["gpu_budget_bytes"]) == 2 and item[2]["resident_layers"] == model.layers]
        if resident_tp and (requested_pool or not (base.mtp or model.dflash)):
            # A resident target can run each layer on both cards during prefill and decode.
            eligible = resident_tp
        elif resident_tp and native_mtp:
            largest_batch = max(item[2]["max_batch"] for item in resident_tp)
            eligible = [item for item in eligible if item[2]["resident_layers"] == model.layers and
                        item[2]["max_batch"] >= largest_batch and
                        (item[2]["mode"] == "tp" or len(item[2]["gpu_budget_bytes"]) == 1)]
        elif not paged_dflash or resident_tp:
            # DFlash excludes multi-stage PP. For elastic experts, compare
            # single-card and TP plans instead of discarding TP up front.
            eligible = [item for item in eligible if item[2]["mode"] == "pp"] or eligible
    if (model.family == "qwen4" and base.moe_device_layers == "auto" and
            base.moe_cuda_cache == "auto" and eligible[0][2]["moe_device"] != "disk"):
        # Apply the same placement preference across topology/KV candidates.
        full = [item for item in eligible if item[2]["resident_layers"] == model.layers]
        cached = [item for item in eligible if item[2]["resident_layers"] == 0 and item[2]["moe_cuda_cache"] > 0]
        eligible = full or cached or eligible
    if any("kvmem" in item[2] for item in eligible):
        eligible = [item for item in eligible if "kvmem" in item[2] or item[3]]
    if model.family == "deepseek_v41" and not {"tp", "device"} & explicit:
        # Keep the fastest prediction after the chunk/cache preferences; the
        # generic ten-percent tie window can otherwise collapse PP to one GPU.
        _, chosen, result, _ = min(eligible, key=lambda item: (
            item[0], item[2]["mode"] == "tp", -len(item[2]["gpu_budget_bytes"])))
    else:
        # Predictions within ten percent are effectively tied: prefer fewer
        # devices/collectives and full KV on otherwise comparable topologies.
        fastest = min(item[0] for item in eligible)
        close = [item for item in eligible if item[0] <= fastest * 1.10]
        _, chosen, result, _ = min(close, key=lambda item: (
            len(item[2]["gpu_budget_bytes"]), item[2]["mode"] == "tp", "kvmem" in item[2], item[0]))
    if (model.family == "deepseek_v41" and numa and result["mode"] == "pp" and
            result["moe_device"] == "disk" and
            not explicit.intersection(("moe_device", "moe_device_layers", "moe_cuda_cache", "moe_cpu_cache"))):
        mixed = mixed_disk_plan(chosen, result, metadata, tensors, model, gpu, ram, ratio)
        if mixed is not None:
            chosen, result = mixed
        else:
            result.setdefault("notes", []).append(
                "No mixed NUMA/disk layout meets the recommended RAM cache coverage; keeping the disk fallback")
    for name in memory.AUTO_OPTIONS:
        if getattr(chosen, name) == "auto":
            setattr(chosen, name, result[name])
    resident_qwen_tp2 = (model.family == "qwen4" and result["mode"] == "tp" and
                         len(result["gpu_budget_bytes"]) == 2 and result["resident_layers"] == model.layers)
    if ((model.dflash or resident_qwen_tp2) and graph_enabled and not chosen.low_gpu_mem and
            (chosen.cuda_embedding or "cuda_embedding" not in explicit)):
        # The solver charged this table as either explicit or implicit CUDA
        # embedding. TP needs the explicit placement when it builds its ranks.
        chosen.cuda_embedding = True
        result["cuda_embedding"] = True
    grow_resident_pool = resident_window and result["resident_layers"] == model.layers
    if grow_resident_pool:
        result["max_context_length"] = chosen.max_context_length = resident_window
    if grow_resident_pool or (model.dflash and dynamic_pool) or "planning_tokens" in result:
        result["planning_tokens"] = result.pop("total_tokens")
        result["context_tokens"] = chosen.max_context_length
        result["tokens"] = chosen.tokens = -1
        result.setdefault("notes", []).append("Qwen4 sizes the shared KV pool from measured free VRAM after warmup")
    if "kvmem" in result and result["gpu_mem_ratio"] > chosen.gpu_mem_ratio:
        result.setdefault("notes", []).append(
            f"KVMem raised gpu_mem_ratio from {chosen.gpu_mem_ratio:.2f} to {result['gpu_mem_ratio']:.2f} "
            "to keep all experts on GPU")
    chosen.gpu_mem_ratio = result["gpu_mem_ratio"]
    if "kvmem" in result:
        chosen.kvmem = json.dumps(result["kvmem"], sort_keys=True)
    if (model.family == "qwen4" and chosen.mtp > 0 and result["mode"] == "pp" and
            len(result["gpu_budget_bytes"]) > 1 and result["resident_layers"] < model.layers and
            not {"cuda_embedding", "low_gpu_mem"} & explicit):
        # Target and draft run on opposite PP stages. Graph's implicit CUDA
        # embedding would move the entire shared weight between those stages.
        chosen.low_gpu_mem, chosen.cuda_embedding = True, False
        result["low_gpu_mem"] = True
        result.setdefault("notes", []).append("PP MTP uses CPU embedding to avoid moving its shared weight between GPUs")
    changed = (*memory.AUTO_OPTIONS, "device", "tp", "moe_device", "ngram_device", "threads",
               "atype", "kv_cache_dtype", "max_context_length", "tokens", "max_batch", "kvmem",
               "low_gpu_mem", "cuda_embedding", "cache_history", "prefix_cache",
               "dspark", "speculative_algorithm", "fast_prefill", "gpu_mem_ratio")
    if model.family == "deepseek_v41" or hybrid_defaults or (native_mtp and resident_qwen_tp2):
        changed += ("cuda_slab",)
        result["cuda_slab"] = chosen.cuda_slab
    result["automatic"] = {"policy": "interactive-4k-input-512-output", "topology_candidates": len(choices),
                           "ranking": "estimated latency; not measured throughput", "mtp": args.mtp}
    if model.family == "deepseek_v41":
        result["automatic"]["ranking"] = (
            "non-disk experts first; fixed context; chunk up to 4096 for streamed disk GGUF or 1024 otherwise, then per-GPU expert cache up to 3 GiB, "
            "then predicted latency; automatic topology uses single GPU or PP; "
            "TP requires explicit opt-in; estimated latency"
        )
    if hybrid_defaults:
        result["automatic"]["hybrid_optimizations"] = {
            key: os.environ[key] for key in hybrid_defaults}
    result["automatic"]["kv_streaming"] = "kvmem" in result
    result["automatic"]["cuda_graph"] = graph_enabled
    kernel_options = {"kernel_tune", "kernel_policy", "kernel_profile"}
    if (result["resident_layers"] == model.layers and
            (model.family, model.layers, model.hidden, model.intermediate, model.experts, model.topk) ==
            ("qwen4", 40, 2048, 512, 256, 8) and
            standard_moe_calibration_pair(tensors, model) == (-1, -1)):
        # The backend's packed multi-projection dispatch is faster for this
        # fully resident NVFP4 model and is absent from quick's candidate set.
        from .kernel_policy import resolve_mode
        if not kernel_options & explicit and not (chosen.kernel_policy or chosen.kernel_profile):
            chosen.kernel_tune = "off"
        result["automatic"]["kernel_tune"] = resolve_mode(chosen)
        changed += ("kernel_tune",)
    result["automatic"]["dspark"] = chosen.dspark
    result["automatic"]["fast_prefill"] = chosen.fast_prefill
    result["automatic"]["low_gpu_mem"] = chosen.low_gpu_mem
    if model.family == "deepseek_v41" and "kv_cache_dtype" not in explicit and chosen.kv_cache_dtype == "fp4":
        result.setdefault("notes", []).append("Native fake-quantized KV uses lossless FP4 packing (FP8 sliding window)")
    result["automatic"]["gpu_memory_limit"] = result.get("auto_gpu_memory_limit")
    result["automatic"]["host_memory_limit"] = result.get("auto_host_memory_limit")
    result["automatic"]["force_ddr_limit"] = result.get("force_ddr_limit")
    result["automatic"]["disk_cache_ratio"] = ratio
    if hasattr(chosen, "_cpu_thread_benchmark"):
        result["automatic"]["cpu_thread_benchmark"] = chosen._cpu_thread_benchmark
    if chosen.dspark:
        result["automatic"]["dspark_confidence_threshold"] = chosen.speculative_dspark_confidence_threshold
    for name in changed:
        setattr(args, name, getattr(chosen, name))
    if disable_qwen3_graph:
        os.environ["FASTLLM_CUDA_GRAPH"] = "0"
        result.setdefault("notes", []).append("Dense Qwen3 auto uses eager CUDA to avoid unsupported graph capture")
    print("[auto] " + json.dumps(result, sort_keys=True), flush=True)
    return result
