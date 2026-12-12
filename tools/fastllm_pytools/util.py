import argparse
import json
import os
import re
import sys
import subprocess
import glob
import math
from pathlib import Path
from decimal import Decimal, InvalidOperation, localcontext

try:
    from .gguf_metadata import get_gguf_model_config, read_gguf_metadata, read_gguf_tensor_names
    from .prefix_cache_logging import configure_prefix_cache_logging
except ImportError:
    from gguf_metadata import get_gguf_model_config, read_gguf_metadata, read_gguf_tensor_names
    from prefix_cache_logging import configure_prefix_cache_logging

def _positive_int(value: str) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a positive integer")
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value

def _kvmem_arg(value: str) -> str:
    try:
        parsed = json.loads(value)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        return value
    if type(parsed) is int and 0 < parsed <= 2147483647:
        return json.dumps({"resident_tokens": parsed, "host_mib": "auto"})
    raise argparse.ArgumentTypeError("expected a positive 32-bit resident token count or a JSON object")

def _kvmem_options(args, model):
    options = json.loads(args.kvmem)
    if not isinstance(options, dict):
        raise ValueError("--kvmem must be a positive integer or a JSON object")
    if args.kv_cache_limit not in ("", "auto"):
        raise ValueError("Use KVMem resident_tokens instead of --kv_cache_limit")
    if args.chunked_prefill_size > 0:
        options.setdefault("prefill_tokens", args.chunked_prefill_size)
    if (options.get("host_mib") == "auto" and "resident_tokens" in options
            and "max_tokens" not in options and options.get("enabled", True)):
        # The configured window is per request. --tokens bounds the shared
        # pool, so one request can use up to the entire pool, not pool / batch.
        context = model.get_max_input_len()
        if args.tokens > 0:
            context = min(context, args.tokens)
        options["max_tokens"] = context
        resident = options["resident_tokens"]
        if type(resident) is not int or not 0 < resident <= context:
            raise ValueError("--kvmem resident tokens exceed the available context")
        if model.get_type() == "qwen4_exp" and resident % 4:
            raise ValueError("Qwen4 --kvmem resident tokens must be divisible by 4")
        if model.get_type() in ("qwen3", "qwen3_5"):
            # Sparse attention needs room for sink, recent, prefill and one
            # boundary page before reserving any pages for retrieval.
            page = args.page_size if args.page_size > 0 else 128
            remaining = (resident - options.get("sink_tokens", 128) - options.get("recent_tokens", 2048)
                         - options.get("prefill_tokens", 512) - page)
            options.setdefault("retrieval_tokens", max(0, min(4096, remaining)))
    return options

def _probability(value: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a probability in [0, 1]")
    if not 0.0 <= result <= 1.0:
        raise argparse.ArgumentTypeError("must be a probability in [0, 1]")
    return result

def _configured_prefix_cache_dir():
    """Only an explicitly configured SSD root; never invent a cache directory."""
    return os.environ.get("FASTLLM_PREFIX_CACHE_DIR") or None

def _moe_cache_int(value: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be an integer in [0, 2147483647]")
    if not 0 <= result <= (1 << 31) - 1:
        raise argparse.ArgumentTypeError("must be an integer in [0, 2147483647]")
    return result

def _moe_cache_interval(value: str) -> int:
    result = _moe_cache_int(value)
    if result == 0:
        raise argparse.ArgumentTypeError("MoE cache update interval must be positive")
    return result

def _moe_cache_float(value: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a finite non-negative float32 value")
    if not 0 <= result <= 3.4028234663852886e38:
        raise argparse.ArgumentTypeError("must be a finite non-negative float32 value")
    return result

def _moe_cache_factor(value: str) -> float:
    result = _moe_cache_float(value)
    if result < 1:
        raise argparse.ArgumentTypeError("MoE cache replacement factor must be >= 1")
    return result

def _memory_size_bytes(value) -> int:
    """Parse a non-negative binary memory size such as 3g or 512m."""
    maximum = (1 << 64) - 1
    if isinstance(value, int):
        if value < 0:
            raise argparse.ArgumentTypeError("must be a non-negative size")
        if value > maximum:
            raise argparse.ArgumentTypeError("size is too large")
        return value
    text = str(value).strip().lower()
    suffixes = {
        "kib": 1 << 10, "ki": 1 << 10, "kb": 1 << 10, "k": 1 << 10,
        "mib": 1 << 20, "mi": 1 << 20, "mb": 1 << 20, "m": 1 << 20,
        "gib": 1 << 30, "gi": 1 << 30, "gb": 1 << 30, "g": 1 << 30,
        "tib": 1 << 40, "ti": 1 << 40, "tb": 1 << 40, "t": 1 << 40,
    }
    factor = 1
    number = text
    for suffix in sorted(suffixes, key=len, reverse=True):
        if text.endswith(suffix):
            factor = suffixes[suffix]
            number = text[:-len(suffix)].strip()
            break
    try:
        parsed = Decimal(number)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(
            "must be a size such as 3g, 512m, or 0")
    if not parsed.is_finite() or parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative size")
    if parsed > maximum:
        raise argparse.ArgumentTypeError("size is too large")
    if 0 < parsed < Decimal(1) / factor:
        raise argparse.ArgumentTypeError("size is too small")
    # Preserve byte boundaries, including UINT64_MAX. Float parsing rounds
    # large valid integers up to 2^64 and can silently accept overflow.
    with localcontext() as context:
        context.prec = max(28, len(parsed.as_tuple().digits) + 10)
        bytes_ = parsed * factor
    if bytes_ > maximum:
        raise argparse.ArgumentTypeError("size is too large")
    return int(bytes_)


def _memory_size_or_auto(value):
    return "auto" if str(value).strip().lower() == "auto" else _memory_size_bytes(value)


def _integer_or_auto(value):
    if str(value).strip().lower() == "auto":
        return "auto"
    try:
        return int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be an integer or auto")

def _has_cuda_device() -> bool:
    if os.path.exists("/dev/nvidia0") or os.path.isdir("/proc/driver/nvidia/gpus"):
        return True
    try:
        return subprocess.run(["nvidia-smi", "-L"],
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL,
                              timeout=8).returncode == 0
    except Exception:
        return False

def _uses_non_nvidia_cuda_compatible_build() -> bool:
    """Recognize accelerator builds that intentionally expose CUDA devices."""
    try:
        info_path = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                 "build_info.json")
        with open(info_path, "r", encoding="utf-8") as info_file:
            build_info = json.load(info_file)
        return bool(build_info.get("USE_ROCM") or
                    build_info.get("USE_IVCOREX"))
    except Exception:
        return False

def _is_nvidia_cuda_platform() -> bool:
    """Identify an NVIDIA-only accelerator host without using CUDA APIs."""
    if _uses_non_nvidia_cuda_compatible_build():
        return False
    try:
        accelerator_vendors = set()
        has_nvidia_display_controller = False
        for device_path in glob.glob("/sys/bus/pci/devices/*"):
            vendor_path = os.path.join(device_path, "vendor")
            class_path = os.path.join(device_path, "class")
            try:
                with open(vendor_path, "r", encoding="ascii") as vendor_file:
                    vendor = vendor_file.read().strip().lower()
                with open(class_path, "r", encoding="ascii") as class_file:
                    device_class = class_file.read().strip().lower()
            except Exception:
                continue
            if (device_class.startswith("0x03") or
                    device_class.startswith("0x12")):
                accelerator_vendors.add(vendor)
            if device_class.startswith("0x03") and vendor == "0x10de":
                has_nvidia_display_controller = True
        if accelerator_vendors:
            # Server boards and VMs may expose ASPEED, Matrox or Cirrus VGA
            # alongside the compute GPUs. These display-only adapters must
            # not make an NVIDIA host look mixed.
            display_only_vendors = {"0x1a03", "0x102b", "0x1013"}
            compute_vendors = accelerator_vendors - display_only_vendors
            return (has_nvidia_display_controller and
                    compute_vendors == {"0x10de"})
    except Exception:
        pass
    # Do not fall back to CUDA-compatible APIs or vendor utility shims.  If
    # PCI identity is unavailable, the platform is not positively NVIDIA.
    return False

def _normalize_mtp_arg(value) -> int:
    try:
        value = int(value)
    except Exception:
        value = 0
    return max(0, value)

def _total_memory_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return 0.0

def _uses_cuda_device(device) -> bool:
    if not device:
        return False
    return "cuda" in str(device).lower() or str(device).lower().startswith("cudapp=")

def _uses_multicuda_device(device) -> bool:
    if not device:
        return False
    return "multicuda" in str(device).lower()

def _uses_thread_tp(tp) -> bool:
    if tp is None:
        return False
    spec = str(tp).strip().lower()
    return spec not in ["", "false", "off", "none", "disable"]

def _uses_single_cuda_device(device) -> bool:
    """Return whether the ordinary device map selects exactly one CUDA GPU."""
    spec = str(device or "").strip().lower()
    if spec == "cuda":
        return True
    if not spec.startswith("cuda:"):
        return False
    payload = spec.split(":", 1)[1].strip()
    return payload != "" and "," not in payload

def _arg_enabled(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() not in ["", "false", "0", "off", "none", "disable"]

def prefix_cache_budget(total, kv=None, swa=None):
    """Validate public byte counts and return the effective resident L2 limit."""
    limits = [total] + [limit for limit in (kv, swa) if limit is not None]
    if any(type(limit) is not int or not 0 <= limit < (1 << 63) for limit in limits):
        raise ValueError("L2 budgets must be nonnegative integer byte counts")
    specified = (kv or 0) + (swa or 0)
    if total and specified > total:
        raise ValueError("KV and SWA L2 budgets exceed the total")
    if kv is not None and swa is not None:
        return specified
    return total or specified

def _cuda_device_count() -> int:
    try:
        result = subprocess.run(["nvidia-smi", "-L"],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL,
                                text=True,
                                timeout=8)
        if result.returncode == 0:
            return len([line for line in result.stdout.splitlines() if line.strip()])
    except Exception:
        pass
    try:
        return len(glob.glob("/dev/nvidia[0-9]*"))
    except Exception:
        return 0

def _cuda_driver_device_info(device_ids):
    """Return CUDA-ordinal SM counts and PCI bus ids without creating a context."""
    try:
        import ctypes
        driver = ctypes.CDLL("libcuda.so.1")
        driver.cuInit.argtypes = [ctypes.c_uint]
        driver.cuInit.restype = ctypes.c_int
        driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        driver.cuDeviceGet.restype = ctypes.c_int
        driver.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int),
                                                 ctypes.c_int, ctypes.c_int]
        driver.cuDeviceGetAttribute.restype = ctypes.c_int
        driver.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                               ctypes.c_int]
        driver.cuDeviceGetPCIBusId.restype = ctypes.c_int
        if driver.cuInit(0) != 0:
            return {}

        # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT.  CUDA ordinals are used
        # deliberately: their FASTEST_FIRST order can differ from nvidia-smi.
        multiprocessor_count = 16
        result = {}
        for ordinal in device_ids:
            device = ctypes.c_int()
            sm_count = ctypes.c_int()
            bus_id = ctypes.create_string_buffer(32)
            if driver.cuDeviceGet(ctypes.byref(device), ordinal) != 0:
                return {}
            if driver.cuDeviceGetAttribute(ctypes.byref(sm_count),
                                           multiprocessor_count,
                                           device.value) != 0:
                return {}
            pci_bus_id = ""
            if driver.cuDeviceGetPCIBusId(bus_id, len(bus_id), device.value) == 0:
                pci_bus_id = bus_id.value.decode("ascii", errors="ignore")
            result[ordinal] = {
                "sm_count": sm_count.value,
                "pci_bus_id": pci_bus_id,
            }
        return result
    except Exception:
        return {}

def _nvidia_cuda_compute_capabilities(device_ids):
    """Query NVIDIA compute capabilities after vendor detection succeeds."""
    try:
        import ctypes
        driver = ctypes.CDLL("libcuda.so.1")
        driver.cuInit.argtypes = [ctypes.c_uint]
        driver.cuInit.restype = ctypes.c_int
        driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        driver.cuDeviceGet.restype = ctypes.c_int
        driver.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int),
                                                 ctypes.c_int, ctypes.c_int]
        driver.cuDeviceGetAttribute.restype = ctypes.c_int
        if driver.cuInit(0) != 0:
            return {}

        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR.
        compute_capability_major = 75
        compute_capability_minor = 76
        result = {}
        for ordinal in device_ids:
            device = ctypes.c_int()
            compute_major = ctypes.c_int()
            compute_minor = ctypes.c_int()
            if driver.cuDeviceGet(ctypes.byref(device), ordinal) != 0:
                return {}
            if driver.cuDeviceGetAttribute(ctypes.byref(compute_major),
                                           compute_capability_major,
                                           device.value) != 0:
                return {}
            if driver.cuDeviceGetAttribute(ctypes.byref(compute_minor),
                                           compute_capability_minor,
                                           device.value) != 0:
                return {}
            result[ordinal] = compute_major.value * 10 + compute_minor.value
        return result
    except Exception:
        return {}

def _auto_balanced_cuda_spec(device_ids) -> str:
    infos = _cuda_driver_device_info(device_ids)
    sm_counts = [infos.get(i, {}).get("sm_count", 0) for i in device_ids]
    if len(device_ids) <= 1 or any(count <= 0 for count in sm_counts) or \
            len(set(sm_counts)) == 1:
        return "cuda:" + ",".join(str(i) for i in device_ids)

    divisor = 0
    for count in sm_counts:
        divisor = math.gcd(divisor, count)
    divisor = max(1, divisor)
    return "cuda:" + ",".join(
        f"{device_id}:{sm_count // divisor}"
        for device_id, sm_count in zip(device_ids, sm_counts)
    )

def _parse_cpu_list(value):
    cpus = []
    for item in str(value).strip().split(","):
        if not item:
            continue
        if "-" in item:
            first, last = item.split("-", 1)
            cpus.extend(range(int(first), int(last) + 1))
        else:
            cpus.append(int(item))
    return cpus

def _thread_tp_cuda_device_ids(tp):
    spec = _thread_tp_cuda_device_spec(tp)
    if ":" not in spec:
        return []
    result = []
    for part in spec.split(":", 1)[1].split(","):
        device = part.strip().split(":", 1)[0].split("-", 1)[0]
        if device.isdigit():
            result.append(int(device))
    return result

def _cuda_graph_auto_supported(cuda_spec) -> bool:
    """Apply the SM75 cutoff only to positively identified NVIDIA systems."""
    if not _is_nvidia_cuda_platform():
        return True
    device_ids = _thread_tp_cuda_device_ids(cuda_spec)
    if not device_ids:
        return False
    capabilities = _nvidia_cuda_compute_capabilities(device_ids)
    return all(capabilities.get(device_id, 0) > 75
               for device_id in device_ids)

def _configure_multicuda_worker_affinity(tp, threads):
    """Keep GPU launch workers off the NUMA MoE worker cores when possible."""
    if "FASTLLM_MULTICUDA_WORKER_CPU_BASE" in os.environ:
        return
    device_ids = _thread_tp_cuda_device_ids(tp)
    if len(device_ids) <= 1:
        return
    try:
        node_paths = sorted(glob.glob("/sys/devices/system/node/node[0-9]*"))
        if not node_paths:
            return
        infos = _cuda_driver_device_info(device_ids)
        gpu_nodes = []
        for device_id in device_ids:
            bus_id = infos.get(device_id, {}).get("pci_bus_id", "").lower()
            numa_path = f"/sys/bus/pci/devices/{bus_id}/numa_node"
            if bus_id and os.path.exists(numa_path):
                with open(numa_path, "r", encoding="utf-8") as f:
                    node = int(f.read().strip())
                if node >= 0:
                    gpu_nodes.append(node)
        target_node = max(set(gpu_nodes), key=gpu_nodes.count) if gpu_nodes else 0
        target_node = min(target_node, len(node_paths) - 1)

        used_cpus = set()
        numa_count = int(os.environ.get("FT_NUMAS", len(node_paths)))
        if not 0 < numa_count <= len(node_paths):
            numa_count = len(node_paths)
        numa_threads = threads
        if "FASTLLM_NUMA_THREADS" in os.environ:
            numa_threads = int(os.environ["FASTLLM_NUMA_THREADS"]) * numa_count
        numa_threads = int(os.environ.get("FT_THREADS", numa_threads))
        if numa_threads <= 0:
            return
        per_node_threads = max(0, numa_threads // numa_count)
        for node_path in node_paths[:numa_count]:
            with open(os.path.join(node_path, "cpulist"), "r", encoding="utf-8") as f:
                node_cpus = _parse_cpu_list(f.read())
            if "FASTLLM_NUMAS_DISABLE_LLC_SPREAD" not in os.environ:
                cache_ids = set()
                for cpu in node_cpus:
                    with open(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/id",
                              "r", encoding="utf-8") as f:
                        cache_ids.add(int(f.read()))
                if len(cache_ids) > 1:
                    # NumaConfig spreads workers across LLCs instead of taking
                    # the first N CPUs. Do not reserve a falsely "unused" core.
                    print("[tp] NUMA uses LLC-spread placement; MultiCuda launch workers keep inherited CPU affinity")
                    return
            used_cpus.update(node_cpus[:per_node_threads])

        allowed = set(os.sched_getaffinity(0))
        physical_cpus = []
        for cpu_path in glob.glob(os.path.join(node_paths[target_node], "cpu[0-9]*")):
            cpu_id = int(os.path.basename(cpu_path)[3:])
            sibling_path = os.path.join(cpu_path, "topology", "thread_siblings_list")
            with open(sibling_path, "r", encoding="utf-8") as f:
                siblings = _parse_cpu_list(f.read())
            if siblings and cpu_id == min(siblings) and cpu_id in allowed and \
                    cpu_id not in used_cpus:
                physical_cpus.append(cpu_id)
        physical_cpus.sort()

        worker_count = len(device_ids)
        for end in range(len(physical_cpus), worker_count - 1, -1):
            selected = physical_cpus[end - worker_count:end]
            if selected == list(range(selected[0], selected[0] + worker_count)):
                os.environ["FASTLLM_MULTICUDA_WORKER_CPU_BASE"] = str(selected[0])
                print("[tp] MultiCuda launch workers use reserved CPU(s): " +
                      ",".join(str(cpu) for cpu in selected))
                return
    except Exception:
        # Unbound C++ workers remain the safe fallback on unusual topologies.
        return

def _first_thread_tp_cuda_device(tp) -> str:
    spec = str(tp or "").strip()
    lower = spec.lower()
    if lower in ["", "auto", "true", "on"]:
        return "cuda:0"
    if lower.isdigit():
        return "cuda:0"

    first_part = spec.split(",")[0].strip()
    first_lower = first_part.lower()
    if first_lower.startswith("multicuda:") or first_lower.startswith("cuda:"):
        first_part = first_part.split(":", 1)[1].strip()
    elif first_lower in ["multicuda", "cuda"]:
        return "cuda:0"

    device_id = ""
    for ch in first_part:
        if ch.isdigit():
            device_id += ch
        elif device_id:
            break
    return "cuda:" + (device_id if device_id != "" else "0")

def _thread_tp_cuda_device_spec(tp) -> str:
    spec = str(tp or "").strip()
    lower = spec.lower()
    if lower in ["", "false", "off", "none", "disable"]:
        return ""
    if lower in ["auto", "true", "on"]:
        count = _cuda_device_count()
        if count <= 1:
            return "cuda:0"
        return _auto_balanced_cuda_spec(list(range(count)))
    if lower.isdigit():
        requested = int(lower)
        if requested == 0:
            return "cuda:0"
        count = _cuda_device_count()
        if count > 0:
            requested = min(requested, count)
        # A numeric TP request means equal logical ranks. Model-specific split
        # units (for example DeepSeek-V4's eight output groups) can quantize a
        # small hardware ratio back to equal attention shards while leaving FFN
        # shards asymmetric, which is slower than a consistently equal split.
        # Explicit ratios remain available, while `--tp auto` keeps SM-count
        # balancing for users who request topology-based weighting.
        return "cuda:" + ",".join(str(i) for i in range(requested))

    if lower.startswith("multicuda:") or lower.startswith("cuda:"):
        spec = spec.split(":", 1)[1].strip()
    elif lower in ["multicuda", "cuda"]:
        return "cuda:0"
    return "cuda:" + spec

def _thread_tp_cuda_device_count(tp) -> int:
    spec = _thread_tp_cuda_device_spec(tp)
    if spec == "":
        return 0
    payload = spec.split(":", 1)[1] if ":" in spec else spec
    return len([item for item in payload.split(",") if item.strip() != ""])

def _normalize_thread_tp_arg(tp) -> str:
    spec = str(tp or "").strip()
    lower = spec.lower()
    if lower in ["", "false", "off", "none", "disable"]:
        return spec
    return _thread_tp_cuda_device_spec(spec)

def _explain_thread_tp_arg(original, normalized):
    spec = str(original or "").strip()
    if spec == "":
        return
    lower = spec.lower()
    if lower in ["false", "off", "none", "disable"]:
        print(f"[tp] --tp {spec}: thread-level tensor parallel is disabled")
        return
    normalized = str(normalized or "").strip()
    if lower == "0":
        print(f"[tp] --tp 0: interpreted as CUDA device id 0 => {normalized}")
    elif lower.isdigit():
        print(f"[tp] --tp {spec}: interpreted as using {int(lower)} CUDA device(s) => {normalized}")
    elif lower in ["auto", "true", "on"]:
        print(f"[tp] --tp {spec}: automatically using detected CUDA devices => {normalized}")
    elif lower.startswith("cuda:") or lower.startswith("multicuda:"):
        print(f"[tp] --tp {spec}: normalized explicit device list => {normalized}")
    else:
        print(f"[tp] --tp {spec}: completed as CUDA device list => {normalized}")

def _configure_expert_parallel(args, is_naive_n05_model, is_qwen38_flash_next_model):
    # Run after saved settings/model metadata and TP device normalization,
    # before importing/creating the native model. Explicit CLI settings beat
    # the EP environment setting used by native callers.
    value = getattr(args, "ep", None)
    if value is None:
        value = os.environ.get("FASTLLM_EP", "")
    if value == "" or value is None:
        return
    if str(value) not in ("1", "2", "4", "8"):
        raise ValueError("--ep supports 1 (MoE TP), 2 (Qwen4 NVFP4 EP), or 4/8 (MiMo MegaMoE EP)")
    ep = int(value)
    if ep == 2 and not is_qwen38_flash_next_model:
        raise ValueError("--ep 2 requires a Qwen4 / Qwen3.8 Flash Next model with compact NVFP4 routed experts")
    if ep in (4, 8) and not is_naive_n05_model:
        raise ValueError("--ep 4/8 currently supports MiMo DSA / Naive-N0.5 FP8 or MXFP4 models")
    if ep > 1 and _thread_tp_cuda_device_count(getattr(args, "tp", "")) != ep:
        raise ValueError(f"--ep {ep} requires exactly {ep} TP devices")
    os.environ["FASTLLM_EP"] = str(ep)
    args.ep = ep

def apply_page_size_default(args):
    if (getattr(args, "page_size", -1) <= 0 and
        (_uses_multicuda_device(getattr(args, "device", "")) or
         _uses_multicuda_device(getattr(args, "moe_device", "")))):
        try:
            args.page_size = int(os.environ.get("FASTLLM_MULTICUDA_PAGE_SIZE", "16"))
        except:
            args.page_size = 16
    return args

def apply_image_embedding_cache_env(args):
    capacity = getattr(args, "image_embedding_cache", None)
    if capacity is not None:
        os.environ["FASTLLM_IMAGE_EMBEDDING_CACHE_BYTES"] = str(_memory_size_bytes(capacity))

def apply_vision_device_env(args):
    device = getattr(args, "vision_device", None)
    if device is not None:
        os.environ["FASTLLM_QWEN4_VISION_DEVICE"] = _vision_device(device)
    if device is None:
        device = os.environ.get("FASTLLM_QWEN35_VISION_DEVICE", "auto")
    os.environ["FASTLLM_QWEN35_VISION_DEVICE"] = _vision_device(device)


def apply_multimodal_warmup_env(args, supports_vision_workspace):
    if not getattr(args, "multimodal", False):
        os.environ.pop("FASTLLM_QWEN35_MM_MAX_PATCHES", None)
        return
    if not supports_vision_workspace:
        raise ValueError("--multimodal startup preallocation requires a supported Qwen3.5/Qwen3.8/Qwen4 vision model")
    try:
        from .qwen35_multimodal_native import get_qwen35_multimodal_config
    except ImportError:
        from qwen35_multimodal_native import get_qwen35_multimodal_config
    model_config = {}
    processor_path = args.path
    if not os.path.isdir(processor_path):
        processor_path = getattr(args, "ori", "") or os.path.dirname(processor_path)
    config_path = os.path.join(processor_path, "config.json")
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as handle:
            model_config = json.load(handle)
    config = get_qwen35_multimodal_config(processor_path, model_config)
    if min(config["patch_size"], config["temporal_patch_size"], config["merge_size"]) <= 0:
        raise ValueError("Invalid multimodal patch size in processor configuration")
    patch_area = config["patch_size"] ** 2
    max_pixels = config["image_max_pixels"]
    if not getattr(args, "no_video", False):
        # Short clips are padded after resizing and can consume the full video pixel budget.
        max_pixels = max(max_pixels, config["video_max_pixels"])
    max_patches = max((max_pixels + patch_area - 1) // patch_area, config["merge_size"] ** 2)
    os.environ["FASTLLM_QWEN35_MM_MAX_PATCHES"] = str(max_patches)


def _vision_device(value):
    device = str(value).strip().lower() or "auto"
    if device in ("auto", "cpu", "cuda"):
        return device
    if device.startswith("cuda:"):
        index = device[5:]
        if index and index.isascii() and index.isdecimal() and int(index) <= 2147483647:
            return "cuda:" + str(int(index))
    raise argparse.ArgumentTypeError("vision device must be auto, cpu, cuda, or cuda:N (N >= 0)")


def apply_prefix_cache_env(args):
    configure_prefix_cache_logging(args)
    prefix_cache = getattr(args, "prefix_cache", "")
    if (prefix_cache != ""):
        os.environ["FASTLLM_PREFIX_CACHE"] = str(prefix_cache)
    # L2 host KV is explicit. SSD persistence/read does not depend on L2.
    l2_mode = str(getattr(args, "prefix_cache_l2", "off") or "off").lower()
    l2_gb = float(getattr(args, "prefix_cache_l2_gb", 4.0))
    if l2_mode not in ("on", "off") or not (1 / 1024 <= l2_gb <= 2097151):
        raise ValueError("prefix_cache_l2 must be on/off and prefix_cache_l2_gb must be finite and between 1 MiB and 2097151 GiB")
    os.environ["FASTLLM_PREFIX_CACHE_L2_HOST_KV"] = "1" if l2_mode == "on" else "0"
    os.environ["FASTLLM_PREFIX_CACHE_L2_HOST_KV_MB"] = str(int(l2_gb * 1024))

    env_args = [
        ("prefix_cache_snapshot_interval_pages", "FASTLLM_PREFIX_CACHE_SNAPSHOT_INTERVAL_PAGES"),
        ("prefix_cache_snapshot_max_per_request", "FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_PER_REQUEST"),
        ("prefix_cache_snapshot_max_records", "FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS"),
        # 可恢复检查点的长度间隔(token)：默认 256，传 >0 覆盖
        ("prefix_cache_checkpoint_interval", "FASTLLM_PREFIX_CACHE_CHECKPOINT_INTERVAL"),
        # 主机侧内存预算(MiB)：显式设置则精确使用；不设置时下界 2048 MiB，上界由机器可用内存决定
        # （MemAvailable−4096 MiB），**可能超过 8192 MiB**（实测 25748 MiB）
        ("prefix_cache_host_limit_mb", "FASTLLM_PREFIX_CACHE_HOST_LIMIT_MB"),
        # Full-snapshot budget headroom: 8; not an enforced queue/thread limit.
        ("prefix_cache_checkpoint_jobs", "FASTLLM_PREFIX_CACHE_CHECKPOINT_JOBS"),
        # SSD 请求等待上限：默认 100 秒；部署命令显式传值时覆盖默认值
        ("prefix_cache_restore_timeout_ms", "FASTLLM_PREFIX_CACHE_RESTORE_TIMEOUT_MS"),
    ]
    # SSD cache V5 flags: exported only when given on the deploy command (None = keep env / built-in default).
    v5_switches = [
        ("prefix_cache_v5", "FASTLLM_PREFIX_V5"),
        ("prefix_cache_v5_trim", "FASTLLM_PREFIX_V5_TRIM"),
        ("prefix_cache_v5_request_hold", "FASTLLM_PREFIX_V5_REQUEST_HOLD"),
        ("prefix_cache_restore_drain", "FASTLLM_QWEN35_RESTORE_DRAIN"),
        ("prefix_cache_mm_tail_align", "FASTLLM_QWEN35_MM_TAIL_ALIGN"),
        ("prefix_cache_ledger_bound", "FASTLLM_PREFIX_LEDGER_BOUND"),
        ("prefix_cache_v4_segments", "FASTLLM_PREFIX_V4_SEGMENTS"),
    ]
    for arg_name, env_name in v5_switches:
        value = getattr(args, arg_name, None)
        if value is not None:
            if value not in ("on", "off"):
                raise ValueError(f"--{arg_name} must be on or off")
            os.environ[env_name] = "1" if value == "on" else "0"
    v5_numbers = [
        ("prefix_cache_v5_read_threads", "FASTLLM_PREFIX_V5_READ_THREADS", 1, 64),
        ("prefix_cache_v5_drain_ms", "FASTLLM_PREFIX_V5_DRAIN_MS", 1, 24 * 3600 * 1000),
        ("prefix_cache_v5_interval_tokens", "FASTLLM_PREFIX_V5_INTERVAL_TOKENS", 1, 1 << 24),
        # Ranges follow the clamps in the native readers (e.g. write workers / pack workers <= 16, pinned slots <= 64).
        ("prefix_cache_d2_staging_mb", "FASTLLM_PREFIX_CACHE_D2_STAGING_MB", 1, 1 << 20),
        ("prefix_cache_drain_timeout_s", "FASTLLM_PREFIX_CACHE_DRAIN_TIMEOUT_S", 1, 24 * 3600),
        ("prefix_cache_gpu_pin_limit_mb", "FASTLLM_PREFIX_CACHE_GPU_PIN_LIMIT_MB", 1, 1 << 20),
        ("prefix_cache_hash_pool_mb", "FASTLLM_PREFIX_CACHE_HASH_POOL_MB", 1, 1 << 20),
        ("prefix_cache_host_limit_max_mb", "FASTLLM_PREFIX_CACHE_HOST_LIMIT_MAX_MB", 1, 1 << 24),
        ("prefix_cache_min_context_tokens", "FASTLLM_PREFIX_CACHE_MIN_CONTEXT_TOKENS", 0, 1 << 24),
        ("prefix_cache_pack_workers", "FASTLLM_PREFIX_CACHE_PACK_WORKERS", 1, 16),
        ("prefix_cache_pinned_slots", "FASTLLM_PREFIX_CACHE_PINNED_SLOTS", 1, 64),
        ("prefix_cache_write_min_reuse", "FASTLLM_PREFIX_CACHE_WRITE_MIN_REUSE", 0, 1 << 20),
        ("prefix_cache_write_workers", "FASTLLM_PREFIX_CACHE_WRITE_WORKERS", 1, 16),
        ("prefix_cache_ledger_max_page_refs", "FASTLLM_PREFIX_LEDGER_MAX_PAGE_REFS", 0, 1 << 40),
        ("prefix_cache_ledger_max_records", "FASTLLM_PREFIX_LEDGER_MAX_RECORDS", 1, 1 << 30),
        ("host_malloc_trim_seconds", "FASTLLM_HOST_MALLOC_TRIM_SECONDS", 0, 3600),
    ]
    for arg_name, env_name, low, high in v5_numbers:
        value = getattr(args, arg_name, None)
        if value is not None:
            if not (low <= int(value) <= high):
                raise ValueError(f"--{arg_name} must be between {low} and {high}")
            os.environ[env_name] = str(int(value))
    v5_choices = [
        ("prefix_cache_hash_mode", "FASTLLM_PREFIX_CACHE_HASH_MODE", ("inline", "pool1", "pool4")),
        ("prefix_cache_write_mode", "FASTLLM_PREFIX_CACHE_WRITE_MODE", ("parallel", "serial")),
    ]
    for arg_name, env_name, allowed in v5_choices:
        value = getattr(args, arg_name, None)
        if value is not None:
            if value not in allowed:
                raise ValueError(f"--{arg_name} must be one of {allowed}")
            os.environ[env_name] = value
    for arg_name, env_name in env_args:
        value = getattr(args, arg_name, -1)
        try:
            value = int(value)
        except:
            value = -1
        if (value > 0):
            os.environ[env_name] = str(value)
    return args

def _fastllm_env_flag_enabled(name: str, fallback_name: str = "") -> bool:
    value = os.environ.get(name)
    if value is None and fallback_name:
        value = os.environ.get(fallback_name)
    if value is None:
        return False
    return str(value).strip().lower() in ["1", "true", "on", "yes"]

def _single_cuda_total_memory_bytes(device) -> int:
    """Best-effort VRAM query for an ordinary single CUDA device mapping."""
    spec = str(device or "").strip().lower()
    if spec == "cuda":
        logical_device = 0
    elif spec.startswith("cuda:"):
        payload = spec.split(":", 1)[1].strip()
        if not payload.isdigit():
            return 0
        logical_device = int(payload)
    else:
        return 0

    identifier = str(logical_device)
    visible = [item.strip() for item in
               os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
               if item.strip()]
    if visible:
        if logical_device >= len(visible):
            return 0
        identifier = visible[logical_device]
    try:
        result = subprocess.run(
            ["nvidia-smi", "-i", identifier, "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=8)
        if result.returncode != 0:
            return 0
        first_line = result.stdout.splitlines()[0].strip()
        return int(float(first_line)) * 1024 * 1024
    except Exception:
        return 0

def _qwen35_gguf_needs_low_memory_fast_paths(args) -> bool:
    """Detect GGUFs that cannot keep embedding/handoff state on the GPU."""
    path = str(getattr(args, "path", "") or "")
    if not path.lower().endswith(".gguf") or not os.path.isfile(path):
        return False
    total_memory = _single_cuda_total_memory_bytes(
        getattr(args, "device", ""))
    if total_memory <= 0:
        return False
    # CUDA context, cuBLAS, activations and one KV page still need headroom.
    # Above 90%, keeping the large vocabulary output/embedding path on GPU is
    # not viable on a 32 GiB card (for example Qwen3.5/Qwen3.8 Q8_K_XL).
    return os.path.getsize(path) >= int(total_memory * 0.90)

def _configure_qwen35_auto_fast_paths(args, is_qwen35_model: bool, mtp: int):
    """Select tested Qwen3.5 CUDA fast paths without deployment env vars.

    Environment variables remain authoritative debugging overrides, except
    --low_gpu_mem always disables CUDA embedding and GPU token handoff. The
    automatic path is limited to ordinary single-GPU CUDA or CUDA thread TP,
    no MTP or external DFlash, and no --low mode. DFlash keeps the
    embedding table on the host by default; its target and draft paths share
    one table dtype and only transfer the selected hidden rows.
    """
    tp_arg = getattr(args, "tp", "")
    device = getattr(args, "device", "")
    speculative_algorithm = str(
        getattr(args, "speculative_algorithm", "") or "").strip().lower()
    cuda_execution = (_uses_thread_tp(tp_arg) or
                      _uses_single_cuda_device(device))
    # Startup timing can select different FP16 summation orders after a
    # restart. Keep Qwen3.5 target arithmetic stable with SSD off or on.
    reduction_flag = "FASTLLM_CUDA_CUSTOM_ALLREDUCE"
    if is_qwen35_model and cuda_execution and os.environ.get(
            reduction_flag, "auto").strip().lower() in ("", "auto"):
        os.environ[reduction_flag] = "off"
        print("[Fastllm] Qwen3.5 automatic TP reduction: fixed NCCL for reproducible cached state.",
              flush=True)
    eligible = (is_qwen35_model and mtp == 0 and
                speculative_algorithm != "dflash" and
                not bool(getattr(args, "low", False)) and
                cuda_execution and _uses_cuda_device(device))

    handoff_env = "FASTLLM_GPU_TOKEN_HANDOFF"
    low_gpu_mem = bool(getattr(args, "low_gpu_mem", False))
    if low_gpu_mem:
        args.cuda_embedding = False
        os.environ[handoff_env] = "0"
        print(
            "[Fastllm] --low_gpu_mem: CUDA embedding and GPU token handoff "
            "disabled; CUDA graph selection is unchanged.",
            flush=True,
        )
    low_memory_gguf = eligible and _qwen35_gguf_needs_low_memory_fast_paths(
        args)
    if eligible and "FASTLLM_CUDA_GRAPH" not in os.environ:
        # Decode graph capture itself is small enough for the large-GGUF
        # configuration.  The material VRAM cost comes from implicitly moving
        # the vocabulary embedding/output tensors to CUDA.
        cuda_spec = tp_arg if _uses_thread_tp(tp_arg) else device
        if _cuda_graph_auto_supported(cuda_spec):
            os.environ["FASTLLM_CUDA_GRAPH"] = "1"
        else:
            print(
                "[Fastllm] Qwen3.5 auto CUDA graph disabled: every NVIDIA "
                "CUDA device must have compute capability greater than 7.5.",
                flush=True,
            )
    if eligible and handoff_env not in os.environ:
        os.environ[handoff_env] = "0" if low_memory_gguf else "1"
    if low_memory_gguf:
        print(
            "[Fastllm] Qwen3.5 large-GGUF memory guard: keeping CUDA "
            "graph while disabling automatic GPU token handoff and CUDA "
            "embedding; explicit command-line settings remain "
            "authoritative.",
            flush=True,
        )

    graph_enabled = _fastllm_env_flag_enabled("FASTLLM_CUDA_GRAPH")
    handoff_enabled = _fastllm_env_flag_enabled(handoff_env)
    if is_qwen35_model and not low_gpu_mem and (
            handoff_enabled or (graph_enabled and not low_memory_gguf)):
        # Qwen3.5 handoff keeps sampled tokens on device, and graph replay also
        # benefits from avoiding a host embedding round trip.
        args.cuda_embedding = True

    graph_batch_env = "FASTLLM_QWEN35_CUDA_GRAPH_MAX_BATCH"
    requested_batch = int(getattr(args, "max_batch", -1) or -1)
    if (eligible and graph_enabled and requested_batch > 0 and
            graph_batch_env not in os.environ):
        os.environ[graph_batch_env] = str(min(requested_batch, 64))

    if eligible:
        print(
            "[Fastllm] Qwen3.5 auto fast paths: cuda_graph=%s, "
            "gpu_token_handoff=%s, cuda_embedding=%s, graph_max_batch=%s."
            % (
                "on" if graph_enabled else "off",
                "on" if handoff_enabled else "off",
                "on" if bool(getattr(args, "cuda_embedding", False)) else "off",
                os.environ.get(graph_batch_env, "default"),
            ),
            flush=True,
        )
    return args

def _triton_python_works(python: str) -> bool:
    if not python or not os.path.isfile(python) or not os.access(python, os.X_OK):
        return False
    try:
        return subprocess.run(
            [python, "-c", "import triton"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).returncode == 0
    except Exception:
        return False

def _find_triton_python() -> str:
    if not sys.executable:
        return ""
    # Keep the current virtualenv's Python path instead of resolving its
    # symlink: resolving it may bypass pyvenv.cfg and hide installed packages.
    current_python = os.path.abspath(os.path.expanduser(sys.executable))
    return current_python if _triton_python_works(current_python) else ""

def _configure_triton_compiler_python() -> str:
    python_env_name = "FASTLLM_CUDA_TRITON_PYTHON"
    triton_env_name = "FASTLLM_CUDA_TRITON"
    detected = _find_triton_python()
    if detected:
        os.environ[python_env_name] = detected
        os.environ[triton_env_name] = "1"
        print(
            "[Fastllm] Triton enabled with the current Python environment: %s"
            % detected,
            flush=True,
        )
    else:
        os.environ.pop(python_env_name, None)
        os.environ[triton_env_name] = "0"
        current_python = sys.executable or "unknown"
        print(
            "[Fastllm] Triton is unavailable in the current Python "
            "environment (%s); --triton has been disabled and built-in "
            "CUDA will be used." % current_python,
            flush=True,
        )
    return detected

def _configure_sm89_fp8_linear_triton(args) -> str:
    global_env_name = "FASTLLM_CUDA_TRITON"
    op_env_name = "FASTLLM_CUDA_TRITON_LINEAR_FP8"
    python_env_name = "FASTLLM_CUDA_TRITON_PYTHON"
    if global_env_name in os.environ or op_env_name in os.environ:
        return ""

    device_ids = _thread_tp_cuda_device_ids(getattr(args, "tp", ""))
    if not device_ids:
        device_ids = _thread_tp_cuda_device_ids(
            getattr(args, "device", ""))
    capabilities = _nvidia_cuda_compute_capabilities(device_ids)
    if not any(capability == 89 for capability in capabilities.values()):
        return ""

    detected = _find_triton_python()
    if not detected:
        print(
            "[Fastllm] SM89 FP8 Linear Triton is unavailable in the "
            "current Python environment; built-in CUDA will be used.",
            flush=True,
        )
        return ""

    os.environ[python_env_name] = detected
    os.environ[op_env_name] = "1"
    print(
        "[Fastllm] SM89 FP8 Linear Triton enabled automatically with "
        "the current Python environment: %s" % detected,
        flush=True,
    )
    return detected

def _configure_sm120_mxfp4_grouped_triton(args, config) -> str:
    """Select the measured single-GPU DSpark backend without enabling other ops."""
    auto_env_name = "FASTLLM_CUDA_TRITON_MXFP4_GROUPED_AUTO"
    # This flag belongs to model selection, not to the user's environment.
    # Re-evaluate it when a process loads a subsequent model.
    os.environ.pop(auto_env_name, None)
    if getattr(args, "kernel_tune", "off") != "off":
        return ""
    if (not getattr(args, "auto", False) or
            not 1 <= getattr(args, "dspark", 0) <= 7 or
            getattr(args, "max_batch", 0) != 1 or
            _uses_thread_tp(getattr(args, "tp", "")) or
            getattr(args, "moe_cuda_cache", 0) <= 0 or
            str(getattr(args, "moe_device", "")).lower() not in ("cpu", "numa") or
            str(getattr(args, "path", "")).lower().endswith(".gguf")):
        return ""
    if ("FASTLLM_CUDA_TRITON" in os.environ or
            "FASTLLM_CUDA_TRITON_MXFP4_GROUPED" in os.environ):
        return ""
    text = config.get("text_config", config)
    quant = config.get("quantization_config", {})
    if not isinstance(text, dict) or not isinstance(quant, dict):
        return ""
    if (config.get("model_type") != "deepseek_v41" or
            text.get("hidden_size") != 5120 or
            text.get("moe_intermediate_size") != 2304 or
            text.get("num_experts_per_tok") != 6 or
            text.get("dspark_num_experts_per_tok") != 3 or
            text.get("swiglu_limit") != 10.0 or
            quant.get("expert_dtype") != "fp4" or
            quant.get("scale_fmt") != "ue8m0" or
            quant.get("weight_block_size") != [32, 32]):
        return ""
    device = str(getattr(args, "device", "")).strip().lower()
    if not re.fullmatch(r"cuda:\d+", device) or not _is_nvidia_cuda_platform():
        return ""
    device_id = int(device.split(":", 1)[1])
    if _nvidia_cuda_compute_capabilities([device_id]).get(device_id) != 120:
        return ""
    detected = _find_triton_python()
    if not detected:
        print("[Fastllm] SM120 MXFP4 grouped MoE: Triton is unavailable; "
              "built-in CUDA will be used.", flush=True)
        return ""
    os.environ["FASTLLM_CUDA_TRITON_PYTHON"] = detected
    os.environ[auto_env_name] = "1"
    print("[Fastllm] SM120 MXFP4 grouped MoE enabled automatically for DSpark "
          "with the current Python environment: %s" % detected, flush=True)
    return detected

def _is_naive_n05_family(config) -> bool:
    if config.get("model_type") == "naive_n05_flash":
        return True
    return (config.get("enable_dsa") is True and
            (config.get("model_type") == "mimo_v2" or
             any(a in ("MiMoV2ForCausalLM", "MiMoV2DSAForCausalLM")
                 for a in config.get("architectures", []))))

def _is_moe_architecture(architecture: str, model_type: str = "", text_model_type: str = "") -> bool:
    return (architecture in [
        "DeepseekV3ForCausalLM",
        "DeepseekV2ForCausalLM",
        "DeepseekV4ForCausalLM",
        "DeepseekV41ForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "MiniMaxM1ForCausalLM",
        "MiniMaxText01ForCausalLM",
        "HunYuanMoEV1ForCausalLM",
        "Ernie4_5_MoeForCausalLM",
        "PanguProMoEForCausalLM",
        "Glm4MoeForCausalLM",
        "GlmMoeDsaForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration",
        "Qwen3_8FlashNextForConditionalGeneration",
        "MiniMaxM2ForCausalLM",
        "HYV3ForCausalLM",
        "LagunaForCausalLM",
        "KimiK3ForConditionalGeneration",
        "Dots3NoteForCausalLM",
        "Glm5NextForConditionalGeneration",
        "MiMoV2ForCausalLM",
        "MiMoV2DSAForCausalLM",
    ] or model_type in [
        "deepseek_v4", "deepseek_v41", "glm_moe_dsa", "qwen3_5_moe", "hy_v3", "laguna",
        "kimi_k3", "dots3_note", "naive_n05_flash", "glm5_next", "glm5_next_text", "qwen4_exp", "qwen4_moe",
        "qwen3_8_flash_next", "mimo_v2",
    ] or text_model_type in [
        "deepseek_v41_text", "qwen3_5_moe_text", "glm5_next_text", "qwen4_exp_text", "qwen4_moe_text",
        "qwen3_8_flash_next_text",
    ])

def _prefers_multicuda_tp(architecture: str, model_type: str = "",
                          text_model_type: str = "") -> bool:
    # DeepSeek-V4.1 与 V4 共用同一套 multicuda 张量并行实现（注意力按 query head
    # 切分 + wo_b 列切 all-reduce），--tp N 同样要落到 multicuda 执行器上。
    return (architecture in ("DeepseekV4ForCausalLM",
                             "DeepseekV41ForCausalLM") or
            model_type in ("deepseek_v4", "deepseek_v41") or
            text_model_type == "deepseek_v41_text")

def _prefers_laguna_hybrid_tp(architecture: str, model_type: str = "") -> bool:
    return (architecture == "LagunaForCausalLM" or
            model_type == "laguna")

class _AutoArgumentParser(argparse.ArgumentParser):
    def _get_values(self, action, arg_strings):
        # argparse calls this for supplied options, including explicit 0/-1.
        self._auto_explicit.add(action.dest)
        return super()._get_values(action, arg_strings)

    def parse_known_args(self, args=None, namespace=None):
        self._auto_explicit = set()
        parsed, remaining = super().parse_known_args(args, namespace)
        parsed._auto_explicit = sorted(self._auto_explicit | set(getattr(parsed, "_auto_explicit", ())))
        return parsed, remaining


def make_normal_parser(des: str, add_help = True) -> argparse.ArgumentParser:
    parser = _AutoArgumentParser(description = des, add_help = add_help)
    parser.add_argument('--auto', action='store_true',
                        help='自动选择CUDA配置：Qwen4 全显卡驻留时按实测 KV 开放最多 1M 上下文；DeepSeek-V4.1 默认 1M、DSpark 5 和 fast_prefill；显式参数优先')
    parser.add_argument('--autotune', action='store_true',
                        help='启动前独立实测调参（DeepSeek-V4.1 PP）：以原auto为基线，比较少量NUMA/disk方案；不改变--auto行为')
    parser.add_argument('--autotune_budget', '--autotune-budget', type=_positive_int, default=1800,
                        help='调参子进程的总时间上限（秒，含加载；默认1800）；最终服务加载不计入')
    parser.add_argument('--autotune_profile', '--autotune-profile', default='',
                        help='调参记录JSON路径；默认写入~/.cache/fastllm/autotune，历史数据仅用于候选排序')
    parser.add_argument('--autotune_prompt', '--autotune-prompt', default='',
                        help='用于调参的UTF-8文本文件；默认使用内置长文本任务，不使用随机token估算专家局部性')
    parser.add_argument('--auto_gpu_memory_limit', '--auto-gpu-memory-limit',
                        dest='auto_gpu_memory_limit', type=_memory_size_or_auto, default=None,
                        help='自动规划时每张可见GPU的显存上限，如20g；未指定则读取实际可用显存')
    host_memory = parser.add_mutually_exclusive_group()
    host_memory.add_argument('--auto_host_memory_limit', '--auto-host-memory-limit',
                        dest='auto_host_memory_limit', type=_memory_size_or_auto, default=None,
                        help='收紧自动规划的主机内存上限，如128g；不能超过检测到的可用预算')
    host_memory.add_argument('--force_ddr_limit', '--force-ddr-limit',
                        dest='force_ddr_limit', type=_memory_size_or_auto, default=None,
                        help='强制指定最终主存规划预算，如114g；替代CMA/cgroup检测及自动预留后的预算，不改变系统硬限制，过大可能OOM；与auto_host_memory_limit互斥')
    parser.add_argument('--auto_disk_cache_ratio', '--auto-disk-cache-ratio', type=float, default=0.5,
                        help='DeepSeek-V4.1自动混合NUMA/disk时，主存缓存覆盖disk专家权重的推荐最低比例（0到1，默认0.5）；仅估算容量')
    parser.add_argument('model', nargs='?', help = '模型路径，fastllm模型文件或HF模型文件夹或配置文件')
    parser.add_argument('-p', '--path', type = str, required = False, default = '', help = '模型路径，fastllm模型文件或HF模型文件夹')
    parser.add_argument('-t', '--threads', type = int, default = -1,  help = '线程数量')
    parser.add_argument('-l', '--low', action = 'store_true', help = '是否使用低内存模式')
    gpu_memory_mode = parser.add_mutually_exclusive_group()
    gpu_memory_mode.add_argument('--low_gpu_mem', action = 'store_true', default=False,
                        help = '降低显存占用：强制关闭CUDA embedding和GPU token handoff，保留原有CUDA Graph策略；优先于--cuda_embedding及handoff环境变量')
    gpu_memory_mode.add_argument('--no-low-gpu-mem', '--no_low_gpu_mem',
                        dest='low_gpu_mem', action='store_false', default=False,
                        help='禁止自动选择低显存模式；保留正常CUDA embedding和GPU token handoff策略，并按实际显存需求规划')
    parser.add_argument('--dtype', type = str, default = "auto", help = '权重类型（读取HF模型时有效；auto默认使用float16，带缩放因子的FP8源权重保持FP8）')
    parser.add_argument('--moe_dtype', type = str, default = "", help = 'MOE层使用的权重类型（读取HF模型时有效）')
    parser.add_argument('--projection_type', choices=('fp8', 'fp8_e4m3', 'fp4'),
                        help='载入 Qwen4 safetensors 时量化浮点稠密投影。FP8 为 E4M3，FP4 模式的小投影仍用 FP8。')
    moe_precision = parser.add_mutually_exclusive_group()
    moe_precision.add_argument('--moe_atype', default="", help='MoE 激活类型：auto、float32、float16、bfloat16；ERNIE SM120 TP4 支持 mxfp8；Qwen4 SM120 支持 nvfp4（固定顺序归约）和 nvfp4-fast（允许原子归约）')
    moe_precision.add_argument('--w4a4', dest='moe_atype', action='store_const', const='nvfp4-fast',
                               help='等同 --moe_atype nvfp4-fast，允许 Qwen4 NVFP4 路由专家使用 FP4 激活和 FP32 原子归约')
    parser.add_argument('--atype', type = str, default = "auto", help = '推理类型，可使用float32或float16')
    parser.add_argument('--indexer_dtype', choices=['auto', 'fp8', 'fp8_e4m3'], default='auto',
                        help='Naive DSA Indexer 类型；fp8 独立量化 Indexer Q/K 并压缩 K 缓存，auto 保持模型默认路径')
    parser.add_argument('--indexer_compute_dtype', choices=['auto', 'fp8', 'fp8_direct'], default='auto',
                        help='Naive Hopper FP8 Indexer prefill，需 FP8 Q/K。auto 使用默认计算，fp8 使用 BF16 候选精排，fp8_direct 直接按 FP8 分数选位，可能改变输出')
    parser.add_argument('--indexer_tp_storage', choices=['replicated', 'layer_shard', 'context_shard'], default='replicated',
                        help='Naive DSA TP Indexer 存储；layer_shard 将各层权重和 K 缓存轮流放到一张卡，广播 TopK，降低显存占用；context_shard 按上下文分片并合并全局 TopK，支持纯显存 KV 和 KVMem；默认各卡复制')
    parser.add_argument('--kv_cache_dtype', type = str, default = "auto", help = 'KV Cache类型，可使用auto、float16、bfloat16、fp8_e4m3或fp4。Qwen3.5/Qwen4 CUDA、DeepSeek-V4.1 和 Naive CUDA TP/Attention DP 支持 fp4；Naive 仅压缩 DSA KV，SWA/Indexer 保持 FP8。')
    parser.add_argument('--cuda_embedding', action = 'store_true', help = '在cuda上进行embedding')
    parser.add_argument('--kvmem', type=_kvmem_arg, default=None, metavar='TOKENS|JSON',
                        help='每个请求每层在显存中保留的热 KV token 上限，如 4096，主存 KV 预算自动计算。也可传 JSON。Qwen4 精确换页，Qwen3/3.5 单请求稀疏检索，MiMo/Naive CUDA TP 需设置 --max_batch')
    parser.add_argument('--kv_cache_limit', type = str, default = "auto",  help = 'kv缓存最大使用量')
    parser.add_argument('--kernel-tune', choices=('off', 'quick', 'cache'), default=None,
                        help='Kernel selection: off, bounded warmup measurement (quick), or cached plans; default depends on the --auto placement, otherwise off')
    parser.add_argument('--kernel-policy', default='', help='JSON kernel policy: budget_ms, max_l2, force, deny')
    parser.add_argument('--kernel-profile', default='', help='Read/write measured kernel profile JSON')
    parser.add_argument('--max_batch', type = int, default = -1,  help = '每次最多同时推理的询问数量')
    parser.add_argument('--chunked_prefill_size', type = _integer_or_auto, default = -1, help = '分块 prefill 的切片大小（首块与后续块相同），如8192；auto按混推内存预算选择')
    parser.add_argument('--prefill_batch_tokens', type=int, default=None,
                        help='prefill 合批的未缓存 token 预算；attention-DP默认每组一个chunk、零等待，0显式关闭；支持 Naive/DeepSeek V4.1 GPU 路径及 DSpark')
    parser.add_argument('--prefill_max_wait_ms', type=int, default=0,
                        help='prefill 攒批最长等待毫秒数，0不等待；需设置 prefill_batch_tokens；等待期间继续 decode')
    parser.add_argument('--prefill_batch_requests', type=int, default=0,
                        help='prefill 攒批请求数目标；与 token 目标任一达到即放行，0不设请求数目标')
    parser.add_argument('--prefill_max_requests', type=int, default=0,
                        help='单批 prefill 请求数上限，0仅受模型剩余请求槽位限制')
    parser.add_argument('--prefill_min_decode_requests', type=int, default=0,
                        help='只有活跃 decode 请求数达到此值才等待攒批；空闲时始终立即放行')
    parser.add_argument('--prefill_dp_balance', choices=['true', 'false'], default='false',
                        help='按 attention DP 协同攒批；token/请求目标仍按整个副本配置，再均分到各 DP，需各组同时达到')
    parser.add_argument('--prefill_adaptive_requests', type=int, default=0,
                        help='自适应攒批的整副本参考并发，0关闭；缩放放行目标和等待时间，不改变内存预算')
    parser.add_argument('--prefill_chunked', choices=['true', 'false'], default='false',
                        help='每个文本 prefill chunk 后返回调度器；支持 Naive TP/attention-DP 和 DSpark')
    parser.add_argument('--prefill_chunk_max_wait_ms', type=int, default=0,
                        help='已有 prefill chunk 等待其他请求合批的上限，0立即继续；需 prefill_chunked')
    parser.add_argument('--prefill_fairness_ms', type=int, default=0,
                        help='繁忙时连续 prefill 达此毫秒后安排等长 decode 时间，0关闭；需 prefill_chunked')
    parser.add_argument('--kv_admission_reserve', type=int, default=None,
                        help='接纳请求时为后续输出预估的 token 数。Qwen4 纯 GPU 多请求默认随 KV 池大小调整，Naive 独立 TP 纯 GPU 无草稿分块攒批默认 4096。设为 0 按完整输出上限预留')
    fast_prefill = parser.add_mutually_exclusive_group()
    fast_prefill.add_argument('--fast_prefill', '--fast-prefill', action='store_true',
                             help='开启DeepSeek-V4.1快速 prefill；该模型的--auto默认开启，可用--no_fast_prefill关闭')
    fast_prefill.add_argument('--no_fast_prefill', '--no-fast-prefill', dest='fast_prefill',
                             action='store_false', help='关闭快速 prefill，可覆盖--auto默认的开启设置')
    parser.add_argument('--device', type = str, help = '使用的设备')
    parser.add_argument('--vision_device', '--vision-device', dest = 'vision_device',
                        type = _vision_device, default = None,
                        help = 'Qwen3.5/Qwen4 视觉编码器设备: auto/cpu/cuda/cuda:N；Qwen3.5 CUDA视觉随普通TP设备与比例，多卡时cuda:N不单独覆盖')
    parser.add_argument('--multimodal', action = 'store_true',
                        help = 'Qwen3.5/Qwen3.8/Qwen4 启动时加载视觉权重，按处理器的单项图片/视频上限预留工作区，再分配 KV cache')
    parser.add_argument('--no_video', '--no-video', action='store_true',
                        help='禁用视频输入；启用 --multimodal 时只按单张图片上限预留视觉工作区')
    parser.add_argument('--tp', type = str, default = "", help = '线程级张量并行设备；裸数字X表示使用前X张卡，0表示0号卡，也可写 0,1 或 auto。Duo 用此参数选择流水线和视频分块的 GPU，支持 1、2、4、8 张卡。')
    parser.add_argument('--attn-dp-size', type=int, default=1,
                        help='Attention DP组数；组内TP宽度为--tp总卡数/此值，支持DeepSeek V4.1及Naive/MiMo GPU路径')
    parser.add_argument('--ep', type = int, choices = (1, 2, 4, 8), default = None,
                        help = '专家并行数（FASTLLM_EP）；1为MoE TP（默认），2支持Qwen4全GPU紧凑NVFP4路由专家，4/8支持MiMo FP8/MXFP4/H20内置MegaMoE或MXFP4/SM120预编译原生后端；需配合相同大小的--tp')
    parser.add_argument('--moe_device', type = str, default = "", help = 'moe使用的设备')
    parser.add_argument('--moe_device_layers', type = _integer_or_auto, default = -1, help = '后面多少层moe使用moe_device，-1表示全部；auto在混推加载前规划GPU驻留前缀')
    parser.add_argument('--moe_cuda_cache', '--moe-cuda-cache',
                        dest = 'moe_cuda_cache', type = _memory_size_or_auto,
                        default = 0,
                        help = '混合推理时每卡MoE专家缓存上限，如3g；auto预留上下文和工作区后分配；0关闭')
    cache_policy = parser.add_argument_group('GGUF/NVFP4/FP8/BF16混合decode缓存更新（加载模型前设置）')
    for name, kind, default, help_text in (
        ('half_life', _moe_cache_float, 128., 'decode热度半衰期，单位解码步（可验证多个推测token）；0不衰减，默认128'),
        ('update_interval', _moe_cache_interval, 1, '每多少个decode步更新一次，默认1'),
        ('max_replacements', _moe_cache_int, 96, '每次更新跨层换入专家数上限；0关闭decode换入，默认96'),
        ('max_bytes', _memory_size_bytes, 0, '每次更新换入字节上限，如30m；0不另设字节上限'),
        ('min_heat', _moe_cache_float, 1., '候选专家最低热度，默认1'),
        ('margin', _moe_cache_float, 1., '候选热度必须超过驻留热度乘factor再加此值，默认1'),
        ('factor', _moe_cache_factor, 1., '驻留热度的替换保护倍数，至少1，默认1'),
        ('min_residence', _moe_cache_int, 0, '换入后最少驻留decode步数，默认0'),
        ('prefill_prior', _probability, 0., 'decode继承的归一化prefill热度比例[0,1]；默认0，保留缓存内容'),
    ):
        option = 'moe_cache_' + name
        cache_policy.add_argument('--' + option, '--' + option.replace('_', '-'),
                                  dest=option, type=kind, default=default, help=help_text)
    cache_policy.add_argument('--moe_cache_rank_by_bytes', '--moe-cache-rank-by-bytes',
                              action='store_true', help='按热度收益/换入字节排序；默认按热度收益排序')
    parser.add_argument('--moe_cpu_cache', '--moe-cpu-cache',
                        dest = 'moe_cpu_cache', type = _memory_size_or_auto,
                        default = 0,
                        help = 'moe_device=disk 时专家主存缓存上限，如32g；auto按有效主存预算分配；0关闭')
    parser.add_argument('--image-embedding-cache', '--image_embedding_cache',
                        dest = 'image_embedding_cache', type = _memory_size_bytes, default = None,
                        help = 'Qwen3.5图片embedding的CPU缓存上限，如512m或1g；默认512m，0关闭')
    parser.add_argument('--engram-path', dest='engram_path', default=None, help='独立 Engram safetensors 目录')
    parser.add_argument('--ngram_device', '--ngram-device', dest = 'ngram_device',
                        choices = ['cpu', 'disk', 'cuda'], default = 'cpu',
                        help = 'ngram表存放位置；cpu常驻内存（默认），disk按行读取，cuda为V4.1多卡GPU分片（容量/拓扑不支持时回退CPU）')
    parser.add_argument('--moe_experts', type = int, default = -1, help = 'moe使用的专家数')
    parser.add_argument("--prefix_cache_l2_bytes", type=int, default=0,
                        help="Naive 单实例 FastKV CPU 前缀缓存字节预算，0 关闭")
    parser.add_argument("--prefix_cache_l2_kv_bytes", type=int, help="单实例 L2 的完整 KV、Indexer 和目录预算（字节）")
    parser.add_argument("--prefix_cache_l2_swa_bytes", type=int, help="单实例 L2 的 SWA 和草稿检查点预算（字节）")
    parser.add_argument("--cache_history", type = str, default = "", help = "缓存历史对话")
    parser.add_argument("--cache_fast", type = str, default = "", help = "是否启用快速缓存（会消耗一定显存）")
    parser.add_argument("--enable_thinking", type = str, default = "", help = "是否开启硬思考开关（需要模型支持）")
    parser.add_argument("--cuda_shared_expert", "--cuda_se", type = str, default = "true", help = "是否使用cuda来执行共享专家")
    parser.add_argument("--enable_amx", "--amx", type = str, default = "false", help = "是否开启amx加速")
    parser.add_argument("--max_context_length", "--max-context-length", dest = "max_context_length",
                        type = _positive_int, default = -1,
                        help = "单会话输入和输出合计的最大token数；超出模型配置时需要有效的RoPE扩展，容量不足则启动失败")
    parser.add_argument("--rope_scaling", "--rope-scaling", default = "",
                        help = "RoPE扩展配置：yarn或JSON；仅对已支持的模型布局生效")
    parser.add_argument("--tokens", type = int, default = -1, help = "设置总的token数量（用于计算paged cache的最大页数）")
    parser.add_argument("--page_size", type = int, default = -1, help = "设置paged cache每页的大小（token数），默认multicuda为16，其它设备使用后端默认值")
    parser.add_argument("--prefix_cache", "--prefix-cache", dest = "prefix_cache", type = str, default = "",
                        help = "是否启用前缀缓存（true/false），对应 FASTLLM_PREFIX_CACHE")
    parser.add_argument("--prefix_cache_log_level", "--prefix-cache-log-level",
                        choices = ("off", "info", "debug"),
                        default = os.environ.get("FASTLLM_PREFIX_CACHE_LOG_LEVEL", "info").strip().lower(),
                        help = "前缀缓存日志：info（默认）显示简洁状态；debug 显示检查点和性能诊断；off 关闭普通日志，警告和错误始终保留；对应 FASTLLM_PREFIX_CACHE_LOG_LEVEL")
    # ---- Persistent SSD prefix cache CLI flags ----
    parser.add_argument("--prefix_cache_dir", "--prefix-cache-dir", default=None,
                        help="SSD cache directory chosen by the user; unset disables SSD persistence (FASTLLM_PREFIX_CACHE_DIR may also specify it)")
    parser.add_argument("--prefix_cache_disk_gb", "--prefix-cache-disk-gb",
                        type=float, default=256.0,
                        help="SSD quota in GiB (default 256 GiB)")
    parser.add_argument("--prefix_cache_restore_policy", "--prefix-cache-restore-policy",
                        choices=("auto", "always", "never"), default="auto",
                        help="SSD 恢复策略：auto/always 在本地未命中且 SSD 明确命中时挂起请求、后台读取；never 禁止 SSD 读取（不影响写入）")
    parser.add_argument("--prefix_cache_restore_timeout_ms", "--prefix-cache-restore-timeout-ms",
                        dest="prefix_cache_restore_timeout_ms", type=_positive_int, default=100000,
                        help="SSD 请求恢复等待上限（毫秒），默认 100000；显式部署参数优先")
    parser.add_argument("--prefix_cache_l2", "--prefix-cache-l2", choices=("off", "on"), default="off",
                        help="主机 L2 KV 溢出层；默认关闭，开启后默认 4 GiB")
    parser.add_argument("--prefix_cache_l2_gb", "--prefix-cache-l2-gb", type=float, default=4.0,
                        help="L2 主机 KV 容量（GiB），仅在 --prefix_cache_l2 on 时使用")
    parser.add_argument("--prefix_cache_checkpoint_interval", "--prefix-cache-checkpoint-interval",
                        dest = "prefix_cache_checkpoint_interval", type = int, default = 256,
                        help = "可恢复检查点的长度间隔(token)，默认 256；对应 FASTLLM_PREFIX_CACHE_CHECKPOINT_INTERVAL")
    parser.add_argument("--prefix_cache_host_limit_mb", "--prefix-cache-host-limit-mb",
                        dest = "prefix_cache_host_limit_mb", type = int, default = 0,
                        help = "主机侧内存预算(MiB)；0 表示按可用内存动态扩张")
    parser.add_argument("--prefix_cache_checkpoint_jobs", "--prefix-cache-checkpoint-jobs",
                        dest = "prefix_cache_checkpoint_jobs", type = int, default = 8,
                        help = "Full-snapshot budget headroom (default 8 jobs); not a queue/thread limit; FASTLLM_PREFIX_CACHE_CHECKPOINT_JOBS")
    parser.add_argument("--prefix_cache_snapshot_interval_pages", "--prefix-cache-snapshot-interval-pages",
                        dest = "prefix_cache_snapshot_interval_pages", type = int, default = -1,
                        help = "前缀缓存快照间隔页数，对应 FASTLLM_PREFIX_CACHE_SNAPSHOT_INTERVAL_PAGES")
    parser.add_argument("--prefix_cache_snapshot_max_per_request", "--prefix-cache-snapshot-max-per-request",
                        dest = "prefix_cache_snapshot_max_per_request", type = int, default = -1,
                        help = "单请求最多保留的前缀缓存快照数，对应 FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_PER_REQUEST")
    parser.add_argument("--prefix_cache_snapshot_max_records", "--prefix-cache-snapshot-max-records",
                        dest = "prefix_cache_snapshot_max_records", type = int, default = -1,
                        help = "全局最多保留的前缀缓存快照数，对应 FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS")
    # ---- SSD cache V5 (default store since 2026-11-07). Each flag has a built-in default (shown in
    # the help); a flag given on the deploy command overrides it, an unset flag leaves the environment
    # variable (or, if that is unset too, the built-in default) in effect.
    parser.add_argument("--prefix_cache_v5", "--prefix-cache-v5", choices=("on", "off"), default=None,
                        help="SSD 缓存 V5（默认 on）；off = 回退 V4；对应 FASTLLM_PREFIX_V5")
    parser.add_argument("--prefix_cache_v5_trim", "--prefix-cache-v5-trim", choices=("on", "off"), default=None,
                        help="V5 配额满时先截掉久未使用长对话的文件尾部、保留开头（默认 on）；对应 FASTLLM_PREFIX_V5_TRIM")
    parser.add_argument("--prefix_cache_v5_request_hold", "--prefix-cache-v5-request-hold", choices=("on", "off"), default=None,
                        help="V5 请求在结束前保护它恢复用的缓存链不被删除（默认 on）；对应 FASTLLM_PREFIX_V5_REQUEST_HOLD")
    parser.add_argument("--prefix_cache_restore_drain", "--prefix-cache-restore-drain", choices=("on", "off"), default=None,
                        help="多个请求同时从 SSD 恢复时每轮都接收已读完的数据，避免卡住（默认 on）；对应 FASTLLM_QWEN35_RESTORE_DRAIN")
    parser.add_argument("--prefix_cache_v5_read_threads", "--prefix-cache-v5-read-threads", type=int, default=None,
                        help="V5 SSD 读取线程数，1-64（默认 8）；对应 FASTLLM_PREFIX_V5_READ_THREADS")
    parser.add_argument("--prefix_cache_v5_drain_ms", "--prefix-cache-v5-drain-ms", type=int, default=None,
                        help="V5 关机时等待未写完数据落盘的上限（毫秒，默认 30000）；对应 FASTLLM_PREFIX_V5_DRAIN_MS")
    parser.add_argument("--prefix_cache_v5_interval_tokens", "--prefix-cache-v5-interval-tokens", type=int, default=None,
                        help="V5 长期保留检查点的网格（token，默认 3072）；对应 FASTLLM_PREFIX_V5_INTERVAL_TOKENS")
    parser.add_argument("--prefix_cache_mm_tail_align", "--prefix-cache-mm-tail-align", choices=("on", "off"), default=None,
                        help="图片请求在最后一个页边界多存一个检查点（默认 off：2026-11-08 实测恢复答案与不用缓存不一致）；对应 FASTLLM_QWEN35_MM_TAIL_ALIGN")
    parser.add_argument("--prefix_cache_ledger_bound", "--prefix-cache-ledger-bound", choices=("on", "off"), default=None,
                        help="内存里的缓存页记录表超过上限时，丢弃最旧的已落盘记录（默认 on）；对应 FASTLLM_PREFIX_LEDGER_BOUND")
    parser.add_argument("--prefix_cache_ledger_max_page_refs", "--prefix-cache-ledger-max-page-refs", type=int, default=None,
                        help="缓存页记录表保留的已落盘页引用上限（默认 V5 且 L2 关 = 0，只留最新一条，SSD 上的数据由 V5 自己的索引管理；V4 或 L2 开 = 1048576）；对应 FASTLLM_PREFIX_LEDGER_MAX_PAGE_REFS")
    parser.add_argument("--prefix_cache_ledger_max_records", "--prefix-cache-ledger-max-records", type=int, default=None,
                        help="缓存页记录表攒到多少条才做一次全表清理（默认 262144；V5 且 L2 关时，遗忘旧记录的同时就逐页删除无用记录，不靠全表清理）；对应 FASTLLM_PREFIX_LEDGER_MAX_RECORDS")
    parser.add_argument("--host_malloc_trim_seconds", "--host-malloc-trim-seconds", type=int, default=None,
                        help="每隔 N 秒把空闲的主机内存还给系统，0 = 关闭（默认 10）；对应 FASTLLM_HOST_MALLOC_TRIM_SECONDS")
    parser.add_argument("--prefix_cache_v4_segments", "--prefix-cache-v4-segments", choices=("on", "off"), default=None,
                        help="允许回收内存记录表里没有记录的旧缓存（默认 V5 且 L2 关 = on；V4 或 L2 开 = off）；对应 FASTLLM_PREFIX_V4_SEGMENTS")
    parser.add_argument("--prefix_cache_min_context_tokens", "--prefix-cache-min-context-tokens", type=int, default=None,
                        help="短于该 token 数的请求不读写 SSD 缓存，0 = 不限制（默认 0）；对应 FASTLLM_PREFIX_CACHE_MIN_CONTEXT_TOKENS")
    parser.add_argument("--prefix_cache_write_min_reuse", "--prefix-cache-write-min-reuse", type=int, default=None,
                        help="同一前缀至少出现几次才写入 SSD，0/1 = 不限制（默认 0）；对应 FASTLLM_PREFIX_CACHE_WRITE_MIN_REUSE")
    parser.add_argument("--prefix_cache_drain_timeout_s", "--prefix-cache-drain-timeout-s", type=int, default=None,
                        help="服务关闭时等待缓存写完的上限（秒，默认 300）；对应 FASTLLM_PREFIX_CACHE_DRAIN_TIMEOUT_S")
    parser.add_argument("--prefix_cache_write_workers", "--prefix-cache-write-workers", type=int, default=None,
                        help="缓存写入并行通道数，1-16（默认 4）；对应 FASTLLM_PREFIX_CACHE_WRITE_WORKERS")
    parser.add_argument("--prefix_cache_write_mode", "--prefix-cache-write-mode", choices=("parallel", "serial"), default=None,
                        help="缓存写入方式：parallel（默认，按 write_workers 并行）或 serial（单通道）；对应 FASTLLM_PREFIX_CACHE_WRITE_MODE")
    parser.add_argument("--prefix_cache_pack_workers", "--prefix-cache-pack-workers", type=int, default=None,
                        help="缓存打包线程数，1-16（默认 4）；对应 FASTLLM_PREFIX_CACHE_PACK_WORKERS")
    parser.add_argument("--prefix_cache_pinned_slots", "--prefix-cache-pinned-slots", type=int, default=None,
                        help="每个写入通道的锁页缓冲槽数（每槽 8 MiB），1-64（默认 4）；对应 FASTLLM_PREFIX_CACHE_PINNED_SLOTS")
    parser.add_argument("--prefix_cache_d2_staging_mb", "--prefix-cache-d2-staging-mb", type=int, default=None,
                        help="每个写入通道从显卡拷出数据的暂存预算（MiB，默认 1024）；对应 FASTLLM_PREFIX_CACHE_D2_STAGING_MB")
    parser.add_argument("--prefix_cache_gpu_pin_limit_mb", "--prefix-cache-gpu-pin-limit-mb", type=int, default=None,
                        help="保存时每张卡可暂时保留的显存页预算（MiB，默认自动 = min(256, 缓存池/10)）；对应 FASTLLM_PREFIX_CACHE_GPU_PIN_LIMIT_MB")
    parser.add_argument("--prefix_cache_host_limit_max_mb", "--prefix-cache-host-limit-max-mb", type=int, default=None,
                        help="自动主机内存预算的基础上限（MiB，默认 8192）；显式 --prefix_cache_host_limit_mb 时不生效；对应 FASTLLM_PREFIX_CACHE_HOST_LIMIT_MAX_MB")
    parser.add_argument("--prefix_cache_hash_mode", "--prefix-cache-hash-mode", choices=("inline", "pool1", "pool4"), default=None,
                        help="缓存校验哈希的计算方式：inline（默认）、pool1、pool4；对应 FASTLLM_PREFIX_CACHE_HASH_MODE")
    parser.add_argument("--prefix_cache_hash_pool_mb", "--prefix-cache-hash-pool-mb", type=int, default=None,
                        help="哈希线程池的内存预算（MiB，默认 512，仅 pool1/pool4 时生效）；对应 FASTLLM_PREFIX_CACHE_HASH_POOL_MB")
    parser.add_argument("--prefix_cache_storage_version", "--prefix-cache-storage-version",
                        dest = "prefix_cache_storage_version", type = int, choices = (4,), default = 4,
                        help = "外层目录清单格式（仅 4）；与存储引擎无关，存储引擎默认 V5，见 --prefix_cache_v5")
    parser.add_argument("--gpu_mem_ratio", type = float, default = 0.9, help = "GPU显存使用比例，如0.9表示使用90%%的显存")
    parser.add_argument("--cuda_slab", type = int, default = None,
                        help = "CUDA模型权重slab大小（MiB）；默认按模型选择，0表示关闭")
    parser.add_argument("--mtp", type = int, default = 0, help = "支持MTP的模型每步生成的draft token数，0表示关闭（默认），当前最大8")
    parser.add_argument("--draft_min_p", "--draft-min-p", "--mtp_min_p", "--mtp-min-p",
                        dest = "mtp_min_p", type = _probability, default = None,
                        help = "草稿置信度阈值，默认 0 关闭。Qwen4 DFlash2 / MTP 非贪婪采样至少验证一个草稿，"
                               "后续位置的最高提议概率低于阈值时截短，全批使用共同宽度。也支持 Qwen4 / GLM-5.3 贪婪 MTP。")
    parser.add_argument("--mtp_fp8_draft_head", "--mtp-fp8-draft-head",
                        type = int, choices = [0, 1], default = None,
                        help = "Qwen3.5 系列多卡 MTP 的 FP8 draft 输出头；1 开启，0 复用原输出头以节省显存；未指定时沿用 FASTLLM_MTP_FP8_DRAFT_HEAD（默认开启）")
    parser.add_argument("--dspark", type = int, default = 0,
                        help = "启用 DSpark 并指定每轮候选数，外置草稿配合 --draft 使用。Naive N0.5 可将较短的训练 block 扩展至最多 15 个候选")
    draft_parallel = parser.add_mutually_exclusive_group()
    draft_parallel.add_argument("--dspark_tp_size", "--dspark-tp-size", type = _positive_int, default = None,
                        help = "Naive/MiMo 外置 DSpark 草稿 TP 数，1 为单卡；默认使用主模型 CUDA TP 的卡数，dense 草稿用 TP，MoE 草稿用 DP，布局不支持时回退单卡；兼容 FASTLLM_DSPARK_TP")
    draft_parallel.add_argument("--dspark_dp_size", "--dspark-dp-size", type = _positive_int, default = None,
                        help = "Naive/MiMo 外置 DSpark 草稿 DP 副本数；按完整请求分摊计算，增加 BF16 权重副本，KV 按请求分配；与草稿 TP 参数互斥")
    parser.add_argument("--speculative_algorithm", "--speculative-algorithm",
                        dest = "speculative_algorithm", type = str, default = "",
                        help = "投机解码算法；off 关闭，或选择 mtp、dspark、dflash、dfly2、clover")
    parser.add_argument("--speculative_draft_model_path", "--speculative-draft-model-path",
                        "--draft", "--draft_model_path", "--dspark_model",
                        dest = "speculative_draft_model_path", type = str, default = "",
                        help = "MTP/DSpark/DFlash draft 模型目录；MTP 也可指定 mtp.safetensors 或 Qwen4 MTP GGUF")
    parser.add_argument("--draft_tokens", type = _positive_int, default = -1,
                        help = "每轮最多使用的 draft token 数；未指定时读取 draft 配置；外置 DSpark 的候选数小于训练 block 时取其前缀")
    parser.add_argument("--draft_gpu_resident", "--draft-gpu-resident", type=int, choices=(0, 1), default=None,
                        help="DeepSeek-V4.1 DSpark 草稿专家显存策略：1 要求全驻留，0 关闭全驻留优先；未指定保持现有策略。支持单卡/PP/TP，需 MXFP4 草稿；--auto 会检查预算，显存不足时报错")
    parser.add_argument("--speculative_num_draft_tokens", "--speculative-num-draft-tokens",
                        dest = "speculative_num_draft_tokens", type = int, default = -1,
                        help = "DFlash/DFly2/Clover 每轮 block token 数（含 anchor）")
    parser.add_argument("--speculative_dspark_block_size", "--speculative-dspark-block-size",
                        dest = "speculative_dspark_block_size", type = int, default = -1,
                        help = "外置 DSpark 的训练 block size 校验值；必须与 draft config 一致，候选数使用 --draft_tokens")
    parser.add_argument("--speculative_dspark_confidence_threshold", "--speculative-dspark-confidence-threshold",
                        dest = "speculative_dspark_confidence_threshold", type = float, default = 0.5,
                        help = "DSpark confidence 前缀阈值，范围 [0,1]；0 表示不按置信度提前截短候选；DeepSeek V4.1 --auto 默认0，其余默认0.5")
    parser.add_argument("--triton", action = "store_true", help = "启用Triton CUDA算子")
    
    parser.add_argument('--custom', type = str, default = "", help = '指定描述自定义模型的python文件')
    parser.add_argument('--lora', type = str, default = "", help = '指定lora路径')
    parser.add_argument('--cache_dir', type = str, default = "", help = '指定缓存模型文件的路径')
    parser.add_argument('--dtype_config', type = str, default = "", help = '指定权重类型配置文件')
    parser.add_argument('--fp8_prefill', choices=['auto', 'true', 'false'], default='auto',
                        help='FP8 权重的 prefill 激活量化开关；true 启用 W8A8，false 保持权重量化路径，auto 沿用默认策略')
    parser.add_argument('--ori', type = str, default = "", help = '原始模型权重，读取GGUF文件时可以使用')
    parser.add_argument('--mmproj', type = str, default = "", help = '多模态投影GGUF文件（仅在读取GGUF主模型时有效）')

    parser.add_argument('--tool_call_parser', type = str, default = "auto", help = '使用的tool_call_parser类型')
    parser.add_argument('--chat_template', type = str, default = "", help = '使用的chat_template文件')

    return parser

def add_server_args(parser):
    parser.add_argument("--pd", default="", help="Fast KV Manager PD configuration as a JSON object")
    parser.add_argument("--model_name", type = str, default = '', help = "部署的模型名称, 调用api时会进行名称核验")
    parser.add_argument("--host", type = str, default="0.0.0.0", help = "API server host")
    parser.add_argument("--port", type = int, default = 8080, help = "API server port")
    parser.add_argument("--api_key", "--api-key", type = str, default = "", help = "API Key")
    parser.add_argument("--temperature", type = float, default = None, help = "覆盖服务端默认 temperature，未指定则使用模型默认值")
    parser.add_argument("--top_p", type = float, default = None, help = "覆盖服务端默认 top_p，未指定则使用模型默认值")
    parser.add_argument("--top_k", type = int, default = None, help = "覆盖服务端默认 top_k，未指定则使用模型默认值")
    parser.add_argument("--repeat_penalty", "--repetition_penalty", dest = "repeat_penalty",
                        type = float, default = None, help = "覆盖服务端默认 repeat_penalty，未指定则使用模型默认值")
    parser.add_argument("--think", type = str, default = "false", help="if <think> lost")
    parser.add_argument("--hide_input", action = 'store_true', help = "不显示请求信息")
    parser.add_argument("--dev_mode", action = 'store_true', help = "开发模式, 启用后能够获取对话列表并主动停止")
    parser.add_argument(
        "--startup-progress",
        choices = ["off", "ndjson"],
        default = "off",
        help = "启动进度输出格式；ndjson 会向 stderr 输出 FTLLM_PROGRESS 事件",
    )

def expand_cudapp_device(device_str):
    if not device_str or not device_str.startswith("cudapp="):
        return device_str
    spec = device_str[len("cudapp="):]
    if ',' in spec:
        raw_device_ids = [device_id.strip() for device_id in spec.split(',')]
        if any(device_id == '' for device_id in raw_device_ids):
            raise ValueError(f"invalid cudapp device list: {spec}")
        device_ids = [int(device_id) for device_id in raw_device_ids]
        return str({f'cuda:{device_id}': 1 for device_id in device_ids})
    if ':' in spec:
        weights = [int(w) for w in spec.split(':')]
    else:
        n = int(spec)
        weights = [1] * n
    return str({f'cuda:{i}': w for i, w in enumerate(weights)})


def _configure_dspark(args, tokens, model_path=None):
    threshold = float(getattr(args, "speculative_dspark_confidence_threshold", 0.5))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("--speculative_dspark_confidence_threshold must be in [0, 1]")
    if model_path is not None:
        os.environ["FASTLLM_DSPARK_MODEL_PATH"] = model_path
    if tokens > 0:
        os.environ["FASTLLM_DSPARK_TOKENS"] = str(tokens)
    os.environ["FASTLLM_DSPARK_CONFIDENCE_THRESHOLD"] = str(threshold)
    args.speculative_algorithm = "dspark"


def make_normal_llm_model(args, startup_progress = None):
    if startup_progress is not None:
        startup_progress.progress("initializing", 0, 1)
    if (args.model and args.model != ''):
        if (args.model.endswith(".json") and os.path.exists(args.model)):
            with open(args.model, "r", encoding = "utf-8") as file:
                args_config = json.load(file)
                cli_explicit = set(getattr(args, "_auto_explicit", ()))
                explicit = cli_explicit | set(args_config)
                unified_auto = (getattr(args, "auto", False) or args_config.get("auto", False) or
                                getattr(args, "autotune", False) or args_config.get("autotune", False))
                for it in args_config.keys():
                    # The positional model is the configuration file itself;
                    # its saved model/path still needs resolving. Other supplied
                    # CLI options override the saved auto configuration.
                    if unified_auto and it in cli_explicit and it != "model":
                        continue
                    if (it == "FASTLLM_ACTIVATE_NUMA" or it == "FASTLLM_NUMA_THREADS"):
                        os.environ[it] = str(args_config[it])
                    value = args_config[it]
                    if it == "kvmem" and value is not None:
                        value = _kvmem_arg(value if isinstance(value, str) else json.dumps(value))
                    setattr(args, it, value)
                args._auto_explicit = sorted(explicit)

    if getattr(args, "autotune", False):
        args.auto = True

    # Resolve after saved JSON/CLI precedence, before model-specific fast paths.
    from .kernel_policy import resolve_mode
    if getattr(args, "auto", False) and getattr(args, "kernel_tune", None) is not None:
        args._auto_explicit = sorted(set(getattr(args, "_auto_explicit", ())) | {"kernel_tune"})
    resolve_mode(args)

    if getattr(args, "engram_path", None):
        os.environ["FASTLLM_DSV41_ENGRAM_PATH"] = os.path.abspath(os.path.expanduser(args.engram_path))

    draft_gpu_resident = getattr(args, "draft_gpu_resident", None)
    if draft_gpu_resident not in (None, 0, 1):
        raise ValueError("--draft-gpu-resident must be 0 or 1")
    # This is model configuration, not a sticky process-wide opt-in.
    os.environ.pop("FASTLLM_DSPARK_GPU_RESIDENT", None)
    if draft_gpu_resident is not None:
        os.environ["FASTLLM_DSPARK_GPU_RESIDENT"] = str(int(draft_gpu_resident))

    if getattr(args, "auto", False):
        args._auto_explicit = [name for name in getattr(args, "_auto_explicit", ())
                               if name not in ("device", "moe_device") or getattr(args, name, None)]

    user_set_device = bool(args.device and args.device != "")
    prefill_batch_auto = getattr(args, 'prefill_batch_tokens', None) is None
    prefill_batch_tokens = 0 if prefill_batch_auto else args.prefill_batch_tokens
    args.prefill_batch_tokens = prefill_batch_tokens
    prefill_max_wait_ms = getattr(args, 'prefill_max_wait_ms', 0)
    prefill_batch_requests = getattr(args, 'prefill_batch_requests', 0)
    prefill_max_requests = getattr(args, 'prefill_max_requests', 0)
    prefill_min_decode_requests = getattr(args, 'prefill_min_decode_requests', 0)
    prefill_values = (prefill_batch_tokens, prefill_max_wait_ms, prefill_batch_requests,
                      prefill_max_requests, prefill_min_decode_requests)
    if (not all(isinstance(value, int) and 0 <= value <= 2147483647 for value in prefill_values)
            or (prefill_max_requests > 0 and prefill_batch_requests > prefill_max_requests)):
        raise ValueError("prefill coalescing requires non-negative int32 values, a positive token target, and batch_requests <= max_requests when capped")
    prefill_scheduling = {}
    for name in ('prefill_dp_balance', 'prefill_chunked'):
        value = getattr(args, name, False)
        if not isinstance(value, bool) and value not in ('true', 'false'):
            raise ValueError(name + ' must be true or false')
        prefill_scheduling[name] = value is True or value == 'true'
    for name in ('prefill_adaptive_requests', 'prefill_chunk_max_wait_ms', 'prefill_fairness_ms'):
        value = getattr(args, name, 0)
        if type(value) is not int or not 0 <= value <= 2147483647:
            raise ValueError(name + ' must be a non-negative int32')
        prefill_scheduling[name] = value
    kv_admission_reserve = getattr(args, 'kv_admission_reserve', None)
    if kv_admission_reserve is not None:
        if type(kv_admission_reserve) is not int or not 0 <= kv_admission_reserve <= 2147483647:
            raise ValueError("--kv_admission_reserve must be a non-negative int32")
        if kv_admission_reserve > 0 and not prefill_scheduling['prefill_chunked']:
            raise ValueError("--kv_admission_reserve requires chunked prefill batching")
    if (not prefill_scheduling['prefill_chunked'] and
            (prefill_scheduling['prefill_chunk_max_wait_ms'] or prefill_scheduling['prefill_fairness_ms'])):
        raise ValueError('prefill chunk timing requires prefill_chunked')
    user_set_moe_device = bool(args.moe_device and args.moe_device != "")
    # Resolve this after loading a saved JSON configuration. An explicit zero
    # must remain an opt-out, including when another model previously used slabs.
    cuda_slab_auto = getattr(args, "cuda_slab", None) is None
    args.cuda_slab = 0 if cuda_slab_auto else max(0, int(args.cuda_slab))
    if str(getattr(args, "speculative_algorithm", "") or "").strip().lower() == "off":
        # Explicitly disabling speculation takes precedence over saved draft settings.
        args.mtp = args.dspark = 0
        args.draft_tokens = -1
        args.speculative_draft_model_path = ""
        args.speculative_algorithm = ""
    mtp = _normalize_mtp_arg(getattr(args, "mtp", 0))
    args.mtp = mtp
    speculative_algorithm = str(
        getattr(args, "speculative_algorithm", "") or "").strip().lower()
    speculative_draft_path = str(
        getattr(args, "speculative_draft_model_path", "") or "").strip()
    draft_tokens = int(getattr(args, "draft_tokens", -1))
    dspark_tokens = int(getattr(args, "dspark", 0) or 0)
    if dspark_tokens < 0:
        raise ValueError("--dspark must be >= 0")
    if mtp > 0 and dspark_tokens > 0:
        raise ValueError("MTP and --dspark cannot be enabled together")
    if mtp > 0 and not speculative_algorithm:
        speculative_algorithm = "mtp"
    if dspark_tokens > 0 and not speculative_algorithm:
        speculative_algorithm = "dspark"
    extrapolated_dspark_block = None
    draft_config = None
    draft_architectures = []
    draft_text_config = {}
    draft_has_mtp_weights = False
    draft_is_mtp_gguf = False
    draft_is_dspark_gguf = False
    draft_is_inkling_gguf = False
    if speculative_draft_path:
        speculative_draft_path = os.path.abspath(
            os.path.expanduser(speculative_draft_path))
        draft_is_file = os.path.isfile(speculative_draft_path)
        draft_is_mtp_gguf = draft_is_file and speculative_draft_path.lower().endswith(".gguf")
        if draft_is_mtp_gguf:
            metadata = read_gguf_metadata(speculative_draft_path, {"general.architecture", "dflash.block_size",
                                                                  "qwen4exp.nextn_predict_layers", "qwen4exp.block_count"})
            draft_is_dspark_gguf = metadata.get("general.architecture") == "dflash"
            if draft_is_dspark_gguf:
                gguf_draft_block = int(metadata.get("dflash.block_size", 0))
                if gguf_draft_block < 1:
                    raise ValueError("DSpark GGUF requires a positive block size")
                draft_is_inkling_gguf = "joint_proj.weight" in read_gguf_tensor_names(speculative_draft_path)
                if draft_is_inkling_gguf:
                    if gguf_draft_block < 2:
                        raise ValueError("Inkling DSpark GGUF requires an anchor and at least one proposal")
                    requested = int(getattr(args, "speculative_dspark_block_size", -1))
                    if requested > 0 and requested != gguf_draft_block:
                        raise ValueError("Inkling DSpark block size must match its GGUF draft")
                if speculative_algorithm and speculative_algorithm != "dspark":
                    raise ValueError("DSpark GGUF requires the dspark algorithm")
                speculative_algorithm = "dspark"
                draft_is_mtp_gguf = False
        if draft_is_mtp_gguf:
            arch = metadata.get("general.architecture")
            names = read_gguf_tensor_names(speculative_draft_path)
            if arch == "qwen4exp-mtp":
                if not names or any(not name.startswith("mtp.") for name in names):
                    raise ValueError("external MTP GGUF must contain only mtp.* tensors")
            elif arch == "qwen4exp" and metadata.get("qwen4exp.nextn_predict_layers") == 1:
                prefix = "blk.%d." % (metadata.get("qwen4exp.block_count", 0) - 1)
                if (prefix + "nextn.eh_proj.weight" not in names or
                        any(not name.startswith(prefix) and name not in {"output.weight", "token_embd.weight"}
                            for name in names)):
                    raise ValueError("external Qwen4 MTP GGUF must contain only the next-token prediction layer")
            else:
                raise ValueError("external MTP GGUF must have qwen4exp-mtp architecture or one Qwen4 next-token layer")
            draft_has_mtp_weights = True
            draft_text_config = {"model_type": "qwen4_exp", "mtp_num_hidden_layers": 1}
            if speculative_algorithm and speculative_algorithm != "mtp":
                raise ValueError("Qwen4 MTP GGUF requires the mtp speculative algorithm")
        elif not draft_is_dspark_gguf:
            draft_config_dir = (os.path.dirname(speculative_draft_path)
                                if draft_is_file else speculative_draft_path)
            draft_config_path = os.path.join(draft_config_dir, "config.json")
            if not os.path.isfile(draft_config_path):
                raise ValueError(
                    "speculative draft model has no adjacent config.json: %s" %
                    speculative_draft_path)
            with open(draft_config_path, "r", encoding = "utf-8") as file:
                draft_config = json.load(file)
            draft_architectures = draft_config.get("architectures", [])
            draft_text_config = draft_config.get("text_config", draft_config)
            if not isinstance(draft_text_config, dict):
                draft_text_config = {}
            draft_has_mtp_weights = (
                (draft_is_file and
                 speculative_draft_path.lower().endswith(".safetensors")) or
                os.path.isfile(os.path.join(draft_config_dir, "mtp.safetensors")))
            if not draft_has_mtp_weights:
                draft_index_path = os.path.join(
                    draft_config_dir, "model.safetensors.index.json")
                if os.path.isfile(draft_index_path):
                    with open(draft_index_path, "r", encoding = "utf-8") as file:
                        draft_index = json.load(file)
                    draft_weight_map = draft_index.get("weight_map", {})
                    draft_has_mtp_weights = isinstance(
                        draft_weight_map, dict) and any(
                            str(name).startswith("mtp.")
                            for name in draft_weight_map)
        if not speculative_algorithm:
            if "DFlash2DraftModel" in draft_architectures:
                speculative_algorithm = "dflash"
            elif "DSparkDraftModel" in draft_architectures:
                speculative_algorithm = "dspark"
            elif (draft_has_mtp_weights and
                  int(draft_text_config.get("mtp_num_hidden_layers", 0) or 0) > 0):
                speculative_algorithm = "mtp"
            else:
                raise ValueError(
                    "cannot infer draft type from checkpoint: %s" %
                    speculative_draft_path)
    if draft_tokens > 0 and not speculative_algorithm and not speculative_draft_path:
        speculative_algorithm = "dspark"
    if (speculative_algorithm == "dspark" and not speculative_draft_path and
            draft_tokens > 0):
        if dspark_tokens > 0 and dspark_tokens != draft_tokens:
            raise ValueError(
                "--draft_tokens and --dspark specify different token counts")
        dspark_tokens = draft_tokens
        args.dspark = dspark_tokens
    if speculative_algorithm and speculative_algorithm not in ("mtp", "dspark", "dflash", "clover", "dfly2"):
        raise ValueError(
            "--speculative_algorithm currently supports off, mtp, dspark, dflash, dfly2 or clover")
    dfly2_block_size = 0
    if speculative_algorithm == "dfly2":
        if mtp or dspark_tokens or speculative_draft_path:
            raise ValueError("HY4-Flash DFly2 uses the checkpoint's embedded draft weights")
        width = int(getattr(args, "speculative_num_draft_tokens", -1))
        width = width if width > 0 else (draft_tokens + 1 if draft_tokens > 0 else 4)
        if not 2 <= width <= 16 or (draft_tokens > 0 and draft_tokens + 1 != width):
            raise ValueError("DFly2 requires 2–16 verification rows, including the anchor")
        dfly2_block_size = width
    if speculative_algorithm == "clover" and (mtp or dspark_tokens or speculative_draft_path or draft_tokens > 0):
        raise ValueError("Clover shares the target model; use --speculative_num_draft_tokens for its block width")
    if speculative_algorithm == "dspark" and mtp > 0:
        raise ValueError("MTP and DSpark cannot be enabled together")
    if (speculative_algorithm == "dspark" and not speculative_draft_path and
            dspark_tokens <= 0):
        raise ValueError(
            "DSpark requires either --dspark N for an embedded checkpoint or "
            "--speculative_draft_model_path")
    for env_name in (
            "FASTLLM_DSPARK_MODEL_PATH",
            "FASTLLM_DSPARK_TOKENS",
            "FASTLLM_DSPARK_CONFIDENCE_THRESHOLD",
            "FASTLLM_DFLASH_MODEL_PATH",
            "FASTLLM_DFLASH_BLOCK_SIZE"):
        os.environ.pop(env_name, None)
    if speculative_algorithm == "dflash":
        if not speculative_draft_path:
            raise ValueError(
                "DFlash requires --speculative_draft_model_path")
        if not os.path.isdir(speculative_draft_path):
            raise ValueError(
                "DFlash draft checkpoint must be a directory: %s" %
                speculative_draft_path)
        if mtp > 0:
            raise ValueError("DFlash and --mtp cannot be enabled together")
        if dspark_tokens > 0:
            raise ValueError("DFlash and --dspark cannot be enabled together")
        if "DFlash2DraftModel" not in draft_architectures:
            raise ValueError(
                "draft checkpoint is not DFlash2DraftModel: %s" %
                speculative_draft_path)
        dflash_config = draft_config.get("dflash_config", {})
        configured_block = int(dflash_config.get("block_size", 0))
        requested_block = int(
            getattr(args, "speculative_num_draft_tokens", -1))
        if draft_tokens > 0:
            draft_block = draft_tokens + 1
            if requested_block > 0 and requested_block != draft_block:
                raise ValueError(
                    "--draft_tokens and --speculative_num_draft_tokens "
                    "specify different DFlash block sizes")
            requested_block = draft_block
        if requested_block <= 0:
            requested_block = configured_block
        if (draft_tokens > 0 and
                not 1 <= draft_tokens < configured_block):
            raise ValueError(
                "DFlash --draft_tokens must be in [1, checkpoint block_size - 1] "
                "(requested=%d, checkpoint block_size=%d)" %
                (draft_tokens, configured_block))
        if configured_block < 2 or not 2 <= requested_block <= configured_block:
            raise ValueError(
                "DFlash block tokens must be in [2, checkpoint block_size] "
                "(requested=%d, checkpoint=%d)" %
                (requested_block, configured_block))
        os.environ["FASTLLM_DFLASH_MODEL_PATH"] = speculative_draft_path
        os.environ["FASTLLM_DFLASH_BLOCK_SIZE"] = str(requested_block)
        args.speculative_draft_model_path = speculative_draft_path
        args.speculative_algorithm = "dflash"
        args.speculative_num_draft_tokens = requested_block
    elif speculative_algorithm == "mtp":
        if dspark_tokens > 0:
            raise ValueError("MTP and --dspark cannot be enabled together")
        if speculative_draft_path:
            if not draft_has_mtp_weights:
                raise ValueError(
                    "MTP checkpoint contains no mtp.* safetensors: %s" %
                    speculative_draft_path)
            draft_model_type = str(
                draft_text_config.get("model_type", "") or "")
            if not draft_is_mtp_gguf and draft_model_type not in ("qwen3_5", "qwen3_5_text"):
                raise ValueError(
                    "external MTP checkpoint must be Qwen3.5, got model_type=%s" %
                    draft_model_type)
        if draft_tokens > 0:
            if mtp > 0 and mtp != draft_tokens:
                raise ValueError(
                    "--mtp and --draft_tokens specify different MTP draft counts")
            mtp = draft_tokens
        elif mtp <= 0 and speculative_draft_path:
            # Qwen4 auto uses four verifier rows (anchor + three drafts),
            # matching the existing target CUDA Graph width.
            mtp = 3 if draft_is_mtp_gguf and getattr(args, "auto", False) else 5
        if mtp <= 0:
            raise ValueError("MTP requires --mtp N or an external --draft checkpoint")
        args.mtp = mtp
        args.speculative_draft_model_path = speculative_draft_path
        args.speculative_algorithm = "mtp"
    elif draft_is_dspark_gguf:
        if draft_tokens > 0 and dspark_tokens > 0 and draft_tokens != dspark_tokens:
            raise ValueError("--draft_tokens and --dspark specify different token counts")
        default_tokens = gguf_draft_block - 1 if draft_is_inkling_gguf else gguf_draft_block
        dspark_tokens = draft_tokens if draft_tokens > 0 else dspark_tokens or default_tokens
        args.dspark = dspark_tokens
        args.speculative_draft_model_path = speculative_draft_path
        _configure_dspark(args, dspark_tokens)
    elif speculative_draft_path:
        if not os.path.isdir(speculative_draft_path):
            raise ValueError(
                "DSpark draft checkpoint must be a directory: %s" %
                speculative_draft_path)
        if "DSparkDraftModel" not in draft_architectures:
            raise ValueError(
                "draft checkpoint is not DSparkDraftModel: %s" %
                speculative_draft_path)
        configured_block = int(draft_config.get("block_size", 0))
        requested_block = int(
            getattr(args, "speculative_dspark_block_size", -1))
        if requested_block > 0 and requested_block != configured_block:
            raise ValueError("DSpark block size must match the checkpoint (requested=%d, checkpoint=%d)" %
                             (requested_block, configured_block))
        if draft_tokens > 0 and dspark_tokens > 0 and draft_tokens != dspark_tokens:
            raise ValueError("--draft_tokens and --dspark specify different token counts")
        draft_tokens = draft_tokens if draft_tokens > 0 else dspark_tokens or -1
        if getattr(args, "dspark_tp_size", None) is not None and getattr(args, "dspark_dp_size", None) is not None:
            raise ValueError("dspark_tp_size and dspark_dp_size are mutually exclusive")
        if configured_block <= 0:
            raise ValueError("DSpark checkpoint block_size must be positive")
        if draft_tokens > configured_block:
            if draft_tokens > 15 or not (args.path or args.model):
                raise ValueError("DSpark width %d exceeds checkpoint block_size %d" %
                                 (draft_tokens, configured_block))
            # Extrapolation depends on the target architecture resolved below.
            extrapolated_dspark_block = configured_block
        else:
            _configure_dspark(args, draft_tokens, speculative_draft_path)
        if draft_tokens > 0:
            args.draft_tokens = draft_tokens
        args.speculative_draft_model_path = speculative_draft_path
    elif dspark_tokens > 0:
        _configure_dspark(args, dspark_tokens)

    usenuma = False
    try:
        from ftllm.env import env
        usenuma = env.use_numas
    except:
        pass
    if (args.path == '' or args.path is None):
        args.path = args.model
    if (args.path == '' or args.path is None):
        print("model can't be empty. (Example: ftllm run MODELNAME)")
        exit(0)
    if (_arg_enabled(getattr(args, "triton", False))):
        if not _configure_triton_compiler_python():
            args.triton = False
    if not(os.path.exists(args.path)):
        if (hasattr(args, "model_name") and args.model_name == ''):
            args.model_name = args.path
        from ftllm.download import HFDNormalDownloader
        from ftllm.download import find_metadata
        from ftllm.download import search_model
        if (not(os.path.exists(get_fastllm_cache_path(args.path, args.cache_dir))) and not(find_metadata(args.path))):
            print("Can't find model \"" + args.path + "\", try to find similar one.")
            search_result = search_model(args.path)
            if (len(search_result) > 0):
                args.path = search_result[0]["id"]
                print("Replace model to \"" + args.path + "\"")
            else:
                exit(0)
        downloader = HFDNormalDownloader(args.path, local_dir = get_fastllm_cache_path(args.path, args.cache_dir))
        downloader.run()
        args.path = str(downloader.local_dir)
    
    config_path = os.path.join(args.path, "config.json")
    if (not(os.path.exists(config_path)) and args.ori != "" and os.path.exists(os.path.join(args.ori, "config.json"))):
        config_path = os.path.join(args.ori, "config.json")
    gguf_config = None
    if os.path.isfile(args.path) and args.path.lower().endswith((".gguf", ".basalt")):
        # --ori may describe HF DSpark weights that are absent from the GGUF.
        # V4.1 startup defaults must follow the actual backbone metadata.
        if (draft_is_dspark_gguf or not os.path.exists(config_path) or
                read_gguf_metadata(args.path, {"general.architecture"}).get("general.architecture") == "deepseek41"):
            gguf_config = get_gguf_model_config(args.path)
    if draft_is_dspark_gguf:
        if gguf_config is None:
            raise ValueError("DSpark GGUF requires a GGUF target")
        if draft_is_inkling_gguf:
            if gguf_config.get("gguf_architecture") != "inkling2_loop":
                raise ValueError("Inkling DSpark GGUF requires an Inkling GGUF target")
        else:
            from .deepseek_v41_gguf import dspark_config as read_dspark_config
            gguf_config.update(read_dspark_config(speculative_draft_path, gguf_config))
    is_moe_model = False
    is_ernie55_model = False
    is_thread_tp_moe_model = False
    is_multicuda_tp_model = False
    is_deepseek_v41_model = False
    is_laguna_hybrid_tp_model = False
    is_laguna_model = False
    is_inkling_model = False
    is_naive_n05_model = False
    is_qwen35_model = False
    is_qwen38_flash_next_model = False
    is_glm5_next_model = False
    is_deepseek_v4_model = False
    is_dots3_note_model = False
    is_clover_model = False
    is_hy4_flash_model = False
    if (os.path.exists(config_path) or gguf_config is not None):
        try:
            if gguf_config is None:
                with open(config_path, "r", encoding="utf-8") as file:
                    config = json.load(file)
            else:
                config = gguf_config
            if getattr(args, "mmproj", "") and config.get("gguf_architecture") == "deepseek41":
                from .deepseek_v41_gguf import vision_config
                config.update(vision_config(args.mmproj, config))
            architectures = config.get("architectures", [])
            architecture = architectures[0] if architectures else ""
            model_type = config.get("model_type", "")
            is_inkling_model = (architecture == "Inkling2LoopForConditionalGeneration" or
                                model_type == "inkling2_loop")
            is_clover_model = model_type == "clover_moe"
            is_hy4_flash_model = model_type == "hy_v4_flash"
            is_naive_n05_model = _is_naive_n05_family(config)
            if is_naive_n05_model:
                is_thread_tp_moe_model = True
            is_laguna_model = (architecture == 'LagunaForCausalLM' or
                                model_type == 'laguna')
            is_dots3_note_model = (
                architecture == 'Dots3NoteForCausalLM' or
                model_type == 'dots3_note')
            text_model_type = ""
            if isinstance(config.get("text_config"), dict):
                text_model_type = config["text_config"].get("model_type", "")
            is_loop_model = model_type == "sensenova_loop"
            if is_loop_model:
                if args.dtype == "auto":
                    args.dtype = "bfloat16"
                if args.atype == "auto":
                    args.atype = "bfloat16"
            is_qwen35_model = not is_loop_model and (
                architecture in (
                    "Qwen3_5ForConditionalGeneration",
                    "Qwen3_5MoeForConditionalGeneration",
                ) or
                model_type in ("qwen3_5", "qwen3_5_moe") or
                text_model_type in ("qwen3_5_text", "qwen3_5_moe_text")
            )
            if (is_qwen35_model or is_loop_model) and getattr(args, "auto", False):
                from .auto_config import apply_model_defaults
                apply_model_defaults(args, config)
                mtp = args.mtp
                speculative_algorithm = args.speculative_algorithm
            is_qwen38_flash_next_model = (
                architecture in ("Qwen3_8FlashNextForConditionalGeneration",
                                 "Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration") or
                model_type in ("qwen3_8_flash_next", "qwen4_exp", "qwen4_moe") or
                text_model_type in ("qwen3_8_flash_next_text", "qwen4_exp_text", "qwen4_moe_text")
            )
            if is_qwen35_model or is_qwen38_flash_next_model:
                # The v4 backend has a complete default profile. Explicit
                # --prefix_cache false remains the opt-out for controls.
                if str(getattr(args, "prefix_cache", "") or "").lower() not in (
                        "false", "0", "off"):
                    args.prefix_cache = "true"
                    if not getattr(args, "prefix_cache_dir", None):
                        args.prefix_cache_dir = _configured_prefix_cache_dir()
                    if getattr(args, "prefix_cache_disk_gb", None) is None:
                        args.prefix_cache_disk_gb = 256.0
                    if getattr(args, "prefix_cache_restore_policy", None) is None:
                        args.prefix_cache_restore_policy = "auto"
                    if getattr(args, "prefix_cache_checkpoint_interval", -1) <= 0:
                        args.prefix_cache_checkpoint_interval = 256
                    if getattr(args, "prefix_cache_checkpoint_jobs", -1) <= 0:
                        args.prefix_cache_checkpoint_jobs = 8
                    if getattr(args, "prefix_cache_host_limit_mb", -1) < 0:
                        args.prefix_cache_host_limit_mb = 0
            is_glm5_next_model = (
                architecture == "Glm5NextForConditionalGeneration" or
                model_type == "glm5_next" or
                text_model_type == "glm5_next_text"
            )
            if is_glm5_next_model:
                is_thread_tp_moe_model = True
            is_deepseek_v4_model = (
                architecture in ("DeepseekV4ForCausalLM",
                                 "DeepSeekV4ForCausalLM") or
                model_type == "deepseek_v4"
            )
            # DeepSeek-V4.1 的内置 DSpark 草稿层同样存放在 mtp.*，但配置在 text_config 里，
            # 校验较短前缀时保留训练 block；候选数更大时扩展整个运行时草稿 block。
            is_deepseek_v41_model = (
                architecture in ("DeepseekV41ForCausalLM",
                                 "DeepSeekV41ForCausalLM") or
                model_type == "deepseek_v41" or
                text_model_type == "deepseek_v41_text"
            )
            dspark_config = config
            if is_deepseek_v41_model and isinstance(config.get("text_config"), dict):
                dspark_config = config["text_config"]
            if is_deepseek_v41_model and getattr(args, "auto", False):
                from .auto_config import apply_model_defaults
                apply_model_defaults(args, config)
                dspark_tokens = args.dspark
                if dspark_tokens > 0:
                    # Also refresh defaults for explicit --dspark / GGUF drafts.
                    speculative_algorithm = args.speculative_algorithm
                    _configure_dspark(args, dspark_tokens)
            if speculative_algorithm == "dspark":
                if is_inkling_model:
                    if speculative_draft_path and not draft_is_inkling_gguf:
                        raise ValueError("Inkling DSpark requires its embedded draft or a matching GGUF draft")
                    block = gguf_draft_block if draft_is_inkling_gguf else int(config.get("mtp_config", {}).get("block_size", 0))
                    if not 1 <= dspark_tokens < block:
                        raise ValueError(f"Inkling DSpark accepts 1 to {block - 1} proposals")
                elif model_type == "ernie5_5_moe" or architecture == "Ernie5_5_MoeForCausalLM":
                    block = int(config.get("dspark_block_size", 0))
                    if speculative_draft_path or not 1 <= dspark_tokens <= block:
                        raise ValueError(f"ERNIE 5.5 requires its embedded DSpark head and 1 to {block} proposals")
                elif speculative_draft_path and not draft_is_dspark_gguf:
                    if (architecture != "KimiK3ForConditionalGeneration" and
                            model_type != "kimi_k3" and not is_naive_n05_model):
                        raise ValueError(
                            "external DSpark draft checkpoints currently target "
                            "Kimi-K3 / Naive-N0.5, got architecture=%s model_type=%s" %
                            (architecture, model_type))
                else:
                    if not (is_deepseek_v4_model or is_deepseek_v41_model):
                        raise ValueError(
                            "Embedded DSpark requires a DeepSeek-V4 / V4.1 checkpoint with "
                            "embedded mtp.* DSpark weights, got architecture=%s "
                            "model_type=%s" % (architecture, model_type))
                    checkpoint_block = int(dspark_config.get(
                        "dspark_block_size", 0) or 0)
                    target_layers = dspark_config.get("dspark_target_layer_ids", [])
                    noise_token = int(dspark_config.get(
                        "dspark_noise_token_id", -1) or -1)
                    if (checkpoint_block <= 0 or not target_layers or
                            noise_token < 0):
                        raise ValueError(
                            "DeepSeek-V4 checkpoint is missing embedded DSpark "
                            "configuration")
                    if is_deepseek_v41_model:
                        if dspark_tokens < 1:
                            raise ValueError(
                                "DeepSeek-V4.1 DSpark draft tokens must be positive "
                                "(requested=%d)" % dspark_tokens)
                    elif dspark_tokens < checkpoint_block:
                        raise ValueError(
                            "DSpark draft tokens must be at least the checkpoint training "
                            "block size (requested=%d, checkpoint=%d)" %
                            (dspark_tokens, checkpoint_block))
            elif speculative_algorithm == "dflash":
                if not (is_qwen35_model or is_qwen38_flash_next_model):
                    raise ValueError(
                        "DFlash2 draft checkpoints require a supported Qwen "
                        "target, got architecture=%s model_type=%s" %
                        (architecture, model_type))
            elif speculative_algorithm == "mtp":
                if is_deepseek_v4_model:
                    if speculative_draft_path:
                        raise ValueError(
                            "DeepSeek-V4 MTP uses the checkpoint's embedded "
                            "DSpark weights and does not accept an external draft")
                    checkpoint_block = int(config.get(
                        "dspark_block_size", 0) or 0)
                    target_layers = config.get(
                        "dspark_target_layer_ids", [])
                    noise_token = int(config.get(
                        "dspark_noise_token_id", -1) or -1)
                    if (checkpoint_block <= 0 or not target_layers or
                            noise_token < 0):
                        raise ValueError(
                            "DeepSeek-V4 checkpoint is missing embedded DSpark "
                            "configuration")
                    if mtp < checkpoint_block:
                        raise ValueError(
                            "DeepSeek-V4 MTP draft tokens must be at least the "
                            "checkpoint training block size "
                            "(requested=%d, checkpoint=%d)" %
                            (mtp, checkpoint_block))
                    dspark_tokens = mtp
                    args.dspark = mtp
                    _configure_dspark(args, dspark_tokens)
                    speculative_algorithm = args.speculative_algorithm
                    print(
                        "[Fastllm] DeepSeek-V4 --mtp uses the checkpoint's "
                        "embedded DSpark draft weights.",
                        flush=True,
                    )
                elif is_glm5_next_model:
                    if speculative_draft_path:
                        raise ValueError(
                            "GLM-5.3 MTP uses the checkpoint's embedded "
                            "next-token prediction layer and does not accept an external draft")
                elif is_loop_model and mtp not in (1, 2):
                    raise ValueError("SenseNova Loop supports one or two embedded MTP draft tokens")
                elif not (is_qwen35_model or is_loop_model or is_qwen38_flash_next_model):
                    raise ValueError(
                        "MTP currently requires a SenseNova-Loop, Qwen3.5, Qwen3.8-Flash-Next or GLM-5.3 target, got "
                        "architecture=%s model_type=%s" %
                        (architecture, model_type))
                if (not is_deepseek_v4_model and speculative_draft_path and not (
                        os.path.isfile(args.path) and
                        args.path.lower().endswith(".gguf"))):
                    raise ValueError(
                        "external MTP attachment currently requires a GGUF target")
            is_moe_model = _is_moe_architecture(architecture, model_type, text_model_type)

            is_step3p5 = (architecture == 'Step3p5ForCausalLM' or
                          model_type == 'step3p5' or
                          text_model_type == 'step3p5')
            is_step3p7 = (architecture == 'Step3p7ForConditionalGeneration' or
                          model_type == 'step3p7')
            if args.cache_history == "" and (is_moe_model or is_step3p5 or is_inkling_model):
                if not (is_qwen38_flash_next_model and getattr(args, "attn_dp_size", 1) > 1):
                    args.cache_history = "true"
            if is_step3p5:
                is_thread_tp_moe_model = True
                if (args.moe_device == "" and not(args.device and args.device != "")):
                    total_mem_gib = _total_memory_gib()
                    can_hold_cpu_moe = total_mem_gib >= 220.0
                    if (_has_cuda_device() and can_hold_cpu_moe):
                        args.device = "cuda"
                        args.moe_device = "cpu"
                    else:
                        args.device = "cpu"
                        args.moe_device = "disk"
                if (args.chunked_prefill_size != "auto" and args.chunked_prefill_size <= 0):
                    args.chunked_prefill_size = 128
                if (args.tokens <= 0 and not is_step3p7 and not _uses_thread_tp(getattr(args, "tp", ""))):
                    args.tokens = 32768

            if (architecture == 'Qwen3ForCausalLM' or architecture == 'Qwen3MoeForCausalLM' or
                architecture == 'DeepseekV4ForCausalLM' or model_type == 'deepseek_v4' or
                architecture == 'LagunaForCausalLM' or model_type == 'laguna' or
                architecture == 'Qwen3_5MoeForConditionalGeneration' or
                model_type == 'qwen3_5_moe' or text_model_type == 'qwen3_5_moe_text' or
                is_qwen38_flash_next_model or
                architecture == 'Glm4MoeForCausalLM' or architecture == 'GlmMoeDsaForCausalLM' or
                architecture == 'Glm5NextForConditionalGeneration' or
                architecture == 'HYV3ForCausalLM' or model_type == 'glm_moe_dsa' or
                model_type == 'glm5_next' or text_model_type == 'glm5_next_text' or
                model_type == 'hy_v3' or
                architecture == 'KimiK3ForConditionalGeneration' or
                model_type == 'kimi_k3'):
                if (args.enable_thinking == ""):
                    args.enable_thinking = "true"
            if ((architecture == 'Qwen3_5ForConditionalGeneration' or
                 model_type == 'qwen3_5' or text_model_type == 'qwen3_5_text') and
                (not user_set_device) and _has_cuda_device()):
                args.device = "cuda"
            is_ernie55_model = architecture == 'Ernie5_5_MoeForCausalLM' or model_type == 'ernie5_5_moe'
            if is_ernie55_model and args.atype == "auto":
                args.atype = "bfloat16"
            if (architecture == 'Qwen3MoeForCausalLM' or model_type == 'qwen3_moe' or
                architecture == 'HYV3ForCausalLM' or model_type == 'hy_v3' or is_ernie55_model):
                is_thread_tp_moe_model = True
            if (architecture == 'Qwen3_5MoeForConditionalGeneration' or
                model_type == 'qwen3_5_moe' or text_model_type == 'qwen3_5_moe_text'):
                is_thread_tp_moe_model = True
            if (architecture == 'MiniMaxM2ForCausalLM' or model_type == 'minimax_m2'):
                is_thread_tp_moe_model = True
            if (_prefers_laguna_hybrid_tp(architecture, model_type)):
                is_laguna_hybrid_tp_model = True
            if (_prefers_multicuda_tp(architecture, model_type, text_model_type)):
                is_multicuda_tp_model = True
            if (architecture == 'DeepseekV41ForCausalLM' or
                    model_type == 'deepseek_v41' or
                    text_model_type == 'deepseek_v41_text'):
                is_deepseek_v41_model = True
            if (is_moe_model):
                if ((not(args.device and args.device != ""))):
                    args.device = "cuda"
                    if (not user_set_moe_device):
                        args.moe_device = "cpu"
                        if (usenuma):
                            args.moe_device = "numa"
            if ("quantization_config" in config):
                quantization_config = config["quantization_config"]
                try:
                    if (args.dtype == "auto" and quantization_config['bits'] == 4 and quantization_config['group_size']):
                        args.dtype = "int4g" + str(quantization_config["group_size"])
                except:
                    pass
                try:
                    if (args.dtype == "auto" and quantization_config['quant_method'] == "fp8" and 
                        (quantization_config['fmt'] == "e4m3" or quantization_config['fmt'] == "float8_e4m3fn")):
                        args.dtype = "fp8_e4m3"
                except:
                    pass
                try:
                    if (args.path.lower().find("-fp8") != -1):
                        args.dtype = "fp8_e4m3";
                except:
                    pass
        except:
            if speculative_algorithm:
                raise
            pass
    if extrapolated_dspark_block is not None:
        if not is_naive_n05_model:
            raise ValueError("DSpark width %d exceeds checkpoint block_size %d for this target" %
                             (draft_tokens, extrapolated_dspark_block))
        _configure_dspark(args, draft_tokens, speculative_draft_path)
    if dfly2_block_size and not is_hy4_flash_model:
        raise ValueError("--speculative_algorithm dfly2 requires a HY4-Flash checkpoint")
    if is_clover_model:
        from .clover_config import prepare as prepare_clover
        prepare_clover(args, config)
    elif speculative_algorithm == "clover":
        raise ValueError("--speculative_algorithm clover requires a Clover checkpoint")
    if draft_gpu_resident == 1 and (not is_deepseek_v41_model or args.dspark <= 0):
        raise ValueError("--draft-gpu-resident 1 requires DeepSeek-V4.1 with DSpark enabled")
    automatic_plan = None
    if getattr(args, "autotune", False):
        from ftllm import llm
        from .autotune import resolve as resolve_autotune
        automatic_plan = resolve_autotune(args, llm.get_cuda_memory_info)
        user_set_device = user_set_moe_device = True
    elif getattr(args, "_autotune_plan", None) is not None:
        # Isolated tuning workers already carry a capacity-checked concrete plan.
        automatic_plan = args._autotune_plan
        user_set_device = user_set_moe_device = True
    elif getattr(args, "auto", False):
        from ftllm import llm
        from .auto_config import resolve as resolve_auto_config
        automatic_plan = resolve_auto_config(args, llm.get_cuda_memory_info)
        user_set_device = user_set_moe_device = True
    raw_tp_arg = getattr(args, "tp", "")
    normalized_tp_arg = _normalize_thread_tp_arg(raw_tp_arg)
    if raw_tp_arg != "" and normalized_tp_arg != raw_tp_arg:
        args.tp = normalized_tp_arg
    _explain_thread_tp_arg(raw_tp_arg, normalized_tp_arg)
    _configure_expert_parallel(args, is_naive_n05_model, is_qwen38_flash_next_model)

    if (_uses_thread_tp(getattr(args, "tp", ""))):
        tp_device = _first_thread_tp_cuda_device(args.tp)
        cuda_spec = _thread_tp_cuda_device_spec(args.tp)
        if is_multicuda_tp_model:
            target_spec = cuda_spec
            if len(_thread_tp_cuda_device_ids(cuda_spec)) > 1:
                target_spec = "multicuda:" + cuda_spec.split(":", 1)[1]
            if user_set_device and str(args.device).strip().lower() != target_spec:
                print("[tp] DeepSeek-V4 --tp overrides the main device "
                      f"{args.device} => {target_spec}")
            # DeepSeek-V4 executes multi-device tensor parallel through the
            # MultiCuda executor. A one-device --tp remains a normal CUDA path.
            args.device = target_spec
            if (not user_set_moe_device):
                args.moe_device = target_spec
        elif is_clover_model:
            args.device = cuda_spec
            if not user_set_moe_device:
                args.moe_device = cuda_spec
        elif is_laguna_hybrid_tp_model:
            multicuda_spec = "multicuda:" + cuda_spec.split(":", 1)[1]
            if (not user_set_device):
                args.device = tp_device
            if (not user_set_moe_device):
                args.moe_device = multicuda_spec
        else:
            if (not user_set_device):
                # Qwen's NUMA prefill workers discover GPUs from the main
                # device map, so include every requested TP device by default.
                args.device = (cuda_spec or tp_device) if is_qwen38_flash_next_model else tp_device
            if (not user_set_moe_device):
                args.moe_device = (_thread_tp_cuda_device_spec(args.tp) or args.device) if is_thread_tp_moe_model else args.device
    hybrid_auto_plan = automatic_plan
    from .hybrid_auto import requested as hybrid_auto_requested
    if hybrid_auto_requested(args):
        from ftllm import llm
        from .hybrid_auto import resolve as resolve_hybrid_auto
        hybrid_auto_plan = resolve_hybrid_auto(args, llm.get_cuda_memory_info)
    if (is_naive_n05_model and _uses_thread_tp(getattr(args, "tp", "")) and
            _thread_tp_cuda_device_count(args.tp) > 1 and cuda_slab_auto):
        # TP produces thousands of small expert shards per GPU. Keep compact
        # NVFP4 sources in slabs that Marlin can release one layer at a time.
        args.cuda_slab = 16
    if ((is_multicuda_tp_model or is_laguna_hybrid_tp_model) and
            _uses_multicuda_device(args.moe_device)):
        # Large MoE checkpoints have tens of thousands of routed-expert tensors.
        # Pack their TP shards into slabs to avoid exhausting the CUDA driver's
        # allocation-count limit before device memory is full.
        if cuda_slab_auto:
            # Laguna TP=4 owns 64 experts/rank.  Its merged gate-up and down
            # sources are 6 MiB and 3 MiB, and one layer is exactly 576 MiB per
            # rank.  A 96 MiB slab packs both shapes and the whole layer without
            # tail waste, which is required to fit the FP8 checkpoint on 32 GB
            # Blackwell cards.  Other layouts retain the established default.
            args.cuda_slab = (96 if is_laguna_hybrid_tp_model and
                              _thread_tp_cuda_device_count(args.tp) == 4
                              else 256)
    if (is_qwen38_flash_next_model and cuda_slab_auto and
            _uses_cuda_device(args.device) and
            (args.moe_device_layers >= 0 or
             _uses_cuda_device(args.moe_device))):
        # ModelOpt NVFP4 expands each 16-value expert block to twelve bytes.
        # One Qwen3.8 expert therefore uses 2.34375 MiB for merged gate-up and
        # 1.171875 MiB for down.  A 225 MiB slab packs 64 experts exactly and
        # avoids CUDA page/allocation overhead from tens of thousands of tiny
        # expert tensors.
        args.cuda_slab = 225
    elif (is_qwen38_flash_next_model and cuda_slab_auto and
            _uses_cuda_device(args.device) and
            args.moe_device_layers < 0 and
            str(args.moe_device).strip().lower() in ("cpu", "numa", "disk")):
        # Host-offloaded experts have their own cache arena. Pack the persistent
        # dense GPU weights and native BF16 draft experts instead: their many
        # small allocations otherwise waste CUDA allocation pages.
        # A 64 MiB slab retains 256-byte alignment and the existing compute paths.
        args.cuda_slab = 64
    if (is_glm5_next_model and gguf_config is not None and cuda_slab_auto and
            _uses_thread_tp(getattr(args, "tp", "")) and
            (args.moe_device_layers >= 0 or _uses_cuda_device(args.moe_device))):
        # Resident expert TP doubles the number of small packed allocations.
        # Pack them into the existing weight slabs instead of paying CUDA's
        # allocation granularity for each shard. Explicit --cuda_slab wins.
        args.cuda_slab = 64
    if is_qwen38_flash_next_model and hybrid_auto_plan is not None:
        hybrid_auto_plan["cuda_slab"] = args.cuda_slab
    if ((args.device and args.device.find("numa") != -1) or args.moe_device.find("numa") != -1 or
        (args.device and args.device.find("tfacc") != -1) or args.moe_device.find("tfacc") != -1):
        os.environ["FASTLLM_ACTIVATE_NUMA"] = "ON"
        if (args.threads == -1):
            try:
                import glob
                numa_nodes = sorted(glob.glob("/sys/devices/system/node/node[0-9]*"))
                numa_count = len(numa_nodes)
                try:
                    requested_numas = int(os.environ.get("FT_NUMAS", "0"))
                except ValueError:
                    requested_numas = 0
                if 0 < requested_numas <= numa_count:
                    numa_count = requested_numas
                if numa_count > 0:
                    physical_cores_per_numa = set()
                    for entry in os.listdir(numa_nodes[0]):
                        if entry.startswith("cpu") and entry[3:].isdigit():
                            siblings_path = os.path.join(numa_nodes[0], entry, "topology", "thread_siblings_list")
                            if os.path.exists(siblings_path):
                                with open(siblings_path, "r") as f:
                                    physical_cores_per_numa.add(f.read().strip())
                    cpus_per_numa = len(physical_cores_per_numa) if physical_cores_per_numa else 1
                    args.threads = max(1, numa_count * (cpus_per_numa - 4))
                    if hasattr(os, "sched_getaffinity"):
                        # Workers spin between tasks. Leave CPUs available for
                        # the inference/CUDA controller even under numactl.
                        available_cpus = len(os.sched_getaffinity(0))
                        args.threads = min(args.threads, max(1, available_cpus - 4))
                else:
                    args.threads = 4
            except:
                args.threads = 4
    if (args.threads == -1):
        try:
            available_cores = len(os.sched_getaffinity(0))  # 参数 0 表示当前进程
            args.threads = max(1, min(32, available_cores - 2))
        except:
            args.threads = max(1, min(32, os.cpu_count() - 2))
    if is_multicuda_tp_model and _uses_multicuda_device(args.device) and \
            "numa" in str(args.moe_device).lower():
        _configure_multicuda_worker_affinity(args.tp, args.threads)
    if ("FT_THREADS" not in os.environ and "FASTLLM_NUMA_THREADS" not in os.environ):
        os.environ["FT_THREADS"] = str(args.threads)
    atype_was_auto = (args.atype == "auto")
    if (args.atype == "auto"):
        if (args.device in ["cpu", "numa", "tfacc"]):
            args.atype = "float32"
    if (args.moe_device == ""):
        args.moe_device = args.device
    if (is_dots3_note_model and
            str(args.moe_device).strip().lower() == "cpu"):
        os.environ.setdefault("FASTLLM_CPU_FP8_DECODE_ROW_TILE", "4")
        os.environ.setdefault("FASTLLM_DOTS3_NOTE_PREFILL_FUSED", "1")
        os.environ.setdefault("FASTLLM_CPU_FP8_SMALL_BATCH", "1")
        os.environ.setdefault(
            "FASTLLM_DOTS3_NOTE_PREFILL_MAX_EXPERT_BATCH", "5")
        os.environ.setdefault(
            "FASTLLM_DOTS3_NOTE_PREFILL_LPT_SCHEDULE", "1")
        os.environ.setdefault("FASTLLM_DOTS3_NOTE_PREFETCH_WEIGHTS", "1")
        os.environ.setdefault("FASTLLM_DOTS3_NOTE_CPU_LM_HEAD", "1")
    raw_main_device = str(args.device or "").strip()
    os.environ["FASTLLM_CUDAPP_SERIAL"] = "1" if raw_main_device.lower().startswith("cudapp=") else "0"

    tp_arg = getattr(args, "tp", "")
    indexer_storage = getattr(args, "indexer_tp_storage", "replicated")
    if indexer_storage not in ("replicated", "layer_shard", "context_shard"):
        raise ValueError("indexer_tp_storage must be replicated, layer_shard or context_shard")
    if indexer_storage in ("layer_shard", "context_shard"):
        if not is_naive_n05_model:
            raise ValueError(f"Indexer {indexer_storage} storage currently supports Naive DSA models only")
        if _thread_tp_cuda_device_count(tp_arg or os.environ.get("FASTLLM_TP", "")) < 2:
            raise ValueError(f"Indexer {indexer_storage} storage requires --tp with at least two CUDA devices")
    if (tp_arg != ""):
        os.environ["FASTLLM_TP"] = tp_arg
        if (_uses_thread_tp(tp_arg)):
            if (atype_was_auto and not is_deepseek_v41_model):
                # DeepSeek-V4.1 的 SetDataType 只接受 float32（推理精度由模型内部
                # 自己按 BF16 走），--tp 不能像其它模型那样把 atype 改成 float16。
                args.atype = "bfloat16" if (is_laguna_model or is_naive_n05_model or is_inkling_model) else "float16"
            if (not(args.device and args.device != "")):
                args.device = _first_thread_tp_cuda_device(tp_arg)
    if (args.moe_atype == "" and is_moe_model and args.dtype == "fp8_e4m3"):
        if (is_laguna_model and _uses_thread_tp(tp_arg)):
            args.moe_atype = "bfloat16"
        elif (architecture == "Dots3NoteForCausalLM" or model_type == "dots3_note"):
            args.moe_atype = "bfloat16"
        elif (_uses_cuda_device(args.moe_device)):
            args.moe_atype = "float16"
        elif (_uses_thread_tp(tp_arg)):
            args.moe_atype = "bfloat16"
    if (args.device and args.device != ""):
        expanded = expand_cudapp_device(args.device)
        if expanded != args.device:
            print(f"[device] cudapp expand: {args.device} => {expanded}", flush=True)
            args.device = expanded
    if (args.moe_device and args.moe_device != ""):
        args.moe_device = expand_cudapp_device(args.moe_device)
    if is_deepseek_v41_model or is_qwen38_flash_next_model or is_glm5_next_model:
        # Native model initialization resolves auto from effective per-layer
        # placements, after TP fallback. Keep auto intact for subsequent models.
        os.environ.setdefault("FASTLLM_EXECUTION_MODE", "auto")
    _configure_sm89_fp8_linear_triton(args)
    _configure_sm120_mxfp4_grouped_triton(
        args, config if is_deepseek_v41_model else {})
    attention_dp = getattr(args, "attn_dp_size", 1)
    if attention_dp < 1:
        raise ValueError("--attn-dp-size must be positive")
    if attention_dp > 1:
        if is_qwen38_flash_next_model:
            if attention_dp != 2 or getattr(args, "ep", None) != 2 or speculative_algorithm not in ("", "none", "dflash"):
                raise ValueError("Experimental Qwen4 Attention DP requires DP2, EP2 and ordinary or DFlash2 text inference")
            if getattr(args, "kvmem", None) is not None:
                raise ValueError("Experimental Qwen4 Attention DP requires device-local KV")
            prefix = getattr(args, "prefix_cache", "")
            if prefix in ("", None):
                prefix = os.environ.get("FASTLLM_PREFIX_CACHE", "")
            if str(prefix).strip().lower() not in ("", "0", "false", "off", "no") or _arg_enabled(args.cache_history):
                raise ValueError("Prefix cache is not implemented for experimental Qwen4 Attention DP")
        else:
            if not (is_deepseek_v41_model or is_naive_n05_model):
                raise ValueError("Attention DP requires a DeepSeek V4.1, Naive/MiMo, or Qwen4 EP2 adapter")
            if speculative_algorithm not in ("", "none", "dspark"):
                raise ValueError("Attention DP currently supports DSpark or ordinary decoding")
        if is_naive_n05_model and indexer_storage == "layer_shard":
            raise ValueError("Naive Attention DP supports replicated or context_shard Indexer storage")
        if is_naive_n05_model and args.kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "fp4", "nvfp4", "fp4_e2m1"):
            raise ValueError("Naive Attention DP supports BF16, FP8 or FP4 KV")
        world = _thread_tp_cuda_device_count(getattr(args, "tp", ""))
        if world < attention_dp or world % attention_dp:
            raise ValueError("--attn-dp-size must divide the total --tp device count")
    if (prefill_batch_tokens == 0 and not (prefill_batch_auto and attention_dp > 1) and
            (any(prefill_values[1:]) or any(prefill_scheduling.values()))):
        raise ValueError("prefill coalescing and scheduling require a positive token budget")
    history_explicit = args.cache_history not in ("", None)
    history_enabled = _arg_enabled(args.cache_history)
    pd_options = json.loads(args.pd) if getattr(args, "pd", "") else None
    pd_prefill = pd_options is not None and pd_options.get("role") == "prefill"
    l2_bytes = getattr(args, "prefix_cache_l2_bytes", 0)
    kv_bytes = getattr(args, "prefix_cache_l2_kv_bytes", None)
    swa_bytes = getattr(args, "prefix_cache_l2_swa_bytes", None)
    split_limits = {} if kv_bytes is None and swa_bytes is None else dict(kv_bytes=kv_bytes, swa_bytes=swa_bytes)
    l2_enabled = prefix_cache_budget(l2_bytes, kv_bytes, swa_bytes) > 0
    if l2_enabled and (not is_naive_n05_model or pd_options is not None or
                       (history_explicit and not history_enabled)):
        raise ValueError("L2 prefix cache requires a standalone Naive model with GPU history enabled")
    _configure_qwen35_auto_fast_paths(args, is_qwen35_model, mtp)
    os.environ["FASTLLM_DSV41_DECODER_SWA_BOUNDED_REPLAY"] = (
        "1" if _arg_enabled(getattr(args, "fast_prefill", False)) else "0")
    from ftllm import llm
    if hasattr(llm, "set_cuda_graph"):
        graph_enabled = (automatic_plan["automatic"]["cuda_graph"] if automatic_plan is not None else
                         _fastllm_env_flag_enabled("FASTLLM_CUDA_GRAPH"))
        llm.set_cuda_graph(graph_enabled)
    llm.set_moe_device_layers(-1)
    cache_bytes = _memory_size_bytes(getattr(args, "moe_cuda_cache", 0))
    if draft_gpu_resident == 1:
        from .hybrid_auto import devices as draft_devices, draft_cache_device
        draft_cache_device(*draft_devices(args))  # Validate topology before loading weights.
        if "disk" in str(args.moe_device):
            raise ValueError("--draft-gpu-resident 1 requires CPU/NUMA or GPU-resident experts; disk expert caches are not supported")
        if (args.moe_device_layers != 0 and cache_bytes <= 0 and
                any(kind in str(args.moe_device) for kind in ("cpu", "numa", "disk"))):
            raise ValueError("--draft-gpu-resident 1 requires a GPU expert cache; use --auto or --moe_cuda_cache")
    if hybrid_auto_plan and "moe_cuda_cache_per_device" in hybrid_auto_plan:
        llm.set_moe_cuda_cache(cache_bytes, hybrid_auto_plan["moe_cuda_cache_per_device"])
    else:
        llm.set_moe_cuda_cache(cache_bytes)
    llm.set_moe_cache_policy(
        half_life=getattr(args, "moe_cache_half_life", 128.),
        update_interval=getattr(args, "moe_cache_update_interval", 1),
        max_replacements=getattr(args, "moe_cache_max_replacements", 96),
        max_bytes=_memory_size_bytes(getattr(args, "moe_cache_max_bytes", 0)),
        min_heat=getattr(args, "moe_cache_min_heat", 1.),
        margin=getattr(args, "moe_cache_margin", 1.),
        factor=getattr(args, "moe_cache_factor", 1.),
        min_residence=getattr(args, "moe_cache_min_residence", 0),
        prefill_prior=getattr(args, "moe_cache_prefill_prior", 0.),
        rank_by_bytes=getattr(args, "moe_cache_rank_by_bytes", False))
    llm.set_moe_cpu_cache(
        _memory_size_bytes(getattr(args, "moe_cpu_cache", 0)))
    llm.set_ngram_device(args.ngram_device)
    device_map = args.device
    if (args.device and args.device != ""):
        try:
            import ast
            device_map = ast.literal_eval(args.device)
            if (isinstance(device_map, list) or isinstance(device_map, dict)):
                llm.set_device_map(device_map)
            else:
                llm.set_device_map(args.device)
        except:
            llm.set_device_map(args.device)
    placement = (automatic_plan or {}).get("recurrent_expert_placement")
    if automatic_plan and "autotune_placement" in automatic_plan:
        disk = automatic_plan["autotune_placement"]
        placement = dict(front=disk["front"], tail="disk", tail_layers=disk["disk_layers"])
    if placement:
        llm.set_device_map(placement["front"], True)
        llm.set_layered_moe_device_map(placement["tail"])
        llm.set_moe_device_layers(placement["tail_layers"])
    elif args.moe_device and args.device:
        front_moe_device = device_map if isinstance(device_map, (list, dict)) else args.device
        if (_uses_thread_tp(tp_arg) and is_thread_tp_moe_model):
            front_moe_device = _thread_tp_cuda_device_spec(tp_arg) or args.device
        try:
            import ast
            moe_device_map = ast.literal_eval(args.moe_device)
            if (args.moe_device_layers >= 0):
                llm.set_device_map(front_moe_device, True)
                if (isinstance(moe_device_map, list) or isinstance(moe_device_map, dict)):
                    llm.set_layered_moe_device_map(moe_device_map)
                else:
                    llm.set_layered_moe_device_map(args.moe_device)
                llm.set_moe_device_layers(args.moe_device_layers)
            elif (isinstance(moe_device_map, list) or isinstance(moe_device_map, dict)):
                llm.set_device_map(moe_device_map, True)
            else:
                llm.set_device_map(args.moe_device, True)
        except:
            if (args.moe_device_layers >= 0):
                llm.set_device_map(front_moe_device, True)
                llm.set_layered_moe_device_map(args.moe_device)
                llm.set_moe_device_layers(args.moe_device_layers)
            else:
                llm.set_device_map(args.moe_device, True)
    llm.set_cpu_threads(args.threads)
    llm.set_cpu_low_mem(args.low)
    if (args.cuda_embedding or getattr(args, "low_gpu_mem", False)):
        llm.set_cuda_embedding(bool(args.cuda_embedding))
    llm.set_cuda_shared_expert(
        args.cuda_shared_expert.lower() not in ["", "false", "0", "off"]
    )
    if (args.enable_amx.lower() not in ["", "false", "0", "off"]):
        llm.set_enable_amx(True)
    if (args.tokens > 0):
        llm.set_max_tokens(args.tokens)
    apply_page_size_default(args)
    if (args.page_size > 0):
        llm.set_page_size(args.page_size)
    fp8_prefill = str(getattr(args, "fp8_prefill", "auto")).lower()
    if fp8_prefill not in ("auto", "true", "false"):
        raise ValueError("fp8_prefill must be auto, true or false")
    if fp8_prefill != "auto":
        os.environ["FASTLLM_CUDA_NATIVE_FP8_PREFILL"] = "1" if fp8_prefill == "true" else "0"
    apply_prefix_cache_env(args)
    apply_image_embedding_cache_env(args)
    apply_vision_device_env(args)
    apply_multimodal_warmup_env(args, is_qwen35_model or is_qwen38_flash_next_model)
    if (hasattr(args, 'gpu_mem_ratio')):
        llm.set_gpu_mem_ratio(args.gpu_mem_ratio)
    if (hasattr(args, 'cuda_slab') and hasattr(llm, 'set_cuda_slab')):
        llm.set_cuda_slab(args.cuda_slab)
    os.environ["FASTLLM_QWEN35_ENABLE_MTP"] = str(mtp)
    mtp_fp8_draft_head = getattr(args, "mtp_fp8_draft_head", None)
    if mtp_fp8_draft_head is not None:
        # Explicit arguments override the environment; omission preserves it.
        os.environ["FASTLLM_MTP_FP8_DRAFT_HEAD"] = "1" if _arg_enabled(mtp_fp8_draft_head) else "0"
    os.environ["FASTLLM_QWEN4_ENABLE_MTP"] = str(
        mtp if is_qwen38_flash_next_model else 0)
    mtp_min_p = getattr(args, "mtp_min_p", None)
    if mtp_min_p is not None:
        mtp_min_p = _probability(mtp_min_p)
        if mtp_min_p > 0 and not ((is_qwen38_flash_next_model and speculative_algorithm == "dflash") or
                                  ((is_qwen38_flash_next_model or is_glm5_next_model) and mtp > 0)):
            raise ValueError("--draft_min_p requires Qwen4 DFlash2, Qwen4 MTP or GLM-5.3 MTP")
        name = "FASTLLM_GLM5_NEXT_MTP_MIN_P" if is_glm5_next_model else "FASTLLM_QWEN4_MTP_MIN_P"
        os.environ[name] = str(mtp_min_p)
    os.environ["FASTLLM_GLM5_NEXT_ENABLE_MTP"] = str(mtp)
    graph = None
    if (args.custom != ""):
        import importlib.util
        spec = importlib.util.spec_from_file_location("custom_module", args.custom)
        if spec is None:
            raise ImportError(f"Cannot load module at {args.custom}")
        custom_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(custom_module)
        if (hasattr(custom_module, "__model__")):
            graph = getattr(custom_module, "__model__")
    if (args.dtype_config != "" and os.path.exists(args.dtype_config)):
        with open(args.dtype_config, "r", encoding="utf-8") as file:
            args.dtype_config = file.read()
    if (args.chat_template != "" and os.path.exists(args.chat_template)):
        with open(args.chat_template, "r", encoding="utf-8") as file:
            args.chat_template = file.read()
    if startup_progress is not None:
        startup_progress.progress("initializing", 1, 1)
        llm.set_model_load_progress_callback(startup_progress.model_load_progress)
    max_context_length = getattr(args, "max_context_length", -1)
    rope_scaling = getattr(args, "rope_scaling", "")
    # A measured Qwen4 KV pool can be smaller than the automatic window.
    # Apply the native-window cap without requesting a guaranteed allocation.
    measured_qwen4_pool = (not rope_scaling and automatic_plan is not None and automatic_plan.get("family") == "qwen4" and
                           automatic_plan.get("tokens") == -1 and
                           not {"max_context_length", "tokens"} & set(getattr(args, "_auto_explicit", ())))
    shrink_only_context = (max_context_length > 0 and not rope_scaling and
                           (measured_qwen4_pool or graph is not None or not os.path.isdir(args.path)))
    from .persistent_prefix import persistent_prefix_environment
    from .kernel_policy import configure as configure_kernels
    kernel_policy = configure_kernels(args)
    native_library = getattr(llm, "fastllm_lib", None)
    library_path = getattr(native_library, "_name", "")
    model = None
    try:
        prefix_model_family = ("qwen3_5" if is_qwen35_model
                               else ("qwen4_exp" if is_qwen38_flash_next_model else None))
        with persistent_prefix_environment(args, prefix_model_family, library_path, native_library):
            model = llm.model(args.path, dtype = args.dtype, kv_cache_dtype = args.kv_cache_dtype,
                                moe_dtype = args.moe_dtype, graph = graph, tokenizer_type = "auto", lora = args.lora,
                                dtype_config = args.dtype_config, ori_model_path = args.ori,
                                chat_template = args.chat_template,
                                tool_call_parser = args.tool_call_parser,
                                external_mtp_path = (speculative_draft_path
                                    if speculative_algorithm == "mtp" or draft_is_dspark_gguf else ""),
                                mmproj_path = args.mmproj,
                                max_context_length = -1 if shrink_only_context else max_context_length,
                                rope_scaling = rope_scaling,
                                indexer_dtype = getattr(args, "indexer_dtype", "auto"),
                                indexer_compute_dtype = getattr(args, "indexer_compute_dtype", "auto"),
                                indexer_tp_storage = indexer_storage,
                                pd_prefill = pd_prefill,
                                **({"projection_type": args.projection_type} if getattr(args, "projection_type", None) else {}),
                                **({"dfly2_block_size": dfly2_block_size} if dfly2_block_size else {}))
        model.no_video = getattr(args, "no_video", False)
        if hybrid_auto_plan is not None:
            model.hybrid_auto_plan = hybrid_auto_plan
        if is_clover_model:
            model.configure_clover(
                mode="self_speculative" if args.speculative_algorithm == "clover" else "low_confidence",
                block_size=(args.speculative_num_draft_tokens if args.speculative_num_draft_tokens > 0 else 32))
        llm.report_model_load_progress("weights_finalize", 0, 1)
        if (args.enable_thinking.lower() in ["", "false", "0", "off"]):
            model.enable_thinking = False
        model.set_atype(args.atype)
        if attention_dp > 1:
            model.configure_attention_parallel(attention_dp)
        if (args.moe_atype != ""):
            model.set_moe_atype(args.moe_atype)
        if is_naive_n05_model:
            if args.speculative_algorithm == "dspark":
                tp_size = getattr(args, "dspark_tp_size", None)
                dp_size = getattr(args, "dspark_dp_size", None)
                if tp_size is not None:
                    model.configure_dspark_parallel(tp_size, replicas=False)
                elif dp_size is not None:
                    model.configure_dspark_parallel(dp_size, replicas=True)
                elif (pd_options is not None and attention_dp > 1 and attention_dp == world
                      and not os.getenv("FASTLLM_DSPARK_TP")):
                    model.configure_dspark_parallel(attention_dp, replicas=True)
            role = pd_options.get("role") if pd_options is not None else None
            # D receives complete state from P. Configure its pool before warmup.
            if not history_explicit:
                history_enabled = _uses_thread_tp(getattr(args, "tp", ""))
            model.set_save_history(history_enabled and role != "decode")
        elif is_ernie55_model:
            prefix_enabled = _arg_enabled(os.getenv("FASTLLM_PREFIX_CACHE", "true"))
            model.set_save_history(prefix_enabled and (history_enabled or not history_explicit))
        elif history_enabled:
            model.set_save_history(True)
            if args.cache_fast in ["", "false", "0", "off"]:
                llm.set_cpu_historycache(True)
        if (args.moe_experts > 0):
            model.set_moe_experts(args.moe_experts)
        if (args.max_batch > 0):
            model.set_max_batch(args.max_batch)
        if not getattr(model, "native_context_window", None):
            model.native_context_window = model.get_max_input_len()
        if (max_context_length > 0):
            if shrink_only_context:
                model.set_max_context_length(max_context_length)
            model.configured_context_window_limit = max_context_length
        if (args.kv_cache_limit != "" and args.kv_cache_limit != "auto"):
            model.set_kv_cache_limit(args.kv_cache_limit)
        if (args.chunked_prefill_size > 0):
            model.set_chunked_prefill_size(args.chunked_prefill_size)
        if getattr(args, "kvmem", None) is not None:
            model.set_kvmem(**_kvmem_options(args, model))
        if prefill_batch_auto and attention_dp > 1:
            # Resolve from the native model after chunk/KVMem configuration and
            # before warmup reserves workspaces and the remaining KV capacity.
            chunks = min(attention_dp, args.max_batch) if args.max_batch > 0 else attention_dp
            prefill_batch_tokens = model.get_chunked_prefill_size() * chunks
            if not 0 < prefill_batch_tokens <= 2147483647:
                raise ValueError("Default attention-DP prefill budget must fit a positive int32")
            args.prefill_batch_tokens = prefill_batch_tokens
            print("[Fastllm] Attention DP prefill batching: %d tokens, max wait %d ms "
                  "(default budget; --prefill_batch_tokens 0 disables it)." %
                  (prefill_batch_tokens, prefill_max_wait_ms))
        if prefill_batch_tokens > 0:
            if any(prefill_values[2:]):
                model.set_prefill_batching(prefill_batch_tokens, prefill_max_wait_ms,
                                          target_requests=prefill_batch_requests,
                                          max_requests=prefill_max_requests,
                                          min_decode_requests=prefill_min_decode_requests)
            else:
                model.set_prefill_batching(prefill_batch_tokens, prefill_max_wait_ms)
        elif is_inkling_model and not prefill_batch_auto:
            model.set_prefill_batching(0)
        if kv_admission_reserve is not None:
            model.set_kv_admission_reserve(kv_admission_reserve)
        if any(prefill_scheduling.values()):
            model.set_prefill_scheduling(balance_dp=prefill_scheduling['prefill_dp_balance'],
                adaptive_requests=prefill_scheduling['prefill_adaptive_requests'],
                chunked=prefill_scheduling['prefill_chunked'],
                chunk_max_wait_ms=prefill_scheduling['prefill_chunk_max_wait_ms'],
                fairness_ms=prefill_scheduling['prefill_fairness_ms'])
        llm.report_model_load_progress("weights_finalize", 1, 1)
        llm.report_model_load_progress("warmup", 0, 1)
        if pd_prefill:
            model.warmup(pd_prefill=pd_options if is_naive_n05_model and attention_dp > 1 else True)
        else:
            model.warmup()
        if max_context_length > 0:
            if measured_qwen4_pool:
                capacity = model.get_kv_cache_token_limit()
                if capacity > 0 and capacity < max_context_length:
                    model.set_max_context_length(capacity)
            print("[Fastllm] Per-session context window limit: %d tokens "
                  "(requested=%d, model max=%d)." %
                  (model.get_max_input_len(), max_context_length, model.native_context_window))
        if l2_enabled:
            model.configure_host_prefix_cache(l2_bytes, **split_limits)
        if kernel_policy is not None:
            model.kernel_policy = kernel_policy
            kernel_policy.save()
        llm.report_model_load_progress("warmup", 1, 1)
        effective_max_batch = model.get_max_batch()
        if (mtp > 0 and args.max_batch > 0 and
                effective_max_batch > 0 and effective_max_batch < args.max_batch):
            raise RuntimeError(
                "MTP startup validation failed: requested --max_batch=%d, but "
                "the current model/TP/MTP/GPU memory configuration safely "
                "supports at most %d concurrent requests. Lower --max_batch "
                "to %d or less, reduce --mtp, or use GPUs with more memory."
                % (args.max_batch, effective_max_batch, effective_max_batch)
            )
        if pd_options is not None:
            model.configure_pd(**pd_options)
        return model
    except Exception:
        if kernel_policy is not None:
            kernel_policy.freeze()
        if model is not None:
            model.release_memory()
        raise
    finally:
        if startup_progress is not None:
            llm.set_model_load_progress_callback(None)

def make_download_parser(add_help = True):
    parser = argparse.ArgumentParser(
            description="Downloads a model or dataset from Hugging Face",
            usage="ftllm download [REPO_ID] [OPTIONS]",
            add_help = add_help
    )
        
    # 位置参数
    parser.add_argument("repo_id", nargs="?", help="Hugging Face repo ID")
    # 选项参数
    parser.add_argument("--include", nargs="+", default=[], help="Include patterns")
    parser.add_argument("--exclude", nargs="+", default=[], help="Exclude patterns")
    parser.add_argument("--hf_username", help="HF username")
    parser.add_argument("--hf_token", help="HF access token")
    parser.add_argument("--tool", choices=["aria2c", "wget"], default="aria2c", help="Download tool")
    parser.add_argument("-x", type=int, default=4, help="Threads for aria2c")
    parser.add_argument("-j", type=int, default=5, help="Concurrent downloads")
    parser.add_argument("--dataset", action="store_true", help="Download dataset")
    parser.add_argument("--local-dir", help="Local directory path")
    parser.add_argument("--revision", default="main", help="Revision to download")
    #parser.add_argument("-h", "--help", action="store_true", help="Show help")
        
    return parser

def get_fastllm_cache_path(model_name: str, cache_path = ""):
    system = sys.platform

    if cache_path == "":
        if system == "win32":
            # Windows: %LOCALAPPDATA%\Temp 或 C:\Users\<user>\AppData\Local\Temp
            cache_path = os.getenv('LOCALAPPDATA', os.path.expanduser('~\\AppData\\Local')) + '\\Temp'
        elif system == "darwin":
            # macOS: ~/Library/Caches
            cache_path = os.path.expanduser('~/Library/Caches')
        else:
            # Linux 和其他 Unix-like 系统: ~/.cache 或 $XDG_CACHE_HOME
            cache_path = os.getenv('XDG_CACHE_HOME', os.path.expanduser('~/.cache'))
        cache_path = os.path.join(cache_path, "fastllm")

        cache_dir = os.getenv("FASTLLM_CACHEDIR")
        if (cache_dir and os.path.isdir(cache_dir)):
            cache_path = cache_dir

    cache_path = os.path.join(cache_path, model_name)
    return cache_path
