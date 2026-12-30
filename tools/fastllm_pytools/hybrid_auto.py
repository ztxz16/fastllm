"""Pre-load memory planning for hybrid MoE inference.

This module resolves opt-in CLI values into the existing explicit configuration.
It reads tensor headers and serialized quantization prefixes, never weight arrays. Estimates include a conservative
workspace allowance; they are capacity plans, not throughput autotuning.
"""

import ast
import copy
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import struct

from . import gguf_metadata as gguf
from .util import _fastllm_env_flag_enabled
from .weight_formats import Tensor, normalize_checkpoint

GiB = 1 << 30
MiB = 1 << 20
AUTO_OPTIONS = ("moe_cuda_cache", "moe_cpu_cache", "chunked_prefill_size", "moe_device_layers")


def requested(args):
    return any(getattr(args, name, None) == "auto" for name in AUTO_OPTIONS)


def _memory_limit_bytes(value, label):
    """Return an optional explicit planner memory size in bytes."""
    if value is None or str(value).strip().lower() in ("", "auto"):
        return None
    if isinstance(value, bool):
        raise ValueError("Hybrid auto: %s is invalid" % label)
    try:
        from .util import _memory_size_bytes
        result = _memory_size_bytes(value)
    except Exception as error:
        raise ValueError("Hybrid auto: %s is invalid" % label) from error
    if result <= 0:
        raise ValueError("Hybrid auto: %s must be positive" % label)
    return result


def gpu_budget(card, ratio, limit):
    available = card["free"] - math.ceil(card["total"] * (1 - ratio))
    return min(available, limit) if limit is not None else available


def interactive_moe_priority(chunk, cache, prompt_target=1024):
    return min(chunk, prompt_target), min(cache, 3 * GiB)


def host_budget(args, ram):
    """Return the effective host budget and normalized cap/override options."""
    limit = _memory_limit_bytes(getattr(args, "auto_host_memory_limit", None), "auto_host_memory_limit")
    override = _memory_limit_bytes(getattr(args, "force_ddr_limit", None), "force_ddr_limit")
    # Saved JSON settings and direct API calls bypass argparse's exclusivity.
    if limit is not None and override is not None:
        raise ValueError("Hybrid auto: --force_ddr_limit and --auto_host_memory_limit are mutually exclusive")
    budget = ram["available"] - min(4 * GiB, max(GiB, ram["total"] // 10))
    if override is not None:
        budget = override
    elif limit is not None:
        budget = min(budget, limit)
    return budget, limit, override



def _gguf_header(path):
    metadata, tensors = {}, []
    with open(path, "rb") as stream:
        if gguf._read_exact(stream, 4) != b"GGUF" or gguf._read_number(stream, "I") not in (2, 3):
            raise ValueError("Hybrid auto: invalid GGUF header")
        count, pairs = gguf._read_number(stream, "Q"), gguf._read_number(stream, "Q")
        for _ in range(pairs):
            key = gguf._read_string(stream)
            keep = not key.startswith(("tokenizer.", "quantize.", "general.tags"))
            value = gguf._read_value(stream, gguf._read_number(stream, "I"), keep)
            if keep:
                metadata[key] = value
        entries = []
        for _ in range(count):
            name = gguf._read_string(stream)
            ndim = gguf._read_number(stream, "I")
            if not 1 <= ndim <= 4:
                raise ValueError("Hybrid auto: invalid GGUF tensor rank")
            shape = tuple(gguf._read_number(stream, "Q") for _ in range(ndim))
            kind, offset = gguf._read_number(stream, "I"), gguf._read_number(stream, "Q")
            if not all(shape):
                raise ValueError("Hybrid auto: empty tensor")
            entries.append((offset, name, shape, kind))
        alignment = int(metadata.get("general.alignment", 32))
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("Hybrid auto: invalid GGUF alignment")
        data_start = (stream.tell() + alignment - 1) // alignment * alignment
        data_size = os.fstat(stream.fileno()).st_size - data_start
        entries.sort()
        for i, (offset, name, shape, kind) in enumerate(entries):
            end = entries[i + 1][0] if i + 1 < len(entries) else data_size
            if not 0 <= offset < end <= data_size:
                raise ValueError("Hybrid auto: invalid GGUF tensor extent")
            # Include alignment padding rather than duplicating ggml's type table.
            tensors.append(Tensor(name, shape[::-1], end - offset, "gguf:%d" % kind))
    return metadata, tensors



def inventory(path):
    """Read a complete local checkpoint; validate shards before budgeting."""
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".gguf":
        metadata, first = _gguf_header(path)
        count = int(metadata.get("split.count", 1))
        if count == 1:
            tensors = first
        else:
            match = re.fullmatch(r"(.*)-\d{5}-of-(\d{5})\.gguf", path.name)
            if not match or int(match[2]) != count:
                raise ValueError("Hybrid auto: cannot resolve GGUF shards")
            tensors = []
            first_metadata = None
            for i in range(count):
                shard = path.with_name("%s-%05d-of-%05d.gguf" % (match[1], i + 1, count))
                if (i == count - 1 and not shard.exists() and first_metadata is not None and
                        first_metadata.get("general.architecture") == "deepseek41" and
                        "deepseek41.ple.layers" in first_metadata):
                    # ISTA publishes the last shard once, shared by its builds.
                    shard = path.parent / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
                md, part = (metadata, first) if shard == path else _gguf_header(shard)
                if int(md.get("split.no", -1)) != i or int(md.get("split.count", 0)) != count:
                    raise ValueError("Hybrid auto: inconsistent GGUF shards")
                if i == 0:
                    first_metadata = md
                tensors.extend(part)
            metadata = first_metadata
            if len(tensors) != int(metadata.get("split.tensors.count", len(tensors))):
                raise ValueError("Hybrid auto: incomplete GGUF tensor directory")
    else:
        with (path / "config.json").open() as stream:
            metadata = json.load(stream)
        index = path / "model.safetensors.index.json"
        if index.exists():
            with index.open() as stream:
                weight_map = json.load(stream)["weight_map"]
            files = sorted(set(weight_map.values()))
        else:
            files = ["model.safetensors"]
            weight_map = None
        tensors = []
        for name in files:
            file = path / name
            # Allow nested shards and in-directory symlinks while retaining
            # the checkpoint boundary and rejecting invalid index names.
            if (Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name or
                    path.resolve() not in file.resolve().parents):
                raise ValueError("Hybrid auto: invalid safetensors shard path")
            with file.open("rb") as stream:
                file_size = os.fstat(stream.fileno()).st_size
                size = struct.unpack("<Q", gguf._read_exact(stream, 8))[0]
                if not 0 < size <= min(128 * MiB, file_size - 8):
                    raise ValueError("Hybrid auto: invalid safetensors header")
                header = json.loads(gguf._read_exact(stream, size))
                for key, item in header.items():
                    if key == "__metadata__":
                        continue
                    start, end = item["data_offsets"]
                    if not 0 <= start < end <= file_size - size - 8:
                        raise ValueError("Hybrid auto: invalid safetensors tensor extent")
                    if weight_map is not None and weight_map.get(key) != name:
                        raise ValueError("Hybrid auto: safetensors index/header mismatch")
                    kind = item["dtype"]
                    if kind == "fastllm":
                        # Data::ExportFastllmFormat prefixes serialized GGUF weights
                        # with version, DataType and ggmlType (three little-endian ints).
                        # Keep the serialized extent as a conservative byte budget.
                        if end - start <= 12:
                            raise ValueError("Hybrid auto: truncated fastllm tensor " + key)
                        stream.seek(8 + size + start)
                        version, dtype, ggml_type = struct.unpack("<iii", gguf._read_exact(stream, 12))
                        if version != 1 or dtype != 9999 or ggml_type < 0:
                            raise ValueError("Hybrid auto: unsupported fastllm serialization for " + key +
                                             " (version=%d, dtype=%d, ggml=%d)" % (version, dtype, ggml_type))
                        kind = "gguf:%d" % ggml_type
                    tensors.append(Tensor(key, tuple(item["shape"]), end - start, kind))
        if weight_map is not None and set(weight_map) != {t.name for t in tensors}:
            raise ValueError("Hybrid auto: incomplete safetensors checkpoint")
    tensors = normalize_checkpoint(metadata, tensors)
    # HY4 has indexed Engram weights; Inkling has no external Engram tables.
    if not path.is_file() and metadata.get("model_type") not in ("hy_v4_flash", "inkling2_loop"):
        engram_path = os.environ.get("FASTLLM_DSV41_ENGRAM_PATH") or metadata.get("engram_table_dir")
        if engram_path:
            external_path = Path(engram_path)
            if external_path.resolve() != path.resolve():
                _, external = inventory(external_path)
                tables = [t for t in external if ".engram.embed." in t.name]
                if not tables:
                    raise ValueError("External Engram checkpoint contains no lookup tables")
                names = {t.name for t in tables}
                tensors = [t for t in tensors if t.name not in names] + tables
        names = {t.name for t in tensors}
        for layer in (metadata.get("text_config") or metadata).get("engram_layer_ids", []):
            prefix = "layers.%d.engram.embed." % layer
            if prefix + "weight" not in names or prefix + "scale" not in names:
                raise ValueError("Checkpoint is missing Engram tables; supply --engram-path")
    if metadata.get("general.architecture") == "deepseek41" and metadata.get("deepseek41.engram.present"):
        name = metadata["deepseek41.engram.file"]
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise ValueError("Hybrid auto: Engram must be adjacent to its GGUF backbone")
        md, tables = _gguf_header(path.parent / name)
        if (md.get("general.architecture") != "deepseek41-engram" or
                not metadata.get("deepseek41.engram.source") or
                md.get("deepseek41.engram.source") != metadata.get("deepseek41.engram.source")):
            raise ValueError("Hybrid auto: mismatched GGUF Engram source")
        tensors.extend(tables)
    if len({t.name for t in tensors}) != len(tensors):
        raise ValueError("Hybrid auto: duplicate tensor names")
    return metadata, tensors


def host_memory(proc=Path("/proc"), *, reclaim_file_cache=True):
    """Effective Linux RAM, including every visible cgroup ancestor limit.

    Credit clean file cache, including mapped/active file pages: the kernel can
    reclaim these under memory pressure. Anonymous memory, shmem and dirty or
    writeback pages remain charged. A parent's usage includes siblings, which
    can constrain this process. Swap is never added to the budget.
    Conservatively exclude CMA regions from the budget for pinned weights and
    non-movable allocations, even when movable pages currently occupy them.
    Callers may explicitly disable file-cache credit for a conservative probe.
    """
    info = {}
    for line in (proc / "meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        info[key] = int(value.split()[0]) * 1024
    cma = max(info.get("CmaTotal", 0), info.get("CmaFree", 0))
    try:
        # KHO scratch uses MIGRATE_CMA without contributing to CmaTotal.
        # zoneinfo reports the full regions in pages, including occupied pages
        # that may migrate into ordinary RAM during weight registration.
        zones = (proc / "zoneinfo").read_text()
        cma = max(cma, sum(int(n) for n in re.findall(
            r"^[ \t]*cma[ \t]+(\d+)[ \t]*$", zones, re.MULTILINE)) * os.sysconf("SC_PAGE_SIZE"))
    except OSError:
        # Older kernels or restricted proc mounts may expose only meminfo.
        pass
    total, available = info["MemTotal"], max(0, info["MemAvailable"] - cma)
    groups = [line.split(":", 2) for line in (proc / "self/cgroup").read_text().splitlines()]
    mounts = (proc / "self/mountinfo").read_text().splitlines()
    for line in mounts:
        before, after = line.split(" - ", 1)
        fields, fs = before.split(), after.split()
        if fs[0] not in ("cgroup", "cgroup2"):
            continue
        v2 = fs[0] == "cgroup2"
        if not v2 and "memory" not in fs[2].split(","):
            continue
        group = next((g[2] for g in groups if (g[0] == "0" and v2) or
                      (not v2 and "memory" in g[1].split(","))), None)
        if group is None:
            continue
        unescape = lambda s: re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), s)
        root, mount = Path(unescape(fields[3])), Path(unescape(fields[4]))
        try:
            relative = Path(group).relative_to(root)
        except ValueError:
            # A cgroup namespace exposes membership as / relative to the mount.
            if group != "/":
                raise ValueError("Hybrid auto: cannot locate memory cgroup")
            relative = Path(".")
        if ".." in relative.parts:
            raise ValueError("Hybrid auto: invalid cgroup membership path")
        current = mount / relative
        while True:
            limit_file = current / ("memory.max" if v2 else "memory.limit_in_bytes")
            usage_file = current / ("memory.current" if v2 else "memory.usage_in_bytes")
            if limit_file.exists():
                raw = limit_file.read_text().strip()
                if raw != "max":
                    limit = int(raw)
                    usage = int(usage_file.read_text())
                    reclaimable = 0
                    if reclaim_file_cache:
                        try:
                            stats = dict((k, int(v)) for k, v in
                                         (row.split() for row in (current / "memory.stat").read_text().splitlines()))
                            if any(v < 0 for v in stats.values()):
                                raise ValueError("negative cgroup memory counter")
                            def counter(v2_name, v1_name):
                                return stats.get(v2_name, 0) if v2 else stats.get(
                                    "total_" + v1_name, stats.get(v1_name, 0))
                            clean_file = (counter("file", "cache") - counter("shmem", "shmem") -
                                          counter("file_dirty", "dirty") - counter("file_writeback", "writeback"))
                            reclaimable = min(usage, max(0, clean_file))
                        except (OSError, ValueError):
                            pass  # Missing/incomplete counters retain the conservative default.
                    total, available = min(total, limit), min(available, max(0, limit - usage + reclaimable))
            if current == mount:
                break
            current = current.parent
    return {"total": total, "available": available, "cma": cma}


def make_room_for_pinned_kv(archive, budget):
    # CUDA can pin host KV faster than the kernel reclaims the checkpoint.
    # Keep the planner's normal runtime reserve for allocations after warmup.
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        ram = host_memory(reclaim_file_cache=False)
        if host_budget(None, ram)[0] < budget:
            with open(archive, "rb") as source:
                os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except (OSError, ValueError):
        pass  # Advice is optional on restricted proc mounts and filesystems.


@dataclass(frozen=True)
class DFlashBudget:
    weights: int
    block: int
    verify: int
    layers: int
    captures: int
    kv_width: int
    window: int
    vocab: int

    def root_bytes(self, hidden, batch, rows):
        # The external transformer, sliding KV and captured target features
        # live on rank zero. Bound both fused and unfused KV compaction.
        unit = max(256, self.window // 4) + self.block
        capacity = max(4096, 2 * self.window) + max(rows, self.block) + unit
        kv = 4 * self.layers * self.kv_width * capacity * batch
        features = 2 * rows * (hidden * (2 * self.captures + 4) + 4 * self.layers * self.kv_width)
        # Proposal and rejection sampling can retain multiple vocabulary rows.
        sampling = 24 * batch * self.block * self.vocab
        return self.weights + kv + features + sampling


@dataclass
class Geometry:
    family: str
    layers: int
    context: int
    hidden: int
    experts: int
    topk: int
    intermediate: int
    kv: list                 # bytes/token/layer before TP partitioning, including the index
    state: list              # recurrent or fixed-window state bytes/layer/request
    score_divisor: int
    activation_width: int
    default_chunk: int
    streamed_kv: list = field(default_factory=list)  # exact host-backed KV bytes/token/layer, excluding index
    dspark_block_size: int = 0  # draft forward retains the trained block when verifying fewer tokens
    attention_score_heads: int = 1  # dense GQA fallback may materialize one score matrix per query head
    kv_reallocation: list = field(default_factory=list)  # largest growing tensor bytes/token/layer
    kv_padding: list = field(default_factory=list)  # per-session capacity rounding bytes/layer
    tp_kv_heads: int = 0  # GQA KV heads available for TP sharding
    gguf_expert_bytes: dict = field(default_factory=dict)  # packed per-expert bytes by layer
    disk_prefill: dict = field(default_factory=dict)  # bounded V4.1 BF16 workspace phases (native/GGUF)
    runtime: dict = field(default_factory=dict)  # persistent V4.1 allocations, separate from request scratch
    prefill_retained_width: int = 0  # shared forward state live across attention and host-expert phases
    dflash: DFlashBudget = None
    compact_expert_savings: dict = field(default_factory=dict)
    tp_dense_shard_bytes: int = 0
    gdn_verify_row_bytes: int = 0
    qsa_budget: int = 0
    fp8_projection_savings: int = 0
    vision_config: dict = field(default_factory=dict)
    vision_bytes: int = 0
    vision_shard_bytes: int = 0
    paged_qsa: bool = False
    vocab_size: int = 0


def geometry(metadata, kv_dtype, mtp, dspark=0):
    """Model adapters expose costs, while placement and budgeting stay shared."""
    if metadata.get("general.architecture") == "deepseek41":
        metadata = gguf.deepseek_v41_config(metadata)
    arch = metadata.get("general.architecture", "")
    config = metadata.get("text_config", metadata)
    family = str(arch or config.get("model_type", ""))
    if family in ("qwen4exp", "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen3_8_flash_next", "qwen3_8_flash_next_text"):
        family = "qwen4"
        if kv_dtype in ("fp8", "float8"):
            kv_dtype = "fp8_e4m3"
        elif kv_dtype in ("nvfp4", "fp4_e2m1"):
            kv_dtype = "fp4"
    elif family in ("glm5next", "glm5-next", "glm5_next", "glm5_next_text"):
        family = "glm5"
    elif family in ("qwen3", "muse_glimmer", "muse_glimmer_text", "muse-glimmer"):
        if family in ("muse_glimmer_text", "muse-glimmer"):
            family = "muse_glimmer"
        if mtp:
            raise ValueError(f"Auto: {family} does not have embedded MTP")
    elif family in ("qwen3_5", "qwen3_5_text", "qwen35"):
        family = "qwen35"
    elif family in ("deepseek_v41", "deepseek_v41_text"):
        family = "deepseek_v41"
        kv_dtype = {"fp4_e2m1": "fp4", "bf16": "bfloat16"}.get(kv_dtype, kv_dtype)
        config = dict(config)
        for primary, alias in (("num_hidden_layers", "n_layers"), ("hidden_size", "dim"),
                               ("max_position_embeddings", "max_seq_len"), ("num_attention_heads", "n_heads"),
                               ("n_routed_experts", "num_experts"), ("moe_intermediate_size", "moe_inter_dim")):
            if primary not in config and alias in config:
                config[primary] = config[alias]
    else:
        raise ValueError("Auto supports Muse Glimmer, dense Qwen3, Qwen3.5, Qwen4, GLM-5.3 and DeepSeek-V4.1")
    if dspark and family != "deepseek_v41":
        raise ValueError("Hybrid auto supports embedded DSpark only for DeepSeek-V4.1")
    def get(hf, gg, default=None):
        value = metadata.get(arch + "." + gg, default) if arch else config.get(hf, default)
        if value is None:
            raise ValueError("Hybrid auto: missing model dimension " + (gg if arch else hf))
        return value
    layers = int(get("num_hidden_layers", "block_count"))
    if arch and family in ("glm5", "qwen4"):
        # GGUF block_count includes NextN. The native loader exposes only
        # target blocks as layers and loads the draft separately when enabled.
        layers -= int(get("num_nextn_predict_layers", "nextn_predict_layers", 0))
    hidden = int(get("hidden_size", "embedding_length"))
    context = int(get("max_position_embeddings", "context_length"))
    if family in ("qwen3", "muse_glimmer"):
        heads = int(get("num_attention_heads", "attention.head_count"))
        kv_heads = int(get("num_key_value_heads", "attention.head_count_kv", heads))
        inter = int(get("intermediate_size", "feed_forward_length"))
        if min(layers, hidden, context, heads, kv_heads, inter) <= 0 or heads % kv_heads:
            raise ValueError(f"Auto: invalid {family} dimensions")
        dim = int(get("head_dim", "attention.key_length", hidden // heads))
        unit = {"auto": 2, "float16": 2, "bfloat16": 2, "float32": 4}.get(kv_dtype)
        if family == "muse_glimmer" and kv_dtype in ("fp8", "fp8_e4m3"):
            unit = 1
        if dim <= 0 or unit is None:
            raise ValueError(f"Auto: unsupported {family} head dimension or KV precision")
        # One always-active FFN reuses the shared activation/latency budget;
        # actual tensor classification keeps all dense weights on CUDA.
        return Geometry(family, layers, context, hidden, 1, 1, inter,
                        [kv_heads * dim * 2 * unit] * layers, [0] * layers,
                        1, hidden * 8 + heads * dim * 6, 4096,
                        attention_score_heads=heads, tp_kv_heads=kv_heads if family == "muse_glimmer" else 0)
    if family == "qwen35":
        heads = int(get("num_attention_heads", "attention.head_count"))
        kv_heads = int(get("num_key_value_heads", "attention.head_count_kv", heads))
        dim = int(get("head_dim", "attention.key_length", hidden // heads))
        inter = int(get("intermediate_size", "feed_forward_length"))
        unit = {"auto": 2, "float16": 2, "bfloat16": 2, "float32": 4,
                "fp8_e4m3": 1}.get(kv_dtype)
        if min(layers, hidden, context, heads, kv_heads, dim, inter) <= 0 or heads % kv_heads or unit is None:
            raise ValueError("Auto: invalid dense Qwen3.5 dimensions or KV precision")
        kinds = config.get("layer_types")
        if not isinstance(kinds, list) or len(kinds) != layers or any(
                kind not in ("full_attention", "linear_attention") for kind in kinds):
            raise ValueError("Auto: unsupported Qwen3.5 attention layout")
        key_heads = int(get("linear_num_key_heads", "ssm.group_count", 16))
        value_heads = int(get("linear_num_value_heads", "ssm.time_step_rank", 48))
        key_dim = int(get("linear_key_head_dim", "ssm.state_size", 128))
        value_dim = int(get("linear_value_head_dim", "ssm.value_dim", 128))
        kernel = int(get("linear_conv_kernel_dim", "ssm.conv_kernel", 4))
        if min(key_heads, value_heads, key_dim, value_dim, kernel) <= 0:
            raise ValueError("Auto: invalid Qwen3.5 recurrent state")
        full_kv = kv_heads * dim * 2 * unit
        state_bytes = (value_heads * key_dim * value_dim +
                       (key_heads * key_dim + value_heads * value_dim) * kernel) * 4
        visits = [1] * layers
        recurrent = state_bytes
        if metadata.get("model_type") == "sensenova_loop":
            loop = metadata["loop_settings"]
            start, end, passes = loop["start"], loop["end"], loop["eval_count"]
            if not (0 <= start < end <= layers and passes >= 1 and 0 <= mtp <= 2):
                raise ValueError("Unsupported SenseNova Loop execution plan")
            visits[start:end] = [passes] * (end - start)
            # The loop stores Q as well as K and V in convolution state and
            # retains one recurrent snapshot for each speculative prefix.
            recurrent = (state_bytes + 4 * key_heads * key_dim * kernel) * (1 + mtp)
        kv = [count * full_kv if kind == "full_attention" else 0 for count, kind in zip(visits, kinds)]
        state = [count * recurrent if kind == "linear_attention" else 0 for count, kind in zip(visits, kinds)]
        if mtp:
            if int(config.get("mtp_num_hidden_layers", 0)) != 1:
                raise ValueError("Auto: Qwen3.5 MTP requires one embedded draft layer")
            kv.append(full_kv)
            state.append(state_bytes)
        return Geometry(family, layers, context, hidden, 1, 1, inter, kv, state,
                        1, hidden * 8 + value_heads * value_dim * 12, 1024,
                        tp_kv_heads=kv_heads)
    experts = int(get("n_routed_experts" if family != "qwen4" else "num_experts", "expert_count"))
    topk = int(get("num_experts_per_tok", "expert_used_count"))
    inter = int(get("moe_intermediate_size", "expert_feed_forward_length"))
    if min(layers, hidden, context, experts, topk, inter) <= 0:
        raise ValueError("Hybrid auto: non-positive model dimensions")
    unit = {"auto": 2, "float16": 2, "bfloat16": 2, "float32": 4, "fp8_e4m3": 1}.get(kv_dtype)
    if unit is None and not (family in ("deepseek_v41", "qwen4") and kv_dtype == "fp4"):
        raise ValueError("Hybrid auto: unsupported KV precision")
    kv, state = [0] * layers, [0] * layers
    streamed_kv = []
    dspark_block = 0
    if family == "qwen4":
        heads = int(get("num_key_value_heads", "attention.head_count_kv"))
        dim = int(get("head_dim", "attention.key_length"))
        if kv_dtype == "fp4" and dim not in (128, 256):
            raise ValueError("Qwen4 FP4 KV requires a head dimension of 128 or 256")
        kv_pair_bytes = heads * 2 * (dim // 16 * 9 if kv_dtype == "fp4" else dim * unit)
        interval = int(get("full_attention_interval", "full_attention_interval", 4))
        ratios = get("compress_ratios", "attention.compress_ratios", [0 if (i + 1) % interval else 4 for i in range(layers)])
        if arch and len(ratios) == get("", "block_count"):
            ratios = ratios[:layers]
        if not arch and "layer_types" in config:
            ratios = [0 if kind == "linear_attention" else int(config.get("indexer_compress_ratio", 4))
                      for kind in config["layer_types"]]
        if len(ratios) != layers or not any(r > 0 for r in ratios):
            raise ValueError("Hybrid auto: invalid Qwen attention layout")
        linear_dim = int(get("linear_key_head_dim", "ssm.state_size", 128))
        linear_heads = int(get("linear_num_value_heads", "ssm.time_step_rank", 48))
        linear_width = (int(metadata[arch + ".ssm.inner_size"]) if arch and arch + ".ssm.inner_size" in metadata
                        else int(config.get("linear_value_head_dim", 128)) * linear_heads)
        key_heads = int(get("linear_num_key_heads", "ssm.group_count", 16))
        kernel = int(get("linear_conv_kernel_dim", "ssm.conv_kernel", 4))
        idxdim = int(get("indexer_head_dim", "attention.indexer.key_length", 128))
        for i in range(layers):
            if ratios[i] > 0:
                kv[i] = kv_pair_bytes + math.ceil(idxdim * 4 / ratios[i])
            else:
                state[i] = linear_heads * linear_dim * (linear_width // linear_heads) * 4 + max(3 * linear_width, linear_width + 2 * key_heads * linear_dim) * kernel * 4
        if mtp:
            kv.append(kv_pair_bytes + math.ceil(idxdim * 4 / min(r for r in ratios if r > 0)))
            state.append(0)
        score_divisor = min(r for r in ratios if r > 0)
        qsa_budget = int(get("indexer_budget", "attention.indexer.top_k", 2048))
        # Qwen4 keeps exact QSA selection with host-backed KV. Other KVMem adapters
        # change attention selection and must never be enabled by this policy.
        if (kv_dtype in ("float16", "fp8_e4m3", "fp4") and dim in (128, 256) and
                all(r in (0, 4) for r in ratios) and
                int(config.get("indexer_compress_ratio", 4)) == 4 and qsa_budget > 0):
            streamed_kv = [kv_pair_bytes if n else 0 for n in kv]
        width = hidden * int(get("hc_count", "hyper_connection.count", 4)) * 8 + linear_width * 12
        chunk = 4096
    elif family == "glm5":
        # Native GLM supports this published architecture and compressed MLA.
        if os.environ.get("FASTLLM_GLM5_NEXT_EXPANDED_DSA", "0") not in ("", "0", "false", "off"):
            raise ValueError("Hybrid auto requires GLM compressed MLA")
        if arch:
            linear = [i for i, n in enumerate(get("", "attention.head_count_kv")) if n == 0 and i < layers]
        else:
            linear = config["linear_attn_config"]["kda_layers"]
        rank = int(get("kv_lora_rank", "attention.kv_lora_rank"))
        for i in range(layers):
            if i in linear:
                state[i] = 64 * 128 * 128 * 4 + 3 * 64 * 128 * 4 * 4
            else:
                kv[i] = (rank + 64 + 128 // 4) * max(2, unit)
        if mtp:
            kv.append((rank + 64 + 128 // 4) * max(2, unit))
            state.append(0)
        score_divisor, width, chunk = 4, hidden * 4 * 8 + 64 * 128 * 12, 1024
    else:
        if mtp:
            raise ValueError("Hybrid auto: DeepSeek-V4.1 uses DSpark, not MTP")
        dim, idxdim = int(get("head_dim", "")), int(get("index_head_dim", ""))
        for key in ("compress_ratios", "kv_source_layer_ids", "index_source_layer_ids"):
            if key not in config:
                raise ValueError("Auto: DeepSeek-V4.1 configuration is missing " + key)
        ratios = config["compress_ratios"]
        def row(dim, index=False):
            if kv_dtype == "fp4":
                return dim // 2 + dim // (32 if index else 16)
            if kv_dtype == "fp8_e4m3":
                return dim + dim // 32
            # Native V4.1 always emits BF16 cache rows when not packed, even
            # with an explicit float32 KV setting.
            return dim * 2
        for i in config["kv_source_layer_ids"]:
            kv[i] += math.ceil(row(dim) / max(1, ratios[i]))
        for i in config["kv_source_layer_ids"]:
            # ForwardSegments appends indexK inside the isKvSource branch.
            # Later index source layers reuse that source cache.
            if i in config["index_source_layer_ids"]:
                kv[i] += math.ceil(row(idxdim, True) / max(1, ratios[i]))
        window_row = dim + dim // 32 if kv_dtype in ("fp4", "fp8_e4m3") else dim * 2
        state = [int(config["sliding_window"]) * window_row] * layers
        score_divisor = min((r for r in ratios if r > 0), default=1)
        width = hidden * int(config.get("hc_mult", 4)) * 8 + int(config["num_attention_heads"]) * dim * 6
        chunk = 4096
        if dspark:
            drafts = int(config.get("num_nextn_predict_layers", config.get("n_mtp_layers", 0)))
            trained = int(config.get("dspark_block_size", 0))
            targets = config.get("dspark_target_layer_ids", [])
            if (not 0 < drafts <= layers or trained <= 0 or dspark < 1 or
                    int(config.get("dspark_noise_token_id", -1)) < 0 or
                    int(config.get("dspark_markov_rank", 0)) <= 0 or
                    int(config.get("dspark_n_routed_experts", 0)) <= 0 or
                    int(config.get("dspark_num_experts_per_tok", 0)) <= 0 or
                    not targets or any(not 0 <= i < layers for i in targets) or
                    any(r != 0 for r in ratios[layers:layers + drafts])):
                raise ValueError("Hybrid auto: invalid embedded DeepSeek-V4.1 DSpark configuration")
            dspark_block = max(trained, dspark)
            # Draft layers have only BF16 sliding-window state, not full-context
            # KV. Dense draft work runs on the final PP device (replicated bound
            # for TP); experts follow the final N target-layer placements.
            kv.extend([0] * drafts)
            state.extend([int(config["sliding_window"]) * dim * 2] * drafts)
            # Preserve target hidden features and reserve proposal/verify logits.
            width += hidden * (len(targets) + 1) * 2
            state[-1] += (2 * dspark_block + 1) * int(get("vocab_size", "")) * 4
    result = Geometry(family, layers, context, hidden, experts, topk, inter, kv, state,
                      score_divisor, width, chunk, streamed_kv, dspark_block)
    if family == "qwen4":
        result.tp_kv_heads = heads
        result.vision_config = metadata.get("vision_config") or {}
        result.vocab_size = int(config.get("vocab_size", 0))
        result.qsa_budget = qsa_budget
        # Match Qwen4ExpModel::SupportsPagedQsaIndex. Page alignment and
        # warmup depend on the serving options, not on the checkpoint.
        rotary = (int(metadata.get(arch + ".rope.dimension_count", dim // 4)) if arch else
                  int(dim * float(config.get("partial_rotary_factor", .25)) + 1e-5))
        result.paged_qsa = (bool(streamed_kv) and idxdim == 128 and rotary == 64 and
                            int(config.get("indexer_kv_heads", 1)) == 1)
        result.prefill_retained_width = hidden * int(get("hc_count", "hyper_connection.count", 4)) * 8
        # Qwen4ExpModel records rank-one updates and convolution/gate data.
        # Allow both deferred update slots, per linear layer and verifier row.
        update = (linear_heads * (linear_dim + 1) + linear_width) * 4
        record = (2 * key_heads * linear_dim + linear_width) * 2 + 4 * linear_heads
        result.gdn_verify_row_bytes = 2 * (update + record)
    if family == "deepseek_v41":
        result.runtime = {
            "heads": int(config["num_attention_heads"]), "head_dim": dim,
            "hc": int(config.get("hc_mult", 4)), "window": int(config["sliding_window"]),
            "index_topk": int(config.get("index_topk", 512)),
            "index_sources": list(config["index_source_layer_ids"]),
            "vocab": int(config.get("vocab_size", 0)),
            "draft_layers": len(kv) - layers,
            "draft_experts": int(config.get("dspark_n_routed_experts", 0)),
            "draft_topk": int(config.get("dspark_num_experts_per_tok", 0)),
        }
        result.kv_reallocation = [0] * len(kv)
        result.kv_padding = [0] * len(kv)
        for i in config["kv_source_layer_ids"]:
            result.kv_reallocation[i] = math.ceil(row(dim) / max(1, ratios[i]))
            result.kv_padding[i] = 256 * (row(dim) + row(idxdim, True))
        quant = metadata.get("quantization_config", {})
        canonical_gguf = config.get("gguf_architecture") == "deepseek41"
        if (canonical_gguf or (quant.get("quant_method") == "fp8" and quant.get("expert_dtype") == "fp4" and
                quant.get("weight_block_size") == [32, 32])):
            hc = int(config.get("hc_mult", 4))
            heads = int(config["num_attention_heads"])
            groups, rank = int(config.get("o_groups", 8)), int(config.get("o_lora_rank", hidden))
            # Byte counts, not FP32 element counts. ReleaseForwardPrefill frees
            # attention temporaries before WoA and MoE; hidden/features survive.
            result.disk_prefill = {
                "graph_experts": True,
                "window": int(config["sliding_window"]),
                "retained": hidden * hc * 4 + (hidden * (len(targets) + 1) * 2 if dspark else 0),
                "attention": (heads * dim * 4 + hidden * 8 +
                              int(config.get("q_lora_rank", hidden)) * 4 + dim * 8 +
                              int(config.get("index_n_heads", heads)) * idxdim * 2 +
                              max(int(config.get("index_topk", 512)),
                                  int(config.get("candidate_topk_blocks", 2048))) * 8 +
                              hc * (hc + 2) * 4),
                "woa": heads * dim * 2 + groups * rank * 2 + hidden * 4,
                "woa_weight": heads * dim * rank * 4,
                "woa_scratch": (heads * dim + groups * rank) * 4,
            }
            if canonical_gguf:
                result.disk_prefill["canonical_gguf"] = True
    return result


def expert_layer(layer, model):
    """Match DSpark's ApplyMoeDeviceMapForLayer(main_layers - drafts + stage)."""
    if model.family == "deepseek_v41" and layer >= model.layers:
        return layer - (len(model.kv) - model.layers)
    return layer


def devices(args):
    """Return execution topology; CUDA ordinals are the process-visible IDs."""
    from .util import expand_cudapp_device, _thread_tp_cuda_device_spec, _thread_tp_cuda_device_ids, _uses_thread_tp
    tp = getattr(args, "tp", "") or os.environ.get("FASTLLM_TP", "")
    if _uses_thread_tp(tp):
        spec = _thread_tp_cuda_device_spec(tp)
        # Unequal TP splits need the loader's alignment rules; do not guess.
        if not re.fullmatch(r"cuda:\d+(?:,\d+)*", spec):
            raise ValueError("Hybrid auto currently requires equal TP shares")
        return "tp", {i: 1 for i in _thread_tp_cuda_device_ids(spec)}
    spec = expand_cudapp_device(str(args.device or ""))
    try:
        mapping = ast.literal_eval(spec)
    except (ValueError, SyntaxError):
        mapping = {spec: 1}
    if not isinstance(mapping, dict):
        raise ValueError("Hybrid auto requires a CUDA device or a weighted CUDA PP map")
    result = {}
    # Match std::map ordering used by SelectDeviceFromMap.
    for name, weight in sorted(mapping.items()):
        match = re.fullmatch(r"cuda(?::(\d+))?", name)
        if not match or not isinstance(weight, int) or weight <= 0:
            raise ValueError("Hybrid auto requires CUDA-only main devices")
        device = int(match[1] or 0)
        if device in result:
            raise ValueError("Hybrid auto: duplicate CUDA device")
        result[device] = weight
    if not result:
        raise ValueError("Hybrid auto: no CUDA devices")
    return "pp", result


def draft_cache_device(mode, mapping):
    """Select the complete draft cache owner within a validated topology."""
    if mode == "tp":
        # Reversed TP currently fails native numerical comparisons, including
        # without full residency. Reject it for this explicit opt-in policy.
        if list(mapping) != sorted(mapping):
            raise ValueError("--draft-gpu-resident 1 requires ascending TP CUDA ordinals; "
                             "select physical GPU order with CUDA_VISIBLE_DEVICES and use --tp 2")
        return next(iter(mapping))
    return next(reversed(mapping))


def layer_device(layer, layers, mapping):
    cumulative, total = 0, sum(mapping.values())
    for device, weight in mapping.items():
        cumulative += weight
        if (layer + 1) * total <= cumulative * layers:
            return device
    return next(reversed(mapping))


def is_lookup_table(name):
    return ("ple_embd" in name or name == "per_layer_token_embd.weight" or "ple_embedding.weight" in name or
            "ngram_embedding" in name or ".engram.embed." in name or ".engram_embd." in name or
            "engram" in name and "embedding" in name)


def _is_routed_expert(name):
    return "_exps." in name or bool(re.search(r"\.experts\.(?:\d+\.|(?:gate|up|down|gate_up)_proj)", name))


def _shared_host_experts(args):
    return args.moe_device == "numa" or (args.moe_device == "cpu" and getattr(args, "_host_moe_shared", False))


def _validate_cached_expert(kind, dtype, family, shared_host):
    if family in ("glm5", "deepseek_v41"):
        if ((kind in ("U8", "I8") and dtype in ("auto", "nvfp4")) or
                (kind in ("F8_E4M3", "F8_E4M3FN") and dtype in ("auto", "fp8_e4m3"))):
            return
        raise ValueError("Hybrid auto: this model's NUMA CUDA cache requires GGUF, native FP8 E4M3 or packed FP4 experts")
    floating = dtype in ("float16", "bfloat16", "float32") or (
        dtype == "auto" and kind in ("F16", "BF16", "F32"))
    if floating and (dtype == "float32" or kind not in ("F16", "BF16") or not shared_host):
        raise ValueError("Hybrid auto: floating CUDA expert cache requires native FP16 or BF16 weights and a shared host backend")


def _packed_fp4_sizes(tensors, args, compact_savings=None, *, muse=False):
    """Packed payload plus runtime scales/padding, without reading weight data.

    Follow the loader's scale-name priority and recognize only validated native
    layouts. Unknown layouts and explicit precision conversions keep the existing
    conservative conversion budget in weight_costs.
    """
    by_name = {t.name: t for t in tensors}
    sizes = {}
    for weight in tensors:
        if (muse and weight.kind == "I8" and weight.name.endswith("_proj.weight") and
                weight.name.startswith(("model.layers.", "model.language_model.layers.")) and len(weight.shape) == 2):
            rows, cols = weight.shape
            scale = by_name.get(weight.name + "_scale")
            if (rows > 0 and 0 < cols <= 65536 and cols % 16 == 0 and weight.bytes == rows * cols and
                    scale and scale.kind == "BF16" and tuple(scale.shape) == (rows, 1) and scale.bytes == rows * 2):
                sizes[weight.name] = rows * (cols + 8)
                sizes[scale.name] = 0
            continue
        if (muse and weight.kind == "U8" and weight.name.endswith(".weight_packed") and
                len(weight.shape) == 2 and not weight.name.startswith("model.vision_")):
            # See FractionalQ4Source. A 256-value group keeps its 128 bytes
            # of codes, FP16 scale and FP16 offset, including in the assistant.
            rows, packed = weight.shape
            key = weight.name.removesuffix("_packed")
            fields = [by_name.get(key + suffix) for suffix in ("_scale", "_offset")]
            if (min(rows, packed) > 0 and rows % 16 == 0 and packed % 128 == 0 and
                    weight.bytes == rows * packed and key not in by_name and
                    all(t and t.kind == "F16" and tuple(t.shape) == (rows, packed // 128) and
                        t.bytes == rows * packed // 64 for t in fields)):
                sizes[weight.name] = rows * (packed // 128) * 132
                for field in fields:
                    sizes[field.name] = 0
            continue
        if weight.kind not in ("U8", "I8") or not weight.name.endswith(".weight") or len(weight.shape) < 2:
            continue
        expert = _is_routed_expert(weight.name)
        shared = "_shexp." in weight.name or ".shared_experts." in weight.name
        dtype = (args.moe_dtype or args.dtype) if expert or shared else args.dtype
        native_muse = muse and not weight.name.startswith("model.vision_")
        if not native_muse and dtype not in ("auto", "nvfp4"):
            continue
        prefix = weight.name[:-len(".weight")]
        candidates = (weight.name + "_scale_inv", weight.name + "_scale",
                      prefix + ".scale_inv", prefix + ".scale")
        scale = next((by_name[n] for n in candidates if n in by_name), None)
        if scale is None or scale.kind not in ("F8_E8M0", "U8", "F8_E4M3") or len(scale.shape) < 2:
            continue
        if (min(*weight.shape, *scale.shape) <= 0 or
                weight.bytes != math.prod(weight.shape) or scale.bytes != math.prod(scale.shape)):
            continue
        rows, columns = math.prod(weight.shape[:-1]), weight.shape[-1] * 2
        scale_rows, scale_columns = math.prod(scale.shape[:-1]), scale.shape[-1]
        if rows % scale_rows or columns % scale_columns:
            continue
        block_rows, block_columns = rows // scale_rows, columns // scale_columns
        if block_rows & (block_rows - 1) or block_columns & (block_columns - 1) or block_columns < 16:
            continue
        # Raw U8 scales are E8M0 only for the loader's exact MXFP4 shape.
        if scale.kind == "U8" and not (len(weight.shape) == len(scale.shape) == 2 and
                                       block_rows == 1 and block_columns == 32):
            continue
        if native_muse and (scale.kind != "F8_E4M3" or block_rows != 1 or block_columns != 16):
            continue
        blocks16 = (columns + 15) // 16
        if scale.kind == "F8_E4M3":
            if block_columns != 16:
                continue
            # E4M3 can use compact byte scales + an aligned row-global FP32
            # multiplier, or 4-byte block scales on CPU/older CUDA devices.
            # The same costs feed both host and GPU placement: cover both.
            compact_row = (4 + blocks16 * 9 + 3) // 4 * 4
            row_bytes = compact_row if native_muse else max(compact_row, blocks16 * 12)
            if compact_savings is not None and expert and block_rows == 1:
                compact_savings[weight.name] = rows * (row_bytes - compact_row)
        else:
            # Native block32 uses 17 bytes/32 values. Keep the 9-byte block16
            # fallback bound as CPU capabilities/overrides are not queried here.
            # It also covers scale replication when source rows share a scale.
            row_bytes = blocks16 * 9
        sizes[weight.name] = max(weight.bytes + scale.bytes, rows * row_bytes)
        sizes[scale.name] = 0  # Already included, even if the header lists it first.
    return sizes


def _deepseek_v41_weight_sizes(tensors, args):
    """Mirror native V4.1 projection precision; unknown layouts keep the bound."""
    by_name = {t.name: t for t in tensors}
    sizes = {}
    for tensor in tensors:
        name = tensor.name
        if tensor.kind.startswith("gguf:"):
            if name.startswith("vision."):
                # mmproj linears import as FP16, parameters as FP32. Quantized
                # projector variants must reserve the converted allocation.
                sizes[name] = max(tensor.bytes, math.prod(tensor.shape) * (2 if len(tensor.shape) > 1 else 4))
            elif name.endswith(".engram_gate.weight"):
                # The loader keeps the fused FP32 gate and creates a unit k.
                sizes[name] = math.prod(tensor.shape) * 8
            elif name.endswith((".ffn_gate_inp.weight", ".attn_compressor_kv.weight",
                              ".attn_compressor_gate.weight", ".engram_q.weight", ".engram_k.weight")):
                sizes[name] = math.prod(tensor.shape) * 4
            continue
        # GetTensorMap promotes these tensors even when --dtype is auto.
        fp32 = (name == "head.weight" and "head.scale" not in by_name or
                name.endswith((".ffn.gate.weight", ".confidence_head.proj.weight",
                               ".attn.compressor.wkv.weight", ".attn.compressor.wgate.weight")))
        if fp32 and tensor.kind in ("F16", "BF16", "F32", "F8_E4M3"):
            sizes[name] = max(tensor.bytes, math.prod(tensor.shape) * 4)
            continue
        if tensor.kind != "F8_E4M3" or not name.endswith(".weight") or len(tensor.shape) != 2:
            continue
        dtype = (args.moe_dtype or args.dtype) if ".shared_experts." in name else args.dtype
        if dtype != "auto":
            continue
        # Only ordinary native linears with a companion scale preserve FP8.
        ordinary = bool(re.fullmatch(
            r"(?:layers|mtp)\.\d+\.(?:attn\.(?:wq_a|wq_b|wkv|wo_b|indexer\.wq_b)|"
            r"ffn\.shared_experts\.w[123]|main_proj)\.weight", name))
        engram = (name.endswith(".engram.wkv.weight") and
                  os.environ.get("FASTLLM_DSV41_ENGRAM_WKV_FP8", "1") != "0" and
                  os.environ.get("FASTLLM_DSV41_REFERENCE_MATH", "0") in ("", "0"))
        if not (ordinary or engram):
            continue
        prefix = name[:-len(".weight")]
        if name.endswith(".attn.wkv.weight") and prefix + ".scale" not in by_name:
            continue  # Otherwise the inherited cantQuantLinear mapping applies.
        candidates = (name + "_scale_inv", name + "_scale", prefix + ".scale_inv", prefix + ".scale")
        scale = next((by_name[n] for n in candidates if n in by_name), None)
        if (scale is None or scale.kind not in ("F32", "BF16", "F8_E8M0", "U8") or
                len(scale.shape) != 2 or min(*tensor.shape, *scale.shape) <= 0 or
                any(w % s for w, s in zip(tensor.shape, scale.shape))):
            continue
        # Native scales may be expanded to FP32. Count them once with the payload.
        sizes[name] = tensor.bytes + math.prod(scale.shape) * 4
        sizes[scale.name] = 0
    return sizes


def _dense_fp8_weight_sizes(tensors, args):
    """Keep native block FP8 payloads and count expanded scales once."""
    by_name = {tensor.name: tensor for tensor in tensors}
    sizes = {}
    if args.dtype not in ("auto", "fp8_e4m3"):
        return sizes
    for tensor in tensors:
        if tensor.kind not in ("F8_E4M3", "F8_E4M3FN") or not tensor.name.endswith(".weight"):
            continue
        prefix = tensor.name[:-7]
        scale = next((by_name.get(name) for name in (
            tensor.name + "_scale_inv", prefix + ".weight_scale_inv",
            prefix + ".scale_inv", tensor.name + "_scale") if name in by_name), None)
        if (scale is None or scale.kind not in ("F32", "BF16") or
                len(scale.shape) != len(tensor.shape) or
                any(w % s for w, s in zip(tensor.shape, scale.shape))):
            continue
        sizes[tensor.name] = tensor.bytes + math.prod(scale.shape) * 4
        sizes[scale.name] = 0
    return sizes


def _qwen_fp8_projection_bytes(tensor):
    # Mirror SelectDenseProjectionFormat and the native Qwen4 text linear map.
    # Leave routers, embeddings, vision and unrecognized weights at source size.
    if (tensor.kind not in ("BF16", "F16") or len(tensor.shape) != 2 or
            min(tensor.shape) <= 0 or tensor.bytes != math.prod(tensor.shape) * 2):
        return tensor.bytes
    if tensor.name not in ("lm_head.weight", "mtp.fc_embedding.weight", "mtp.fc_hidden.weight") and not re.fullmatch(
            r"(?:model\.language_model|mtp)\.(?:hyper_connection_mixer\.input_mix_weight_(?:down|up)|"
            r"layers\.\d+\.(?:(?:attn|mlp)_hyper_connection\.(?:input_mix_weight_(?:down|up)|block_inject_weight)|"
            r"linear_attn\.(?:in_proj_(?:qkv|z|a|b)|out_proj)|self_attn\.(?:[qkvo]_proj|indexer\.index_qk_proj)|"
            r"mlp\.(?:shared_expert_gate|shared_expert\.(?:gate|up|gateup|down)_proj)|"
            r"ple\.(?:key|value)_proj))\.weight", tensor.name):
        return tensor.bytes
    rows, cols = tensor.shape
    return rows * cols + 4 * math.ceil(rows / 128) * math.ceil(cols / 128)


def _qwen_q8_rules(args):
    """Budget only explicit, exact-name Q8 overrides understood by the loader.

    General C++ regular expressions and arbitrary precision conversions remain
    unsupported by auto. This opt-in subset cannot silently quantize experts,
    lookup tables, routers, norms or visual weights.
    """
    value = getattr(args, "dtype_config", "")
    if not value:
        return {}
    try:
        text = value if value.lstrip().startswith("[") else Path(value).read_text(encoding="utf-8")
        rules = json.loads(text)
        if not isinstance(rules, list) or not rules:
            raise ValueError("expected a nonempty list")
        names = {}
        for rule in rules:
            if not isinstance(rule, dict) or set(rule) != {"key", "dtype"} or rule["dtype"].lower() != "ggml_q8_0":
                raise ValueError("only ggml_q8_0 rules are budgeted")
            key = rule["key"]
            if not isinstance(key, str):
                raise ValueError("invalid weight name")
            name = key[1:-1].replace("\\.", ".")
            if key != "^" + re.escape(name) + "$" or not re.fullmatch(r"[A-Za-z0-9_.]+", name):
                raise ValueError("use an anchored, escaped exact weight name")
            projection = re.fullmatch(
                r"(?:model\.language_model\.|mtp\.)(?:"
                r"hyper_connection_mixer\.input_mix_weight_(?:down|up)|"
                r"layers\.\d+\.(?:(?:attn|mlp)_hyper_connection\.input_mix_weight_(?:down|up)|"
                r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|"
                r"self_attn\.(?:[qkvo]_proj|indexer\.index_qk_proj)|"
                r"mlp\.shared_expert\.(?:gate|up|down)_proj))\.weight", name)
            if name != "lm_head.weight" and name not in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight") and not projection:
                raise ValueError("unsupported Qwen dense projection: " + name)
            if name in names:
                raise ValueError("duplicate weight rule: " + name)
            names[name] = rule["dtype"]
        return names
    except (OSError, ValueError, TypeError, AttributeError) as error:
        raise ValueError("Hybrid auto: unsupported dtype_config: " + str(error)) from error


def _qwen_q8_weight_sizes(tensors, model, args):
    rules = _qwen_q8_rules(args)
    if not rules:
        return {}
    if model.family != "qwen4" or args.dtype != "auto" or args.moe_dtype not in ("", "auto"):
        raise ValueError("Hybrid auto: Q8 overrides require native Qwen4 with auto source precision")
    by_name = {t.name: t for t in tensors}
    sizes = {}
    for name in rules:
        tensor = by_name.get(name)
        if (tensor is None or tensor.kind not in ("F16", "BF16", "F32") or
                len(tensor.shape) != 2 or min(tensor.shape) <= 0 or tensor.shape[1] % 32):
            raise ValueError("Hybrid auto: Q8 override requires a native floating matrix with block-aligned rows: " + name)
        # ggml Q8_0 stores 32 int8 values and one FP16 scale per block.
        sizes[name] = math.prod(tensor.shape) // 32 * 34
    return sizes


def _vision_device(args):
    return getattr(args, "vision_device", None) or os.environ.get("FASTLLM_QWEN4_VISION_DEVICE") or "auto"


def _vision_owner(args, mapping):
    device = _vision_device(args)
    return int(device[5:]) if device.startswith("cuda:") else next(iter(mapping))


def _qwen_vision_budget(args, model, mapping, resident_tp, patches):
    """Match PrepareVisionRanks. Host experts keep the encoder on the first device."""
    if not model.vision_bytes:
        return {}, {}
    owner = _vision_owner(args, mapping)
    config = model.vision_config
    ranks = len(mapping)
    heads, intermediate = int(config.get("num_heads", 0)), int(config.get("intermediate_size", 0))
    shard = (resident_tp and ranks > 1 and args.atype == "float16" and _vision_device(args) in ("auto", "cuda")
             and model.vision_shard_bytes and heads > 0 and intermediate > 0
             and heads % ranks == 0 and intermediate % ranks == 0)
    if shard:
        per_rank = math.ceil(model.vision_shard_bytes / ranks)
        weights = {d: model.vision_bytes - model.vision_shard_bytes + per_rank for d in mapping}
    else:
        ranks = 1
        weights = {owner: model.vision_bytes}
    workspace = {}
    if patches:
        from .llm import qwen4_vision_workspace_bytes
        for d in weights:
            workspace[d] = qwen4_vision_workspace_bytes(config, patches, args.atype == "float32", ranks, d == owner)
    return weights, workspace


def weight_costs(tensors, model, args):
    """Expert bytes by layer, replicated dense upper bounds and host tables."""
    expert = [0] * len(model.kv)
    dense = [0] * len(model.kv)
    common, host, largest = 0, 0, 0
    snapshot = False
    gguf_layers = {}
    gguf_storage_layers = set()
    q5_projections = {}
    shared_q5_gate = {}
    model.eager_expert_layers = set()
    model.compact_expert_savings.clear()
    model.fp8_projection_savings = 0
    model.vision_bytes = model.vision_shard_bytes = 0
    vision = _vision_device(args)
    model.tp_dense_shard_bytes = 0
    qwen_tp_weights = model.family == "qwen4"
    fp8_projections = qwen_tp_weights and getattr(args, "projection_type", None) in ("fp8", "fp8_e4m3")
    ple_scales = {t.name.removesuffix(".weight_scale") for t in tensors
                  if t.name.endswith(".ple_embedding.ngram_embedding.weight_scale") and
                  t.kind == "F32" and t.bytes == 4} if qwen_tp_weights else set()
    compact_savings = {} if qwen_tp_weights else None
    packed_sizes = _packed_fp4_sizes(tensors, args, compact_savings, muse=model.family == "muse_glimmer")
    q8_sizes = _qwen_q8_weight_sizes(tensors, model, args)
    native_sizes = (_deepseek_v41_weight_sizes(tensors, args) if model.family == "deepseek_v41" else
                    _dense_fp8_weight_sizes(tensors, args) if model.family in ("qwen35", "muse_glimmer") else {})
    auto_cache = args.moe_cuda_cache == "auto" and args.moe_device != "disk"
    shared_host = _shared_host_experts(args)
    for tensor in tensors:
        name = tensor.name
        if model.family == "muse_glimmer" and name.startswith("model.vision_"):
            # Vision weights start on the host and move on demand. Native
            # 32-column INT4/INT8 vision groups expand to FP16 during loading.
            expand = 4 if tensor.kind == "U8" else 2 if tensor.kind == "I8" else 1
            host += tensor.bytes * expand
            continue
        match = re.search(r"(?:^blk\.|(?:^|\.)layers\.)(\d+)\.", name)
        layer = int(match[1]) if match else None
        is_draft = name.startswith(("mtp.", "nextn.")) or (layer is not None and layer >= model.layers)
        if is_draft:
            if model.family == "deepseek_v41":
                stage = re.match(r"^mtp\.(\d+)\.", name)
                if not model.dspark_block_size or not stage:
                    continue
                layer = model.layers + int(stage[1])
                if layer >= len(model.kv):
                    continue  # DsparkTensorNeeded ignores stages outside the checkpoint configuration.
            elif args.mtp:
                layer = model.layers
            else:
                continue
        if layer is not None and layer >= len(dense):
            raise ValueError("Hybrid auto: tensor layer outside model")
        is_expert = _is_routed_expert(name)
        is_shared = "_shexp." in name or ".shared_experts." in name
        if (is_expert and tensor.kind.startswith("gguf:") and layer is not None and
                not (is_draft and tensor.kind == "gguf:39")):
            gguf_storage_layers.add(layer)
            if not is_draft or model.family == "qwen4":
                gguf_layers[layer] = gguf_layers.get(layer, 0) + tensor.bytes
        if is_draft and is_expert and tensor.kind == "gguf:39":
            model.eager_expert_layers.add(layer)
        # Small-row SM75 MMQ keeps two scratch buffers per captured dense
        # projection. Expert kernels own separate workspace; embeddings are
        # lookups. The PP output head belongs to the final target layer.
        if (model.runtime and tensor.kind == "gguf:13" and len(tensor.shape) == 2 and
                not is_expert and name not in ("embed.weight", "token_embd.weight") and
                (not is_shared or str(args.cuda_shared_expert).lower() not in ("", "false", "0", "off"))):
            owner = model.layers - 1 if name in ("head.weight", "output.weight") else layer
            if owner is not None:
                if is_shared and name.endswith((".w1.weight", ".w3.weight",
                                                      ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight")):
                    shared_q5_gate.setdefault(owner, []).append(tensor.shape)
                else:
                    q5_projections.setdefault(owner, []).append(tensor.shape)
        size = native_sizes.get(name, tensor.bytes)
        if is_expert and tensor.kind in ("gguf:13", "gguf:14"):
            # NUMA Q5_K/Q6_K R4 cannot currently be restored by the cache;
            # the entire cache group takes its established host snapshot.
            snapshot = True
        if not tensor.preserve_source:
            dtype = (args.moe_dtype or args.dtype) if is_expert or is_shared else args.dtype
            if auto_cache and is_expert:
                # Stacked HF experts omit the .weight suffix. Exclude auxiliary scales.
                stacked = not is_draft and name.endswith((".gate_up_proj", ".up_proj", ".gate_proj", ".down_proj"))
                if stacked or name.endswith(".weight"):
                    _validate_cached_expert(tensor.kind, dtype, model.family, shared_host)
            if dtype not in ("auto", "float16", "bfloat16", "float32", "fp8_e4m3", "nvfp4"):
                raise ValueError("Hybrid auto: unsupported HF target weight precision " + dtype)
            # Norms/scales retain source precision. Compressed FP8/NVFP4
            # sources and their scale tensors are budgeted from their headers.
            if name in q8_sizes:
                size = q8_sizes[name]
            elif name in native_sizes:
                size = native_sizes[name]
            elif name in packed_sizes:
                size = packed_sizes[name]
            elif tensor.kind in ("F16", "BF16", "F32"):
                size = max(size, math.prod(tensor.shape) * (4 if dtype == "float32" else 2))
                if fp8_projections and not is_expert and dtype == "auto":
                    model.fp8_projection_savings += max(0, size - _qwen_fp8_projection_bytes(tensor))
            elif tensor.kind in ("U8", "I8"):
                # Unknown packed layouts retain the conservative bound. Explicit
                # conversions count two unpacked values per stored byte.
                size *= 8 if dtype == "float32" else 4 if dtype in ("float16", "bfloat16") else 2
            elif tensor.kind in ("F8_E4M3", "F8_E4M3FN", "F8_E5M2", "F8_E8M0"):
                scaled_ple = (tensor.kind == "F8_E4M3" and name.endswith(".weight") and
                              name.partition(".shard_")[0] in ple_scales)
                if dtype in ("float16", "bfloat16", "float32") or (dtype == "auto" and not is_expert and not scaled_ple):
                    # Model adapters may force auxiliary FP8 projections to BF16.
                    size = max(size, math.prod(tensor.shape) * (4 if dtype == "float32" else 2))
            elif tensor.kind in ("I16", "I32", "I64", "U16", "U32", "U64", "BOOL") and not name.endswith(".weight"):
                # Auxiliary integer buffers include PLE hash multipliers and
                # vocabulary offsets; these are not quantized weight matrices.
                size = max(size, math.prod(tensor.shape) * 4)
            else:
                raise ValueError("Hybrid auto: unsupported HF storage " + tensor.kind)
        is_table = is_lookup_table(name)
        is_embedding = name in ("token_embd.weight", "embed.weight") or name.endswith("embed_tokens.weight")
        if model.family == "muse_glimmer" and name in packed_sizes and name.endswith("embed_tokens.weight_packed"):
            is_embedding = True
        if is_table:
            if args.ngram_device != "disk":
                host += size
        elif is_embedding:
            # Match ResolveGGUFImportRule: native F32/F16/BF16 and supported
            # Qwen4 packed rows stay in their source format on both devices.
            if model.family in ("qwen4", "qwen3", "muse_glimmer") and tensor.kind.startswith("gguf:"):
                native = tensor.kind in ("gguf:0", "gguf:1", "gguf:30")
                packed = model.family == "qwen4" and tensor.kind in (
                    "gguf:2", "gguf:3", "gguf:6", "gguf:8", "gguf:10", "gguf:11",
                    "gguf:12", "gguf:13", "gguf:14", "gguf:18", "gguf:20", "gguf:21", "gguf:23")
                if not native and not packed:
                    # Conservative bound for layouts without a CUDA row decoder.
                    size = math.prod(tensor.shape) * 4
            host += size
            if model.family in ("qwen3", "muse_glimmer"):
                # Cover implicit CUDA embedding and Prepare()'s output-head
                # copy for tied checkpoints, including the 0.6B model.
                common += size
                if not any(t.name in ("lm_head.weight", "lm_head.weight_packed", "output.weight") for t in tensors):
                    common += size
            elif args.cuda_embedding and not args.low_gpu_mem:
                common += size
        elif is_shared and str(args.cuda_shared_expert).lower() in ("", "false", "0", "off"):
            host += size
        elif is_expert:
            if layer is None:
                raise ValueError("Hybrid auto: cannot place expert " + name)
            if compact_savings and name in compact_savings:
                previous = model.compact_expert_savings.get(layer, 0)
                model.compact_expert_savings[layer] = previous + compact_savings[name]
            expert[layer] += size
        elif model.family == "qwen4" and name.startswith("model.visual."):
            # Text warmup leaves the tower on the host until the first media request.
            host += size
            if vision != "cpu":
                common += size
                model.vision_bytes += size
                if (name.startswith("model.visual.blocks.") and tensor.kind in ("F16", "BF16", "F32")
                        and name.endswith((".attn.qkv.weight", ".attn.proj.weight",
                                           ".mlp.linear_fc1.weight", ".mlp.linear_fc2.weight"))):
                    model.vision_shard_bytes += size
        elif model.family == "deepseek_v41" and name in ("head.weight", "head.scale", "norm.weight"):
            # PP samples on its final stage. TP retains the conservative
            # replicated bound, as it does for other decoder projections.
            dense[model.layers - 1] += size
        elif model.family == "deepseek_v41" and (
                name.startswith(("vision.", "aligner.")) or
                name in ("image_start", "image_end", "image_newline")):
            # Text-only auto loads the idle vision tower on the host; it is
            # never replicated onto every decoder pipeline stage.
            host += size
            if getattr(args, "mmproj", ""):
                common += size
        elif layer is None:
            common += size
            if (qwen_tp_weights and getattr(args, "kvmem", None) and name == "lm_head.weight" and
                    tensor.kind in ("F16", "BF16") and len(tensor.shape) == 2 and
                    512 <= tensor.shape[0] <= 1 << 24 and tensor.shape[0] % 512 == 0):
                model.tp_dense_shard_bytes += min(size, tensor.bytes)
        else:
            dense[layer] += size
            # Native Qwen4 splits these projections evenly in SplitThreadTpWeight.
            # Keep K/V (which may replicate KV heads) and unrecognized or
            # quantized layouts at their replicated upper bound.
            if (qwen_tp_weights and layer < model.layers and tensor.kind in ("BF16", "F16") and len(tensor.shape) == 2 and
                    name.endswith((".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight",
                                   ".linear_attn.out_proj.weight", ".self_attn.q_proj.weight",
                                   ".self_attn.o_proj.weight", ".mlp.shared_expert.gate_proj.weight",
                                   ".mlp.shared_expert.up_proj.weight", ".mlp.shared_expert.gateup_proj.weight",
                                   ".mlp.shared_expert.down_proj.weight"))):
                model.tp_dense_shard_bytes += min(size, tensor.bytes)
        if not is_table:
            largest = max(largest, size)
    if model.family == "deepseek_v41" and getattr(args, "mmproj", ""):
        common += 2 * GiB  # vision attention: 16 heads x 1024 queries x <=9216 keys
    if not any(expert) and model.family not in ("qwen3", "qwen35", "muse_glimmer"):
        raise ValueError("Hybrid auto: no routed experts found")
    model.gguf_expert_bytes = {layer: math.ceil(size / model.experts)
                               for layer, size in gguf_layers.items()}
    if model.runtime:
        model.runtime["expert_records"] = {
            i: math.ceil(size / (model.experts if i < model.layers else model.runtime["draft_experts"]))
            for i, size in enumerate(expert) if size}
        model.runtime["gguf_layers"] = gguf_storage_layers
        # The shared expert concatenates compatible Gate/Up matrices before
        # dispatch. Budget that fused width, including the 5..8-row MMQ case.
        for layer, shapes in shared_q5_gate.items():
            if len(shapes) == 2 and shapes[0] == shapes[1]:
                shapes = [(2 * shapes[0][0], shapes[0][1])]
            q5_projections.setdefault(layer, []).extend(shapes)
        model.runtime["q5_projections"] = q5_projections
    if model.disk_prefill.get("canonical_gguf", False):
        # Match FastllmCudaV41GGUFGroupedWorkspaceBytes, not all GGUF formats.
        supported = {"gguf:" + str(t) for t in (11, 12, 16, 17, 18, 19, 22, 29, 42)}
        model.disk_prefill["streamed_mmq"] = len(gguf_layers) == model.layers and all(
            t.kind in supported for t in tensors if _is_routed_expert(t.name) and not t.name.startswith("mtp."))
    return expert, dense, common, host, largest, snapshot


def _score_workspace(model, rows, context):
    if model.family in ("qwen35", "muse_glimmer"):
        # These models use tiled attention and do not retain a full
        # batch × heads × chunk × context score matrix.
        return 512 * MiB
    columns = math.ceil(context / model.score_divisor)
    if model.family != "deepseek_v41":
        return rows * columns * 4 * model.attention_score_heads
    # Match V41IndexScoreChunk, including overrides and the one-row lower bound.
    def env_int(name, default):
        match = re.match(r"\s*([+-]?\d+)", os.environ.get(name, ""))
        return int(match[1]) if match else default
    forced = env_int("FASTLLM_DSV41_INDEX_CHUNK", -1)
    per_row = columns * 6  # FP32 scores plus candidate/mask allowance
    if forced > 0:
        return min(rows, forced) * per_row
    budget = env_int("FASTLLM_DSV41_INDEX_SCORE_MB", 128)
    budget = (budget if budget > 0 else 128) * MiB
    return min(rows * per_row, max(budget, per_row))


def _v41_streamed_mmq(model, rows, topk):
    # Match FastllmCudaV41GGUFStreamedSupported, not the resident launcher.
    # Projection route/grid limits apply to an internal 4096/2048-route slice.
    return (model.disk_prefill.get("streamed_mmq", False) and rows > 32 and
            0 < model.hidden <= 24576 and model.hidden % 256 == 0 and
            0 < model.intermediate <= 24576 and model.intermediate % 256 == 0 and
            0 < model.experts <= 1024 and 0 < topk <= 32 and
            rows * max(model.hidden, topk) <= (1 << 31) - 1 - 255)


def _disk_v41_streamed_mmq(args, model, rows, topk):
    if args.moe_device != "disk" or not _v41_streamed_mmq(model, rows, topk):
        return False
    # Match the runtime's atoi prefix parsing, including trailing characters.
    raw = os.environ.get("FASTLLM_DISK_MOE_GPU_PREFILL_MIN_TOKENS", "32")
    prefix = re.match(r"\s*([+-]?[0-9]+)", raw)
    minimum = max(1, int(prefix[1]) if prefix else 0)
    return (os.environ.get("FT_GPU_PREFILL", "1").lower() not in ("0", "false", "off") and
            rows >= minimum)


def _workspace_bytes(args, model, rows, context, mode, resident, *, gguf_mmq=True, prefill=True,
                     qsa_ranks=0):
    topk = max(model.topk, args.moe_experts)
    scores = _score_workspace(model, rows, context)
    if qsa_ranks and 0 < model.qsa_budget < context and model.qsa_budget % model.score_divisor == 0:
        # Match QsaPrefillWorkspaceBound. Scores are tiled, but each rank
        # assembles block IDs and expanded token indices for the entire chunk.
        ratio, budget = model.score_divisor, model.qsa_budget
        scores = min(scores, max(48 * MiB, math.ceil(context / ratio) * 4))
        scores += rows * (budget // ratio + budget + ratio - 1) * 4
    dense = model.hidden * model.intermediate * 3 * 2
    # Optional dense FP16 dequant/GEMM owns a bounded 64 MiB arena. It can
    # coexist with persistent expert/MMQ scratch; never spend that reservation
    # on extra cache slots before the new path has allocated it.
    dequant = 0
    if (model.family == "qwen4" and os.environ.get("FASTLLM_QWEN38_PREFILL_DEQUANT") == "1" and
            ((prefill and rows >= 128) or os.environ.get("FASTLLM_QWEN38_PREFILL_ARENA") == "1")):
        # A dedicated eager arena stays allocated during later decode/verify.
        # It cannot be reclaimed by the general pool at a different phase peak.
        # The FP32-reduction handle has its own immutable cuBLAS workspace.
        # Include it even when the ordinary GEMM handle has already warmed.
        workspace = os.environ.get("FASTLLM_CUBLAS_GRAPH_WORKSPACE_MB", "32") or "32"
        try:
            workspace = max(0, min(256, int(workspace)))
        except ValueError:
            workspace = 32  # Conservative for a malformed native atoi value.
        dequant = (64 + workspace) * MiB
    if qsa_ranks > 1 and resident == model.layers and model.prefill_retained_width:
        # HC state is replicated. GDN heads and the expert intermediate
        # dimension are sharded. Attention and MoE reuse layer temporaries.
        retained = model.prefill_retained_width
        attention = scores + rows * math.ceil((model.activation_width - retained) / qsa_ranks) * 4
        expert = rows * topk * (model.hidden + 3 * math.ceil(model.intermediate / qsa_ranks)) * 4 + dense
        return rows * retained * 4 + max(attention, expert) + dequant
    # The eager host-expert adapter releases its complete GPU workspace at
    # return, including grouped-GGUF scratch. Qwen releases attention tensors
    # before MoE. Charge the larger phase plus shared state, not their sum.
    # Captured decode/verification buffers remain separately reserved.
    if (prefill and rows >= 32 and model.family == "qwen4" and
            model.prefill_retained_width > 0 and mode == "pp" and resident == 0 and
            args.max_batch == 1 and len(devices(args)[1]) == 1 and
            args.moe_device == "numa" and
            os.environ.get("FASTLLM_QWEN38_PREFILL_REUSE") == "1"):
        retained = rows * model.prefill_retained_width * 4
        attention = scores + rows * (model.activation_width - model.prefill_retained_width) * 4
        expert = rows * topk * (model.hidden + 3 * model.intermediate) * 4 + dense
        return retained + max(attention, expert) + dequant
    phase = model.disk_prefill
    # PP releases attention temporaries between phases even when some expert
    # layers are CUDA-resident. The resident GGUF route buffers survive those
    # releases and are charged separately below.
    resident_gguf = resident and all(layer in model.gguf_expert_bytes for layer in range(resident))
    canonical_gguf = phase.get("canonical_gguf", False)
    disk_streamed = _disk_v41_streamed_mmq(args, model, rows, topk)
    reusable = (prefill and phase and (args.moe_device == "disk" or _shared_host_experts(args)) and
                (resident == 0 or resident_gguf) and mode == "pp" and
                rows > phase["window"] and
                (args.fast_prefill or (canonical_gguf and disk_streamed)) and
                args.dtype == "auto" and args.moe_dtype in ("", "auto") and
                args.atype in ("auto", "bfloat16") and args.moe_atype in ("", "auto", "bfloat16") and
                "FASTLLM_DSV41_DUMP_DIR" not in os.environ and
                os.environ.get("FASTLLM_DSV41_REFERENCE_MATH", "0") in ("", "0"))
    # Streamed MMQ slices routes independently of the outer chunk. Unsupported
    # formats/geometries still need the conservative per-expert fallback bound.
    if canonical_gguf and (not gguf_mmq or not _v41_streamed_mmq(model, rows, topk) or
                           (args.moe_device == "disk" and not disk_streamed)):
        reusable = False
    if not reusable:
        return scores + rows * (model.activation_width + topk * (model.hidden + 3 * model.intermediate)) * 4 + dense + dequant
    # Indexer scores retain their full-context budget. WoA's FP32 fallback
    # expands one weight and at most 1024 rows (normally <=160 MiB).
    attention = rows * phase["attention"] + scores
    woa = (rows * phase["woa"] + phase["woa_weight"] +
           min(rows, 1024) * phase["woa_scratch"])
    # DiskMxfp4Prefill reuses a 256-row expert scratch, rather than allocating
    # chunk * topk intermediates. Keep upload/repack/two in-flight records and
    # a dense fallback working set separate from the persistent expert cache.
    expert = (256 * (4 * model.hidden + 6 * model.intermediate) +
              128 * MiB + dense)
    moe = rows * (10 * model.hidden + 6 * model.intermediate + 8 * (topk + 1) +
                  4 * model.experts) + expert
    resident_scratch = 0
    if resident_gguf:
        # FastllmCudaMergeMOEV41GGUFResident: BF16 gate/up/activation and
        # per-route output, Q8_1 inputs, plus the grouped MMQ workspace.
        # Larger batches use the per-expert fallback; bound its temporaries
        # too, without retaining a full FP32 top-k tensor for every phase.
        n = min(rows, 4096)
        routes = n * topk
        capacity = math.ceil((routes + model.experts * 15) / 16) * 16
        grouped = capacity * (math.ceil(max(model.hidden, model.intermediate) / 256) * 288 +
                              max(model.hidden, 2 * model.intermediate) * 4)
        grouped += (3 * model.experts + 1 + capacity // 16 + capacity + routes) * 4 + 8 * 256
        resident_scratch = (routes * (6 * model.intermediate + 2 * model.hidden) +
                            (n * model.hidden + routes * model.intermediate) * 36 // 32 + grouped)
        fallback = rows * (8 * model.hidden + 6 * model.intermediate) + dense
        resident_scratch = max(resident_scratch, fallback)
    streamed_scratch = 0
    if canonical_gguf and resident < model.layers:
        # RunPipelined's direct allocation survives attention/WoA releases.
        # Match RunPipelined's padded route bound, including worst-case skew.
        # Expert weights remain uploaded across these activation-only slices.
        capacity = min(math.ceil((rows * topk + 8 * 15) / 16) * 16,
                       2048 if disk_streamed else 4096)
        # Full-chunk input quantization and BF16 route partials still scale with
        # rows. Route lists, indices/scores and aligned per-slice descriptors do
        # too; the 16 MiB allocation quantum is not a metadata capacity limit.
        metadata = rows * topk * 16 + model.experts * 2048
        streamed_scratch = (rows * model.hidden * 296 // 256 +
                            capacity * (math.ceil(max(model.hidden, model.intermediate) / 256) * 288 +
                                        max(model.hidden, 2 * model.intermediate) * 4) +
                            rows * topk * model.hidden * 2 + metadata + 16 * MiB)
        # Raw/canonical weight rings and lookahead are accounted in transport.
        # Keep the 256 MiB dense dequant fallback independent of those rings.
        woa = max(woa, rows * phase["woa"] + 256 * MiB)
    return (rows * phase["retained"] + max(attention, woa, moe) +
            resident_scratch + streamed_scratch + 32 * MiB + dequant)


def _prefill_cache_workspace(args, model, rows, mode, mapping, resident):
    """Explicit eager tensor lifetimes implemented by the Qwen adapter.

    The cache loan itself is backend-owned. Discount only the residual/PLE
    reservation: attention scores, operator scratch, KV and graph storage
    keep their independent bounds. The cache must still fit the complete loan.
    """
    if (model.family != "qwen4" or rows < 256 or mode != "pp" or len(mapping) != 1 or
            resident != 0 or args.max_batch != 1 or args.moe_device != "numa" or
            not model.prefill_retained_width or
            os.environ.get("FASTLLM_QWEN38_PREFILL_REUSE") != "1"):
        return 0, 0
    retained = rows * model.prefill_retained_width * 4
    experts = rows * (model.prefill_retained_width // 4 +
                      max(model.topk, args.moe_experts) * (model.hidden + model.intermediate)) * 4
    return max(retained, experts) + 384 * MiB, retained


def _v41_runtime_bytes(args, model, mode, mapping, resident, context, batch, chunk, gpu=None, *, disk_experts=False):
    """Persistent decode graphs and staging coexist with eager prefill workspace.

    These are capacity bounds, not allocation predictions. In particular, sum
    graph slots instead of taking max(prefill, decode): captured addresses cannot
    be recycled by a subsequent prompt. Prefill itself is never graph-captured.
    """
    result = {name: dict.fromkeys(mapping, 0) for name in
              ("graphs", "sampling", "staging", "prefill_persistent", "host_graphs")}
    r = model.runtime
    if not r or args.atype not in ("auto", "bfloat16"):
        return result
    graphs = (_fastllm_env_flag_enabled("FASTLLM_CUDA_GRAPH") if "FASTLLM_CUDA_GRAPH" in os.environ
              else bool(getattr(args, "auto", False)))
    # These existing modes disable capture, not persistent eager workspace.
    if ("FASTLLM_DSV41_DUMP_DIR" in os.environ or
            os.environ.get("FASTLLM_DSV41_REFERENCE_MATH", "0") not in ("", "0")):
        graphs = False
    hybrid = resident < model.layers
    draft_graphs = graphs
    disk = hybrid and (disk_experts or args.moe_device == "disk")
    # Canonical GGUF and native block-32 disk experts use graph mailboxes
    # for both PP and TP. Other disk formats retain eager execution.
    disk_graphs = disk and model.disk_prefill.get("graph_experts", False)
    if disk and not disk_graphs:
        graphs = False
    host = _shared_host_experts(args)
    pure_gpu = mode == "pp" and os.environ.get("FASTLLM_DSV41_MOE_CACHE_MODE") == "gpu"
    drafts = max(0, getattr(args, "dspark", 0))
    topk = max(model.topk, args.moe_experts)
    # Graph caches retain geometric warm capacities and one transient layout.
    # Total retained rows stay O(max_batch), including non-power-of-two limits.
    warm_batches = list(dict.fromkeys([1 << i for i in range(batch.bit_length())] + [batch]))
    shapes = list(warm_batches)
    pipeline = mode == "pp" and len(mapping) > 1
    if hybrid and pipeline and drafts and not pure_gpu:
        shapes = []  # Legacy PP DSpark captures independent verifier stages.
    if drafts:
        shapes.extend(range(1, drafts + 2) if pipeline and not pure_gpu else
                      [(b * (drafts + 1)) for b in warm_batches + [batch]])
    page_bytes = 64 * 1024

    def page(n):
        return (n + page_bytes - 1) // page_bytes * page_bytes

    def disk_mailbox_bytes(rows, experts, topk):
        # Six separately aligned arrays follow the mailbox control cache lines.
        return page(rows * model.hidden * (1 + topk) * 4 + rows * topk * 12 + experts * 8 + 7 * 256)

    def small_q5_workspace(rows, owners, device):
        if not gpu or gpu[device].get("capability") != 75 or not 4 <= rows <= 8:
            return 0
        total = 0
        for layer in owners:
            for outputs, columns in r.get("q5_projections", {}).get(layer, ()):
                # Match SM75 BF16 Q5_K dispatch. MMQ packs groups of 128
                # activations into 144 bytes and reserves a 128-block guard.
                if columns >= 1280 and columns % 256 == 0 and outputs >= (5120 if rows == 4 else 4096):
                    total += page((rows * columns // 128 + 128) * 144) + page(rows * outputs * 4)
        return total

    # Canonical GGUF branches share the fixed 8-row/16-route capacity formula.
    gguf_scratch = page((8 * model.hidden + 128 * model.intermediate) // 32 * 36 +
                        128 * (2 * model.intermediate + model.hidden) * 2 + 128 * 4)
    for d in mapping:
        owners = [i for i in range(len(model.kv)) if mode == "tp" or layer_device(i, model.layers, mapping) == d]
        layers = [i for i in owners if i < model.layers]
        host_layers = [i for i in range(model.layers) if i >= resident]
        draft_layers = [i for i in range(model.layers, len(model.kv))
                        if expert_layer(i, model) >= resident]
        # MakeDecodeOverlap uses the largest record in the whole cache group,
        # including heterogeneous GGUF layers owned by another PP device.
        def record_bytes(group):
            return max((r.get("expert_records", {}).get(i, 0) for i in group), default=0)

        def upload_bytes(group, capacities):
            restore = any(i in r.get("gguf_layers", ()) for i in group)
            stride = (record_bytes(group) + 127) // 128 * 128
            return sum(page((capacity + int(restore)) * stride + capacity * 4)
                       for capacity in capacities) if stride else 0

        has_target = record_bytes(host_layers) and any(i in host_layers for i in layers)
        has_draft = record_bytes(draft_layers) and any(i in draft_layers for i in owners)
        if pure_gpu and args.moe_cuda_cache != 0:
            # RunPureV41Batch retains one bounded 8-row workspace per cache
            # group/device, independently of request count and graph capture.
            # Include the non-planar MXFP4 scratch upper bound; GGUF reuses
            # the cache's existing fixed-capacity quantization workspace.
            def pure_batch_bytes(k):
                routes = 8 * k
                return (page(8 * model.hidden * 2) + page(routes * model.intermediate * 2) +
                        page(routes * model.hidden * 4) + 2 * page(routes * 4) +
                        page(routes * model.intermediate * 4))
            if host and has_target:
                result["staging"][d] += pure_batch_bytes(topk)
                if graphs:
                    # Captured buffers cannot alias resizable eager storage.
                    # Serial layers/lengths share each (layout, capacity, topk)
                    # profile; at most eight physical capacities can coexist.
                    profiles = min(8, sum(i in host_layers for i in layers))
                    result["graphs"][d] += profiles * pure_batch_bytes(topk)
            if has_draft:
                result["staging"][d] += pure_batch_bytes(r["draft_topk"])
                if draft_graphs:
                    profiles = min(8, sum(i in draft_layers for i in owners))
                    result["graphs"][d] += profiles * pure_batch_bytes(r["draft_topk"])
        if (host and has_target) or has_draft:
            # Eager one-row, eager multi-row and full-graph mailbox rings
            # coexist. Warmup/prefill tails can retain the eight-row eager
            # buffer even when ordinary decode requests only one row.
            if host and args.moe_cuda_cache != 0 and has_target:
                eager_rows = max(8, min(32, max(batch, drafts + 1)))
                capacities = [16, min(model.experts, eager_rows * topk)]
                if not drafts:
                    capacities.append(topk)  # ordinary decode mailbox
                if graphs and not pure_gpu:
                    capacities.append(16)
                result["staging"][d] += upload_bytes(host_layers, capacities)
            if has_draft:
                capacities = [min(r["draft_experts"], min(32, model.dspark_block_size * (batch if len(mapping) == 1 else 1)) * r["draft_topk"])]
                if model.dspark_block_size == 1:
                    capacities += [16, r["draft_topk"]]
                if draft_graphs and not pure_gpu:
                    capacities.append(16)
                result["staging"][d] += upload_bytes(draft_layers, capacities)
            if chunk > r["window"]:
                # CudaMergeMoeFromCpuWorkspace keeps these BF16/FP32 tensors
                # between layers; attention releases cannot reclaim them.
                result["prefill_persistent"][d] += chunk * (12 * model.hidden + 6 * model.intermediate)
        if (hybrid and mode == "pp" and len(mapping) > 1 and not drafts and
                args.moe_cuda_cache == 0 and context > chunk and
                os.environ.get("FASTLLM_DSV41_HYBRID_PP", "0") not in ("", "0")):
            # CudaChunkedPrefillPipeline double-buffers the HC stage payload.
            result["prefill_persistent"][d] += 2 * chunk * r["hc"] * (model.hidden + 2) * 2
        for rows in shapes if graphs else ():
            result["graphs"][d] += small_q5_workspace(rows, layers, d)
            # Segmented graphs retain their workspace too, including shapes
            # outside the full-graph fast path. Keep the generic scratch bound.
            result["graphs"][d] += _workspace_bytes(args, model, rows, context, mode, resident, prefill=False)
            for i in layers:
                # Full-decode attention scores and native mailbox route output,
                # gate, quantized input. Small direct allocations have GPU page
                # granularity; six control/descriptor arrays accompany a layer.
                score = rows * r["heads"] * (r["window"] + r["index_topk"]) * 4
                route = rows * (topk * (4 * model.hidden + 2 * model.intermediate) + 2 * model.hidden)
                index = rows * context * 5 if i in r["index_sources"] else 0
                result["graphs"][d] += page(score) + page(route) + page(index) + 6 * page_bytes
                if disk_graphs and i >= resident and (mode != "tp" or
                        d == list(mapping)[i * len(mapping) // model.layers]):
                    # Pinned route payload and CPU output live for every slot;
                    # charge RAM separately instead of hiding it in GPU reserve.
                    result["host_graphs"][d] += disk_mailbox_bytes(rows, model.experts, topk)
                if not pure_gpu and i >= resident and i in r.get("gguf_layers", ()):
                    # NativeMoeMailbox::Layer owns two independent GGUF
                    # branches. Their scratch is bounded at 8 rows * 16
                    # routes even for a smaller verification slot.
                    result["graphs"][d] += 2 * (gguf_scratch + page(min(rows, 8) * topk * model.intermediate * 2))
            # FlashInfer split accumulators and selected KV are shared across
            # serial layers within a slot, never across different row counts.
            result["graphs"][d] += rows * (math.ceil(r["heads"] / 16) * 16 *
                (4 + math.ceil(r["index_topk"] / 64)) * (r["head_dim"] * 2 + 4) +
                (r["window"] + r["index_topk"]) * (r["head_dim"] * 2 + 4))
            # SM75 FP16 attention retains Q, gathered KV and 8 split
            # outputs for window and sparse layers independently. Reserve
            # both shapes; this bound also covers BF16-capable devices.
            for keys in (r["window"], r["window"] + r["index_topk"]):
                result["graphs"][d] += page(rows * ((9*r["heads"] + keys) * r["head_dim"] * 2 +
                                                       8*r["heads"]*4 + keys + 4))
            if model.layers - 1 in owners:
                result["graphs"][d] += page(rows * r["vocab"] * 4) * 3
        if drafts and model.layers - 1 in owners:
            # Match VerifierPlan::Trim: at most four peak-sized working sets,
            # each with two FP32 target-distribution buffers. This storage also
            # persists without capture, so it is separate from graph reserve.
            verifier_rows = batch * (drafts + 1)
            result["sampling"][d] += 8 * page(verifier_rows * r["vocab"] * 4)
        if draft_graphs and drafts and model.layers - 1 in owners:
            # Same bounded shape policy as target verification. Other topologies
            # retain their request-local draft graphs.
            draft_batches = warm_batches + [batch] if len(mapping) == 1 else [1] * batch
            if pure_gpu and len(mapping) > 1:
                # GPU-cache full graphs enable batched drafts on the final PP
                # device. Request-local fallback slots can remain alive too.
                draft_batches += warm_batches + [batch]
            for requests in draft_batches:
                rows = requests * model.dspark_block_size
                result["graphs"][d] += small_q5_workspace(rows, [i for i in owners if i >= model.layers], d)
                result["graphs"][d] += _workspace_bytes(args, model, rows, context, mode, resident, prefill=False)
                result["graphs"][d] += 3 * page(rows * r["vocab"] * 4)
                if len(mapping) == 1:
                    # Context graphs use verifier capacity with dynamic accepted
                    # counts: regular shape plus one transient, independent of
                    # the history of accepted prefix lengths.
                    result["graphs"][d] += 2 * page(requests * (drafts + 1) * model.hidden *
                                                       (8 + 6 * r["draft_layers"]))
                if requests > 1:
                    result["graphs"][d] += r["draft_layers"] * page(requests * r["window"] * r["head_dim"] * 2)
                for i in owners:
                    if i < model.layers or expert_layer(i, model) < resident: continue
                    routes = rows * r["draft_topk"]
                    if disk_graphs and (mode != "tp" or d == next(iter(mapping))):
                        result["host_graphs"][d] += disk_mailbox_bytes(rows, r["draft_experts"], r["draft_topk"])
                    result["graphs"][d] += page(routes * (4*model.hidden + 4*model.intermediate) + rows*model.hidden*2)
                    if not pure_gpu and i in r.get("gguf_layers", ()):
                        result["graphs"][d] += 2 * gguf_scratch
            if len(mapping) == 1:
                # Every request retains its own q through target verification,
                # independent of the shared draft slot and later shape changes.
                result["graphs"][d] += batch * page(model.dspark_block_size * r["vocab"] * 4)
            # Preserve private accepted-prefix workspaces for requests that
            # cannot use the batched context path (for example, TP/PP layouts).
            for accepted in range(1, drafts + 2):
                result["graphs"][d] += batch * page(accepted * model.hidden * (8 + 6*r["draft_layers"]))
    return result



def _standard_full_graph_bytes(args, model, mode, mapping, resident, experts, batch):
    """Additional shared-backend graph storage, beyond existing eager scratch.

    Full graphs retain private layer routing buffers plus one arithmetic
    workspace per shape/profile. Their 16-record upload ring coexists with
    eager prefill and decode rings; max(prefill, decode) cannot cover it.
    """
    result = {name: dict.fromkeys(mapping, 0) for name in ("graphs", "staging")}
    if (model.family != "qwen4" or mode != "pp" or resident >= model.layers or
            args.moe_cuda_cache == 0 or os.environ.get("FASTLLM_QWEN38_HYBRID_GRAPH") != "1" or
            ("FASTLLM_CUDA_GRAPH" in os.environ and not _fastllm_env_flag_enabled("FASTLLM_CUDA_GRAPH")) or
            (len(mapping) > 1 and os.environ.get("FASTLLM_QWEN38_OWNED_PP") != "1") or
            not _shared_host_experts(args)):
        return result
    topk = max(model.topk, args.moe_experts)
    if not 0 < topk <= 16:
        return result
    drafts = max(0, args.mtp)
    shapes = range(1, min(32, drafts + 1) + 1)
    # Ordinary decode composes each QSA remainder separately. MTP uses one
    # causal-mask variant per verifier length, including a shortened suffix.
    variants = 1 if drafts else max(1, model.score_divisor)
    page = lambda n: math.ceil(n / (64 * 1024)) * (64 * 1024)
    host_layers = [i for i in range(resident, model.layers) if experts[i]]
    stride = max((math.ceil(experts[i] / model.experts) + 256 for i in host_layers), default=0)
    stride = math.ceil(stride / 128) * 128
    for d in mapping:
        layers = [i for i in host_layers if layer_device(i, model.layers, mapping) == d]
        if not layers:
            continue
        gguf = any(i in model.gguf_expert_bytes for i in layers)
        native = any(i not in model.gguf_expert_bytes for i in layers)
        # Include a restore record for GGUF and the shared-source upload
        # scratch needed by non-contiguous native auxiliary layouts.
        result["staging"][d] = page((16 + int(gguf)) * stride + 16 * 4) + page(stride)
        for rows in shapes:
            routes = rows * topk
            private = page((3 * routes if rows > 1 else 5 * routes + 1) * 4)
            # Standard arithmetic preserves original route order; only V4.1
            # needs a separate map for its sorted eight-row compute tiles.
            result["graphs"][d] += len(layers) * batch * variants * private
            scratch = page(2 * routes * model.hidden * 4) + page(rows * model.hidden * 4)
            scratch += page(2 * routes * model.intermediate * 4)
            result["graphs"][d] += (int(gguf) + int(native)) * scratch
            if gguf:
                q8 = lambda n, width: math.ceil((n * (width // 32) * 36) / 16) * 16
                workspace = q8(rows, model.hidden) + q8(routes, model.intermediate) + routes * model.hidden * 4
                result["graphs"][d] += 2 * page(workspace)
    return result


def _qwen_paged_tp_kv(model, tokens, page, batch, speculative, shards):
    """Per-layer CUDA bytes on one attention rank, matching ReserveServingCache."""
    # Requests have private tail pages. Each rank stores a complete index
    # and two page tables per slot, even when KV heads are partitioned.
    pages = (tokens + batch * (speculative + page - 1)) // page
    rows = pages * page
    tables = rows * math.ceil(2 * batch * 4 / page)
    # Two uncompressed FP32 tails, each with three position coordinates per key.
    tails = batch * 2 * model.score_divisor * (128 + 3) * 4
    return [rows * (raw // shards + kv - raw) + tables + tails if raw else 0
            for kv, raw in zip(model.kv, model.streamed_kv)]


def _qwen_kvmem_prefix_bytes(args, batch, context, row_bytes):
    """One lane rewinds its own storage. Concurrent requests fork from host copies."""
    prefix = getattr(args, "prefix_cache", "") or os.environ.get("FASTLLM_PREFIX_CACHE", "")
    if batch <= 1 or str(prefix) in ("0", "false", "FALSE", "off", "OFF"):
        return 0
    # Match Qwen4PrefixSnapshotByteLimit, summed over the attention ranks.
    try:
        limit = max(1, int(os.environ.get("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_MB", 4096))) * MiB
    except ValueError:
        limit = 4096 * MiB
    # Prompt and output boundaries per lane, plus one incoming checkpoint
    # while replacement candidates are still live.
    record = min(limit, context * row_bytes)
    return min(limit, 2 * batch * record) + record


def plan(args, model, costs, mode, mapping, gpu, ram, *, rank=None, allow_full_gpu=False,
         kv_resident=0, explicit_kvmem=False, per_device_cache=False, implicit_embedding_bytes=0,
         hybrid_cpu_embedding=False, disk_experts=False):
    """Deterministic capacity solver. Explicit fields are never overwritten."""
    experts, dense, common, host, largest, snapshot = costs
    shared_host = _shared_host_experts(args)
    full_draft = getattr(args, "draft_gpu_resident", None) == 1
    if full_draft and (model.family != "deepseek_v41" or not model.dspark_block_size or mode not in ("pp", "tp")):
        raise ValueError("--draft-gpu-resident 1 requires DeepSeek-V4.1 DSpark on CUDA")
    draft_device = draft_cache_device(mode, mapping) if full_draft else None
    if full_draft and "disk" in str(args.moe_device):
        raise ValueError("--draft-gpu-resident 1 requires CPU/NUMA or GPU-resident experts; disk expert caches are not supported")
    context = int(args.max_context_length) if args.max_context_length > 0 else model.context
    tokens = int(args.tokens) if args.tokens > 0 else context
    if context > model.context or tokens <= 0:
        raise ValueError("Hybrid auto requires a context within the checkpoint's native window")
    context = min(context, tokens)
    batch = max(1, int(args.max_batch))
    page = args.page_size if args.page_size > 0 else 128
    streaming = bool(kv_resident)
    speculative = max(args.mtp, getattr(args, "dspark", 0), model.dflash.verify - 1 if model.dflash else 0)
    ranks = len(mapping) if mode == "tp" else 1
    kv_shards = min(ranks, model.tp_kv_heads or 1)
    paged_qsa = (model.paged_qsa and not streaming and page % model.score_divisor == 0 and
                 getattr(args, "attn_dp_size", 1) == 1 and not _fastllm_env_flag_enabled("FASTLLM_SKIP_WARMUP"))
    if not streaming:
        tokens = math.ceil(tokens / page) * page
    paged_tp_kv = (_qwen_paged_tp_kv(model, tokens, page, batch, speculative, kv_shards)
                   if paged_qsa and ranks > 1 else None)
    if streaming or paged_tp_kv is not None:
        # Each rank needs complete FP32 index keys and positions during unpaged prefill.
        index_sizes = [kv - raw for kv, raw in zip(model.kv, model.streamed_kv) if raw]
        mirror_row_bytes = ranks * sum(size * model.score_divisor + 4 for size in index_sizes)
    if streaming:
        if (model.family != "qwen4" or not model.streamed_kv or args.atype != "float16" or
                not context <= args.tokens <= context * batch or
                not 0 < kv_resident <= context or kv_resident % 4):
            raise ValueError("Hybrid auto: unsupported exact KV streaming configuration")
        # Match Qwen4's validation: include a possible draft layer even with
        # MTP off, plus provisional tokens and page alignment.
        request_capacity = (context + speculative + 4) // 4 * 4
        # Each active request owns its rounded pages, hot slots and metadata.
        logical = ((tokens + batch * (speculative + 3) + 3) // 4) * 4
        resident_total = min(logical, batch * kv_resident)
        layer_bytes = max(model.streamed_kv)
        target_bytes = sum(model.streamed_kv[:model.layers])
        head_copies = ranks // kv_shards
        kv_host_bytes = math.ceil(logical * (target_bytes + layer_bytes) * head_copies / MiB) * MiB
        page_metadata = (3 * (logical // 4) + 2 * (resident_total // 4) + 3 * batch) * 4 + 16 * batch
        # ReserveForPrefill rounds each request to 4096 rows.
        mirror_rows = (tokens + batch * (speculative + 4095)) // 4096 * 4096
        mirror_bytes = mirror_rows * mirror_row_bytes
        prefix_row_bytes = (target_bytes + layer_bytes) * head_copies + mirror_row_bytes + ranks * sum(index_sizes)
        prefix_bytes = _qwen_kvmem_prefix_bytes(args, batch, context, prefix_row_bytes)
        # Long requests can spill the FP32 index to host for every KV dtype.
        # The optional GPU allocation is checked against free VRAM at runtime.
        index_rows = logical
        if context > 32768 and all(size % 4 == 0 for size in index_sizes):
            index_rows = min(logical, batch * (32768 + speculative + 3))
            mirror_bytes += ranks * logical * sum(index_sizes)
        # Only FP16 and E4M3 can fall back to tiled staging. Budget the
        # minimum here, as full-layer staging uses spare VRAM only.
        stage_rows = request_capacity
        table_bytes = 0
        if args.kv_cache_dtype != "fp4":
            stage_rows = min(request_capacity, 131072)
            if request_capacity > stage_rows:
                table_bytes = request_capacity * 4
        stage_bytes = stage_rows * layer_bytes // kv_shards + table_bytes
    ratio = float(args.gpu_mem_ratio)
    if not 0 < ratio <= 1:
        raise ValueError("Hybrid auto: gpu_mem_ratio must be in (0, 1]")
    automatic_ratio = "gpu_mem_ratio" not in getattr(args, "_auto_explicit", ())
    hybrid_ratio = (.95 if automatic_ratio and getattr(args, "auto", False) and model.family == "deepseek_v41"
                    else ratio)
    gpu_memory_limit = _memory_limit_bytes(
        getattr(args, "auto_gpu_memory_limit", None), "auto_gpu_memory_limit"
    )
    # The library queries free memory after creating the CUDA contexts. Keep
    # additional space for graphs, allocator granularity and library handles.
    guard = 512 * MiB
    host_limit, host_memory_limit, host_memory_override = host_budget(args, ram)
    # DeepSeek's prefill path can amortize the indexed attention and MoE
    # dispatch over a larger block for every host-backed expert backend.  The
    # capacity solver still rejects 8192 when the GPU workspace cannot hold it.
    chunks = ([8192, 4096, 2048, 1024, 512, 256]
              if (model.family == "deepseek_v41" or
                  model.family == "qwen4" and os.environ.get("FASTLLM_QWEN38_PREFILL_REUSE") == "1") else
              [4096, 2048, 1024, 512, 256])
    if args.chunked_prefill_size != "auto":
        chunks = [args.chunked_prefill_size if args.chunked_prefill_size > 0 else model.default_chunk]
    chunks = list(dict.fromkeys(min(c, context) for c in chunks))
    if args.moe_device_layers == "auto":
        # Only the unified policy may choose full GPU residency.
        residents = ([model.layers] if model.family in ("qwen3", "qwen35", "muse_glimmer") else
                     range(model.layers if allow_full_gpu else model.layers - 1, -1, -1))
    else:
        host_layers = args.moe_device_layers
        if host_layers > model.layers:
            raise ValueError("Hybrid auto: moe_device_layers exceeds model depth")
        residents = [0 if host_layers < 0 else model.layers - host_layers]
    cache_auto = args.moe_cuda_cache == "auto"
    if model.dflash:
        # Qwen4 can verify DFlash2 with CUDA attention and NUMA experts.
        # Multi-stage PP cannot guarantee that all capture layers are local.
        ep = getattr(args, "ep", None) or os.environ.get("FASTLLM_EP") or 1
        execution = os.environ.get("FASTLLM_EXECUTION_MODE", "auto")
        elastic = paged_qsa and cache_auto and args.atype == "float16"
        hybrid_dflash = ((explicit_kvmem or elastic) and args.moe_device == "numa" and
                         str(ep) == "1" and execution != "gpu")
        if mode != "tp" and len(mapping) > 1:
            raise ValueError("Qwen4 DFlash2 requires one GPU or tensor parallel GPUs")
        if execution == "hybrid":
            residents = [n for n in residents if n < model.layers]
            if not hybrid_dflash or not residents:
                raise ValueError("Qwen4 DFlash2 hybrid execution requires NUMA experts and KVMem or an automatic paged cache")
        elif not hybrid_dflash:
            if model.layers not in residents or (streaming and not explicit_kvmem):
                raise ValueError("Qwen4 DFlash2 requires a fully CUDA-resident target on one GPU or tensor parallel GPUs")
            residents = [model.layers]
    # Only fully resident KVMem plans need intermediate chunk sizes.
    # Leave the search for partial and explicitly sized plans unchanged.
    standard_chunks = set(chunks)
    if explicit_kvmem and args.chunked_prefill_size == "auto" and model.layers in residents:
        chunks = sorted(standard_chunks.union(range(256, max(chunks), 256)), reverse=True)
    cpu_auto = args.moe_cpu_cache == "auto"
    selected, selected_score = None, None
    resident_shortfall = None
    gguf_mmq = all(gpu[d].get("capability", 0) >= 75 for d in mapping)
    decode_rows = batch * max(speculative + 1, model.dspark_block_size)
    patches = 0
    if getattr(args, "multimodal", False) and model.vision_bytes:
        from .util import vision_patch_limit
        patches = vision_patch_limit(args)
    # Replace the replicated weight estimate with the actual encoder placement.
    common -= model.vision_bytes
    vision_budgets = {}
    for chunk in chunks:
        if streaming:
            host_kv = kv_host_bytes + mirror_bytes + prefix_bytes
        elif paged_tp_kv is not None:
            # Prefix snapshots share serving pages. Bound only the warmup
            # mirror, including ReserveForPrefill's 8192-row growth allowance.
            host_kv = math.ceil((chunk + 8192) / 4096) * 4096 * mirror_row_bytes
        else:
            host_kv = tokens * sum(model.kv)  # request mirrors / saved prefix
        for resident in residents if chunk in standard_chunks else (model.layers,):
            # A resident TP plan processes one prompt chunk per forward even
            # when placement was automatic. Decode and KV still cover all lanes.
            qwen_resident_tp = model.family == "qwen4" and mode == "tp" and resident == model.layers
            native_mtp_tp = qwen_resident_tp and args.mtp > 0 and getattr(args, "attn_dp_size", 1) == 1
            prefill_batch = 1 if model.family == "deepseek_v41" or model.dflash or native_mtp_tp else batch
            prefill_rows = (chunk + (1 if args.mtp else 0)) * prefill_batch
            rows = max(prefill_rows, decode_rows)
            canonical_gguf = model.disk_prefill.get("canonical_gguf", False)
            # A larger automatic chunk must not leave the streamed grouped
            # MMQ path and spend its extra workspace at the expense of cache.
            # Explicit chunks and backends without this fast path retain the
            # conservative fallback budget below.
            if (args.chunked_prefill_size == "auto" and canonical_gguf and gguf_mmq and
                    (shared_host or _disk_v41_streamed_mmq(args, model, 4096, max(model.topk, args.moe_experts))) and
                    mode == "pp" and resident < model.layers and
                    not _v41_streamed_mmq(model, rows, max(model.topk, args.moe_experts)) and
                    args.fast_prefill and args.atype in ("auto", "bfloat16") and
                    args.moe_atype in ("", "auto", "bfloat16") and
                    _v41_streamed_mmq(model, 4096, max(model.topk, args.moe_experts))):
                continue
            if model.family == "deepseek_v41":
                # Prefill phase reuse must not discount a large decode or
                # speculative verification batch, even when it has >128 rows.
                workspace = max(
                    _workspace_bytes(args, model, prefill_rows, context, mode, resident, gguf_mmq=gguf_mmq),
                    _workspace_bytes(args, model, decode_rows, context, mode, resident, gguf_mmq=gguf_mmq, prefill=False))
            else:
                workspace = _workspace_bytes(args, model, rows, context, mode, resident, gguf_mmq=gguf_mmq,
                                             qsa_ranks=ranks if streaming and explicit_kvmem else 0)
            if streaming:
                workspace += stage_bytes
            # GGUF host prefill retains raw/canonical upload rings and
            # 256 MiB lookahead, independently of activation scratch.
            # These packed-weight buffers coexist with activation scratch and
            # the decode cache; generic top-k activation accounting omits them.
            record = max((size for layer, size in model.gguf_expert_bytes.items()
                          if expert_layer(layer, model) >= resident), default=0)
            # Native V4.1 streaming has 3 x 8 experts x 2 copies. Reserve
            # one additional record for decode frequency-admission DMA.
            bounded_rings = gguf_mmq and _v41_streamed_mmq(model, rows, max(model.topk, args.moe_experts))
            ring_records = (48 if canonical_gguf and bounded_rings else 96) + int(canonical_gguf)
            transport = (ring_records * (math.ceil(record / 256) * 256) + 272 * MiB
                         if model.family == "deepseek_v41" and shared_host and record else 0)
            disk_streamed = (canonical_gguf and gguf_mmq and
                             _disk_v41_streamed_mmq(args, model, rows, max(model.topk, args.moe_experts)))
            disk_staging = 0
            if disk_streamed and record:
                # Disk records are already canonical: one 3 x 8 ring, no
                # restore copy or NUMA lookahead. Pinned upload slots coexist
                # on the host; each device owns its independent bounded ring.
                disk_ring = 24 * (math.ceil(record / 256) * 256)
                # Two page-aligned matrices per expert, with direct-I/O padding.
                # Host storage also includes eight next-layer read-ahead slots.
                disk_staging = 32 * (math.ceil(record / 256) * 256 + 24 * 1024)
                transport = disk_ring + math.ceil(record / 256) * 256 + 16 * MiB
            runtime = _v41_runtime_bytes(args, model, mode, mapping, resident, context, batch, chunk, gpu,
                                         disk_experts=disk_experts)
            standard_graph = _standard_full_graph_bytes(args, model, mode, mapping, resident, experts, batch)
            for kind, devices in standard_graph.items():
                for d, size in devices.items():
                    runtime[kind][d] += size
            if qwen_resident_tp not in vision_budgets:
                weights, scratch = _qwen_vision_budget(args, model, mapping, qwen_resident_tp, patches)
                for d in weights.keys() - mapping.keys():
                    if d not in gpu:
                        raise ValueError(f"Vision device cuda:{d} is not visible")
                    required = weights[d] + scratch.get(d, 0)
                    budget = gpu_budget(gpu[d], ratio, gpu_memory_limit)
                    if required > budget:
                        raise ValueError(f"Vision device cuda:{d} needs {required / MiB:.1f} MiB, "
                                         f"budget {budget / MiB:.1f} MiB")
                vision_budgets[qwen_resident_tp] = weights, scratch
            vision_weights, vision_workspace = vision_budgets[qwen_resident_tp]
            used = {d: common + workspace + transport + guard +
                    vision_weights.get(d, 0) + vision_workspace.get(d, 0) +
                    sum(values[d] for key, values in runtime.items() if key != "host_graphs") for d in mapping}
            sampling = 0
            if explicit_kvmem and native_mtp_tp and batch > 1 and not model.dflash:
                # Only the sampling rank retains two full FP32 vocabulary planes.
                # Dynamic widths share them after the weight repack has finished.
                sampling = batch * (speculative + 1) * model.vocab_size * 2 * 4
                used[next(iter(mapping))] += sampling
            if model.dflash:
                draft_bytes = model.dflash.root_bytes(model.hidden, batch, rows)
                used[next(iter(mapping))] += draft_bytes
                # The selector can prepare an extra packed projection from the
                # shared head. Cover packed weights and their conversion layout.
                for d in mapping:
                    used[d] += math.ceil(model.dflash.vocab * model.hidden / (len(mapping) if mode == "tp" and len(mapping) == 2 else 1))
            qwen_resident_single = (model.family == "qwen4" and mode == "pp" and
                                    len(mapping) == 1 and resident == model.layers)
            if qwen_resident_single:
                # Host experts and conversion scratch still need the fallback layout.
                # Only credit the single-GPU target when its native kernels are available.
                d = next(iter(mapping))
                if gpu[d].get("compact_nvfp4_moe"):
                    used[d] -= sum(model.compact_expert_savings.values())
                if gpu[d].get("capability", 0) >= 89:
                    used[d] -= model.fp8_projection_savings
            if qwen_resident_tp:
                for d in mapping:
                    used[d] -= model.tp_dense_shard_bytes - math.ceil(model.tp_dense_shard_bytes / len(mapping))
                if all(gpu[d].get("capability") == 75 for d in mapping):
                    # Qwen4 TP repacks one layer at a time. The SM75 grouped
                    # Marlin layout uses byte block scales plus per-layer scratch.
                    # Four blocks/SM, FP32 partial sums and an int32 lock per block.
                    scratch_per_sm = 4 * (8 * 256 * 2 * 4 + 4)
                    for d in mapping:
                        used[d] -= sum(model.compact_expert_savings.values()) // len(mapping)
                        used[d] += len(model.compact_expert_savings) * (gpu[d]["sm"] * scratch_per_sm + model.experts * 24)
                        # Layer repacking finishes before the first prompt.
                        # Both phases need capacity, but their temporaries do
                        # not coexist. The Marlin scratch above stays resident.
                        repack = math.ceil(max(experts, default=0) / len(mapping))
                        if model.compact_expert_savings or explicit_kvmem:
                            temporary = workspace + (sampling if d == next(iter(mapping)) else 0)
                            used[d] += max(0, repack - temporary)
                        else:
                            used[d] += repack
            reallocation = dict.fromkeys(mapping, 0)
            logical_kv = dict.fromkeys(mapping, 0)
            capacity_kv = dict.fromkeys(mapping, 0)
            if implicit_embedding_bytes and not (hybrid_cpu_embedding and resident < model.layers):
                # Qwen PP embeds on its first stage; TP and a full-GPU MTP
                # pipeline may also need the shared table on other devices.
                targets = list(mapping) if mode == "tp" or args.mtp else [next(iter(mapping))]
                for d in targets:
                    used[d] += implicit_embedding_bytes
            host_experts = 0
            eager_host_experts = 0
            host_by_device = dict.fromkeys(mapping, 0)
            for layer in range(len(experts)):
                targets = list(mapping) if mode == "tp" else [layer_device(layer, model.layers, mapping)]
                # Dense TP replication is an upper bound, including unsharded
                # norms and attention state; expert matrices are column/row split.
                owner = expert_layer(layer, model)
                resident_bytes = experts[layer] if owner < resident else 0
                if layer >= model.layers and args.mtp and model.family == "qwen4":
                    resident_bytes = experts[layer]  # Qwen draft experts stay on CUDA
                host_experts += experts[layer] - resident_bytes
                if layer in getattr(model, "eager_expert_layers", ()):
                    eager_host_experts += experts[layer] - resident_bytes
                for d in targets:
                    host_by_device[d] += experts[layer] - resident_bytes
                    kv_bytes = (tokens + (speculative if model.dspark_block_size else 0)) * model.kv[layer]
                    logical_kv[d] += kv_bytes
                    if model.kv_reallocation:
                        # V41AppendRows grows capacity by up to 1.5x plus row
                        # rounding. Expansion allocates before freeing the old
                        # tensor: allow one extra old buffer per device.
                        logical_tokens = tokens + (speculative if model.dspark_block_size else 0)
                        kv_bytes = (kv_bytes * 3 + 1) // 2 + batch * model.kv_padding[layer]
                        reallocation[d] = max(reallocation[d],
                                              logical_tokens * model.kv_reallocation[layer])
                    if streaming and model.streamed_kv[layer]:
                        raw = model.streamed_kv[layer]
                        # TP splits KV heads. The QSA index and page tables
                        # are replicated on every rank.
                        kv_bytes = index_rows * (model.kv[layer] - raw) + resident_total * raw // kv_shards + page_metadata
                        if explicit_kvmem:
                            # Each verifier row scores every compressed block.
                            kv_bytes += logical * (speculative + 1) * 4 // model.score_divisor
                    elif paged_tp_kv is not None:
                        kv_bytes = paged_tp_kv[layer]
                    capacity_kv[d] += kv_bytes
                    dense_bytes = dense[layer]
                    if model.family in ("qwen35", "muse_glimmer") and mode == "tp" and layer < model.layers:
                        # Most dense projections are TP sharded; retain a
                        # ten-percent replicated allowance for norms and buffers.
                        dense_bytes = math.ceil(dense_bytes / len(mapping)) + math.ceil(dense_bytes / 10)
                        kv_bytes = math.ceil(kv_bytes / min(len(mapping), model.tp_kv_heads))
                    state_bytes = model.state[layer]
                    if qwen_resident_tp:
                        # Qwen4 TP splits both GDN key/value heads. Each rank
                        # retains only its local recurrent and convolution state
                        # for the request and every speculative checkpoint.
                        state_bytes = math.ceil(state_bytes / len(mapping))
                    state_budget = (speculative + 1) * state_bytes
                    if (explicit_kvmem and qwen_resident_tp and (model.dflash or native_mtp_tp) and
                            state_bytes and model.gdn_verify_row_bytes):
                        # Live state, rollback checkpoint and verifier records.
                        # Records are rank-local vectors, not full state matrices.
                        records = (speculative + 1) * model.gdn_verify_row_bytes
                        state_budget = min(state_budget, 2 * state_bytes + math.ceil(records / len(mapping)))
                    used[d] += dense_bytes + kv_bytes + batch * state_budget
                if resident_bytes:
                    allocation_overhead = 0
                    if (model.family == "deepseek_v41" and layer in model.gguf_expert_bytes and
                            not getattr(args, "cuda_slab", None)):
                        # Gate/up is merged with a separate down matrix. With
                        # slabs disabled, allow a CUDA allocation page per
                        # matrix instead of treating file bytes as device use.
                        allocation_overhead = 2 * model.experts * 2 * MiB
                    if (model.family == "qwen4" and layer >= model.layers and args.mtp and
                            layer not in model.gguf_expert_bytes and not getattr(args, "cuda_slab", None)):
                        # Native draft gate/up and down are separate BF16
                        # allocations. Bound two CUDA allocation pages/expert
                        # when the user explicitly disables weight slabs.
                        allocation_overhead = 2 * model.experts * 2 * MiB
                    expert_targets = list(mapping) if mode == "tp" else [
                        layer_device(owner, resident, mapping) if owner < model.layers else next(reversed(mapping))]
                    for d in expert_targets:
                        used[d] += math.ceil(resident_bytes / len(expert_targets)) + allocation_overhead
            cooperative_verify = mode == "pp" and len(mapping) > 1 and getattr(args, "dspark", 0) > 0
            for d in mapping:
                used[d] += reallocation[d]
                # Upload rings are created on the main device executing the
                # host-backed expert layer. DSpark's cooperative verify can
                # also stage experts on GPU-only PP stages; retain the same
                # conservative transport bound for those helper devices.
                if not host_by_device[d] and not cooperative_verify:
                    used[d] -= transport
            if host_experts == 0 and (not allow_full_gpu or (streaming and not explicit_kvmem)):
                continue
            # Preserve the allocator guard and hard byte caps. Only TP may
            # use the last 98% fallback for full expert residency.
            resident_dflash = explicit_kvmem and model.dflash and resident == model.layers
            ratios = (hybrid_ratio if host_experts else ratio,)
            if automatic_ratio and explicit_kvmem:
                if qwen_resident_tp:
                    ratios = (ratio, .95, .98)
                elif qwen_resident_single and model.dflash:
                    ratios = (ratio, .95)
            for candidate_ratio in ratios:
                gpu_limit = {d: gpu_budget(gpu[d], candidate_ratio, gpu_memory_limit) for d in mapping}
                if all(used[d] <= gpu_limit[d] for d in mapping):
                    break
            workspace_before_loan = workspace
            workspace_loan, shared_workspace = _prefill_cache_workspace(
                args, model, rows, mode, mapping, resident)
            if workspace_loan:
                # Preserve each format partition's minimum resident slots and
                # allow for record/alignment rounding. No discount for a cache
                # too small to lend the advertised workspace.
                # Qwen's MTP experts are permanently GPU-resident and never
                # form a partition in the target's borrowed cache.
                strides = {math.ceil(size / model.experts) + 256
                           for size in experts[:model.layers] if size > 0}
                minimum_cache = workspace_loan + 32 * sum(strides)
                proposed = (min(gpu_limit[d] - used[d] + shared_workspace for d in mapping)
                            if cache_auto else args.moe_cuda_cache)
                if minimum_cache <= proposed < host_experts:
                    workspace -= shared_workspace
                    for d in mapping:
                        used[d] -= shared_workspace
                else:
                    workspace_loan = shared_workspace = 0
            remaining = {d: gpu_limit[d] - used[d] for d in mapping}
            independent = per_device_cache and cache_auto and mode == "pp" and args.moe_device != "disk"
            cache = {}
            for d in mapping:
                ceiling = remaining[d] if independent else min(remaining.values())
                available_experts = host_by_device[d] if independent else host_experts
                budget = max(0, min(ceiling, available_experts)) // MiB * MiB if cache_auto else args.moe_cuda_cache
                if cache_auto and args.moe_device != "disk":
                    # The existing host cache requires at least 16 whole records.
                    record = math.ceil(max(experts[resident:model.layers], default=0) / model.experts)
                    if budget < 16 * (record + 256):
                        budget = 0
                cache[d] = budget
            draft_reserve = {}
            if full_draft:
                draft_layers = [i for i in range(model.layers, len(experts)) if experts[i]]
                draft_host = [i for i in draft_layers if expert_layer(i, model) >= resident]
                # The native draft cache registers the entire host-backed group.
                if draft_host and len(draft_host) != len(draft_layers):
                    continue
                if draft_host:
                    record = max((model.runtime.get("expert_records", {}).get(i, 0)
                                  for i in draft_host), default=0)
                    if not record:
                        raise ValueError("--draft-gpu-resident 1 requires draft expert record sizes")
                    # Match ApplyDsparkDevice: TP root, otherwise final PP device.
                    device = draft_device
                    draft_reserve[device] = sum(experts[i] for i in draft_host) + record
                    if cache[device] < draft_reserve[device]:
                        continue
            if (not full_draft and cache_auto and model.dspark_block_size and shared_host and
                    any(runtime["graphs"].values())):
                draft_host = [i for i in range(model.layers, len(experts))
                              if expert_layer(i, model) >= resident]
                draft_bytes = sum(experts[i] for i in draft_host)
                record = max((model.runtime.get("expert_records", {}).get(i, 0)
                              for i in draft_host), default=0)
                if draft_bytes and record:
                    # Preparation needs 16 records before sharing the budget;
                    # the draft cache then needs at least one complete record
                    # after its payload-proportional fraction is applied.
                    # A zero/tiny automatic cache would silently lose the
                    # requested draft graph. Try a smaller chunk instead.
                    minimum = max(16 * (record + 256),
                                  math.ceil((record + 256) * sum(experts) / draft_bytes))
                    draft_devices = mapping if mode == "tp" else {layer_device(i, model.layers, mapping) for i in draft_host}
                    if any(cache[d] < minimum for d in draft_devices):
                        continue
            if any(remaining[d] < cache[d] for d in mapping):
                if resident_dflash:
                    d = max(mapping, key=lambda d: cache[d] - remaining[d])
                    resident_shortfall = (f"CUDA:{d}", used[d] + cache[d], gpu_limit[d], chunk)
                continue
            # The scalar ceiling also enables registration; allocation uses the
            # individual budgets. Explicit caches and TP retain uniform budgets.
            cuda_cache = max(cache.values())
            if model.dflash and not streaming and host_experts and not cuda_cache:
                # An elastic expert cache needs enough space for its initial records.
                continue
            # One streamed load group, host input/output staging and tokenizer.
            staging = max(largest, max(experts, default=0))
            if (host_experts and args.moe_device != "disk" and not snapshot and
                    os.environ.get("FT_PINNED_WEIGHT", "1").lower() in ("0", "false", "off")):
                # The load window is retired before graph source staging. Reuse
                # that allowance; the existing GiB margin covers DMA/control rings.
                record = math.ceil(max(experts, default=0) / max(1, model.experts) / 256) * 256
                staging = max(staging, len(mapping) * min(16, model.experts) * record)
            # V4.1 PP projections move to CUDA during loading. Its conversion
            # scratch is retired before allocating request workspace.
            early_cuda = (model.family == "deepseek_v41" and mode == "pp" and
                          "FASTLLM_DSV41_DUMP_DIR" not in os.environ and
                          os.environ.get("FASTLLM_DSV41_REFERENCE_MATH", "0") in ("", "0"))
            host_workspace = max(staging, workspace_before_loan) if early_cuda else staging + workspace_before_loan
            host_required = (host + host_workspace + host_kv + GiB + len(mapping) * disk_staging +
                             sum(runtime["host_graphs"].values()))
            if model.dflash:
                host_required += model.dflash.weights
            if args.moe_device == "disk":
                host_required += eager_host_experts
            if args.moe_device != "disk":
                host_required += host_experts
                # Pageable NUMA experts share the same backing storage as pinned
                # experts. Only bounded transport staging is duplicated.
                if snapshot or (cuda_cache > 0 and args.moe_device == "cpu" and not shared_host):
                    host_required += host_experts
            cpu_cache = 0 if args.moe_device != "disk" else (
                max(0, min(host_experts - eager_host_experts, host_limit - host_required)) if cpu_auto else args.moe_cpu_cache)
            cpu_cache = cpu_cache // MiB * MiB if cpu_auto else cpu_cache
            if host_required + cpu_cache > host_limit:
                if resident_dflash:
                    resident_shortfall = ("host RAM", host_required + cpu_cache, host_limit, chunk)
                continue
            candidate = {"family": model.family, "mode": mode, "context_tokens": context,
                    "total_tokens": tokens, "max_batch": batch, "chunked_prefill_size": chunk,
                    "resident_layers": resident, "resident_expert_layers": sum(x > 0 for x in experts[:resident]), "moe_device_layers": model.layers - resident if resident else -1,
                    "moe_cuda_cache": cuda_cache, "moe_cpu_cache": cpu_cache,
                    "gpu_mem_ratio": candidate_ratio,
                    "gpu_estimated_bytes": {d: used[d] + cache[d] for d in mapping},
                    "gpu_budget_bytes": gpu_limit, "host_estimated_bytes": host_required + cpu_cache,
                    "host_budget_bytes": host_limit, "host_cma_bytes": ram.get("cma", 0),
                    "workspace_bytes_per_device": workspace + transport,
                    "expert_transport_bytes_per_device": transport,
                    "expert_host_staging_bytes": len(mapping) * disk_staging,
                    "auto_gpu_memory_limit": gpu_memory_limit,
                    "auto_host_memory_limit": host_memory_limit,
                    "force_ddr_limit": host_memory_override}
            if model.dflash:
                candidate["dflash"] = {"draft_tokens": speculative, "root_bytes": draft_bytes,
                                       "weight_bytes": model.dflash.weights}
            if workspace_loan:
                candidate["prefill_workspace_loan_bytes"] = workspace_loan
                candidate["prefill_workspace_shared_bytes"] = shared_workspace
                candidate["workspace_bytes_before_loan"] = workspace_before_loan
            if full_draft:
                candidate["draft_gpu_resident"] = True
                candidate["draft_gpu_reserved_bytes"] = draft_reserve
            if vision_weights:
                candidate["vision_weight_bytes_per_device"] = vision_weights
            if vision_workspace:
                candidate["vision_workspace_bytes_per_device"] = vision_workspace
            # Opt in only auto-sized host-backed caches. The backend can use
            # measured startup slack and temporarily borrow unused KV pages.
            if (cache_auto and args.moe_device in ("numa", "cpu")
                    and host_experts and cuda_cache > 0):
                candidate["moe_cuda_cache_growth_reserve"] = {
                    d: gpu[d]["free"] - gpu_limit[d] for d in mapping if cache[d] > 0}
                # Preloaded towers are already reflected in measured free memory.
                if not patches:
                    reserve = candidate["moe_cuda_cache_growth_reserve"]
                    for d in reserve:
                        reserve[d] += vision_weights.get(d, 0)
            if independent and host_experts:
                candidate["moe_cuda_cache_per_device"] = cache
            if paged_tp_kv is not None or model.family == "deepseek_v41":
                candidate["kv_capacity_bytes_per_device"] = capacity_kv
            if model.family == "deepseek_v41":
                candidate["runtime_bytes_per_device"] = runtime
                candidate["kv_logical_bytes_per_device"] = logical_kv
                candidate["kv_reallocation_bytes_per_device"] = reallocation
            if any(size for devices in standard_graph.values() for size in devices.values()):
                candidate["runtime_bytes_per_device"] = runtime
            if streaming:
                candidate["kvmem"] = {"max_tokens": context, "resident_tokens": kv_resident,
                                      "host_mib": kv_host_bytes // MiB, "prefill_tokens": chunk}
            if rank is not None:
                score = rank(candidate)
            else:
                # Prefer useful expert storage, rather than layer count:
                # uneven layers can lower the common per-card cache ceiling.
                resident_bytes = sum(experts) - host_experts
                coverage = resident_bytes + min(host_experts, sum(cache.values()))
                score = (coverage // (64 * MiB), resident_bytes, -resident)
            if selected_score is None or score > selected_score:
                selected, selected_score = candidate, score
        if selected is not None and rank is None:
            return selected
    if selected is not None:
        return selected
    if resident_shortfall:
        resource, required, budget, chunk = resident_shortfall
        if resource == "host RAM":
            hint = "reduce --tokens and --max_context_length or check --auto_host_memory_limit"
        elif budget == gpu_memory_limit:
            hint = "check --auto_gpu_memory_limit or reduce --chunked_prefill_size"
        elif not automatic_ratio and ratio < .95:
            hint = "omit --gpu_mem_ratio to let --auto try 0.95 or reduce --chunked_prefill_size"
        else:
            hint = "free GPU memory or reduce --chunked_prefill_size" + (" or --max_batch" if batch > 1 else "")
        raise ValueError(
            f"Qwen4 DFlash2 + KVMem with all experts on GPU (batch={batch}, chunk={chunk}): "
            f"{resource} needs {required / MiB:.1f} MiB, budget {budget / MiB:.1f} MiB "
            f"(short by {math.ceil((required - budget) / MiB)} MiB); {hint}")
    if model.dflash:
        if hybrid_dflash:
            raise ValueError("Qwen4 DFlash2: no target, draft and NUMA expert placement fits the GPU and host "
                             "budgets; reduce context, batch or chunk, or check explicit memory limits")
        raise ValueError("Qwen4 DFlash2: the resident target, draft and request workspace exceed the memory budget; "
                         "reduce the explicit context, batch or chunk, or add GPU capacity")
    if full_draft:
        raise ValueError("--draft-gpu-resident 1: complete draft experts and requested model settings do not fit the memory budget; "
                         "omit the flag to keep the existing policy, or adjust explicit cache/context/chunk settings")
    raise ValueError("Hybrid auto: requested context, batch, explicit caches and weights do not fit the measured memory budget; "
                     "reduce an explicit cache/resident allocation, use disk experts, or choose smaller context/chunk explicitly")


def validate_options(args, model=None, *, explicit_kvmem=False):
    _qwen_q8_rules(args)
    mode = os.environ.get("FASTLLM_EXECUTION_MODE", "auto")
    if str(args.moe_device).lower() not in ("cpu", "numa", "disk") or (
            mode not in ("auto", "hybrid") and not (model and model.dflash and mode == "gpu")):
        raise ValueError("Hybrid auto requires CUDA + --moe_device cpu/numa/disk in auto/hybrid execution mode")
    if ((args.kvmem and not explicit_kvmem) or args.kv_cache_limit not in ("", "auto") or
            args.custom or args.lora or args.rope_scaling or
            (getattr(args, "speculative_algorithm", "") not in ("", "off", "mtp", "dspark") and
             not (getattr(args, "speculative_algorithm", "") == "dflash" and model and model.dflash)) or
            (getattr(args, "speculative_algorithm", "") == "dspark" and
             (args.dspark <= 0 or (getattr(args, "speculative_draft_model_path", "") and not str(args.speculative_draft_model_path).lower().endswith(".gguf"))))):
        raise ValueError("Hybrid auto does not yet budget KVMem, custom KV limits, weight overrides, adapters or external speculative algorithms; use explicit parameters")
    if any(k.startswith("FASTLLM_MOE_CUDA_CACHE_BYTES_") for k in os.environ):
        raise ValueError("Hybrid auto cannot combine with per-device cache environment overrides; use explicit cache parameters")


def _muse_gguf_draft_sizes(tensors):
    """Mirror MuseDraftGGUFWeightRules and AppendDraft, including mixed gate/up pairs."""
    kinds = {t.name: t.kind for t in tensors}
    sizes = {}
    for t in tensors:
        count = math.prod(t.shape)
        if len(t.shape) == 1:
            sizes[t.name] = count * 4  # RMSNorm
            continue
        expand = (t.name in ("selector_predecessor.weight", "selector_successor.weight") or
                  t.name.endswith(("_conv_base", ".attn_q.weight", ".attn_k.weight", ".attn_v.weight")))
        if t.name.endswith((".ffn_gate.weight", ".ffn_up.weight")):
            other = "up" if t.name.endswith(".ffn_gate.weight") else "gate"
            expand |= kinds.get(t.name.rsplit("_", 1)[0] + "_" + other + ".weight") != t.kind
        if expand or t.kind in ("gguf:0", "gguf:1", "gguf:30"):
            sizes[t.name] = count * 2
        elif t.kind == "gguf:40":
            sizes[t.name] = t.bytes + 4 * t.shape[0]  # packed NVFP4 row multiplier
        else:
            sizes[t.name] = t.bytes
    return sizes


def _muse_gguf_draft(meta, tensors):
    # HF feature ids denote layer outputs. GGUF stores the next layer's input.
    shape = {t.name: t.shape for t in tensors}
    codebook = shape.get("selector_predecessor.weight", ())
    if (len(codebook) != 2 or shape.get("selector_successor.weight") != codebook or
            codebook[1] != meta.get("dflash.selector_rank") or meta.get("dflash.conv_kernel_size") != 2):
        raise ValueError("Invalid Muse DFlash2 GGUF selector or convolution")
    return {
        "architectures": ["DFlash2DraftModel"], "vocab_size": codebook[0],
        "hidden_size": meta.get("dflash.embedding_length"),
        "num_hidden_layers": meta.get("dflash.block_count", 0),
        "num_key_value_heads": meta.get("dflash.attention.head_count_kv", 0),
        "head_dim": meta.get("dflash.attention.key_length", 0),
        "sliding_window": meta.get("dflash.attention.sliding_window", 0),
        "dflash_config": {"block_size": meta.get("dflash.block_size", 0),
                          "target_layer_ids": [i - 1 for i in meta.get("dflash.target_layers", [])]},
    }


def model_inputs(args):
    metadata, tensors = inventory(args.path)
    if metadata.get("general.architecture") == "deepseek41":
        if "deepseek41.ple.layers" in metadata:
            # Upstream metadata replaces the four integer tensors. The native
            # loader materializes the same small host arrays for both layouts.
            for suffix, key, size, kind in (
                    ("token_map", "engram.token_map", 4, 26),
                    ("primes", "ple.head_vocab_sizes", 8, 27),
                    ("offsets", "ple.head_offsets", 8, 27),
                    ("multipliers", "ple.layer_multipliers", 8, 27)):
                count = len(metadata.get("deepseek41." + key, []))
                tensors.append(Tensor("engram_%s.weight" % suffix, (count,), count * size, "gguf:%d" % kind))
        metadata = gguf.deepseek_v41_config(metadata)
    draft = getattr(args, "speculative_draft_model_path", "")
    deepseek_draft = draft and metadata.get("gguf_architecture") == "deepseek41"
    if deepseek_draft:
        from .deepseek_v41_gguf import dspark_config, draft_tensor_name
        metadata.update(dspark_config(draft, metadata))
    kv_dtype = args.atype if args.kv_cache_dtype == "auto" and args.atype != "auto" else args.kv_cache_dtype
    model = geometry(metadata, kv_dtype, args.mtp, args.dspark)
    if draft:
        if metadata.get("general.architecture") == "qwen4exp" and metadata.get("qwen4exp.nextn_predict_layers"):
            # An external draft replaces the embedded NextN block.
            tensors = [t for t in tensors if not t.name.startswith("blk.%d." % model.layers)]
        draft_meta, draft_tensors = inventory(draft)
        if getattr(args, "speculative_algorithm", "") == "dflash":
            target_vocab = metadata.get("text_config", metadata).get("vocab_size")
            muse_gguf = metadata.get("general.architecture") in ("muse_glimmer", "muse-glimmer")
            muse_draft_gguf = muse_gguf and draft_meta.get("general.architecture") == "dflash"
            if muse_gguf:
                target_vocab = next((t.shape[0] for t in tensors if t.name == "token_embd.weight"), None)
            if muse_draft_gguf:
                draft_meta = _muse_gguf_draft(draft_meta, draft_tensors)
            if model.family not in ("qwen4", "muse_glimmer") or "DFlash2DraftModel" not in draft_meta.get("architectures", []):
                raise ValueError("--auto external DFlash2 requires a Qwen4 or Muse Glimmer target and DFlash2DraftModel draft")
            spec = draft_meta.get("dflash_config", {})
            block = int(spec.get("block_size", 0))
            verify = int(getattr(args, "speculative_num_draft_tokens", -1))
            verify = block if verify <= 0 else verify
            captures = spec.get("target_layer_ids", [])
            layers = int(draft_meta.get("num_hidden_layers", 0))
            kv_width = int(draft_meta.get("num_key_value_heads", 0)) * int(draft_meta.get("head_dim", 0))
            window = int(draft_meta.get("sliding_window") or 0)
            vocab = int(draft_meta.get("vocab_size", 0))
            if (not 2 <= verify <= block or not captures or len(captures) != layers or sorted(set(captures)) != captures or
                    captures[0] < 0 or captures[-1] + 1 >= model.layers or
                    min(layers, kv_width, window, vocab) <= 0 or
                    draft_meta.get("hidden_size") != model.hidden or
                    vocab != target_vocab or not draft_tensors):
                raise ValueError("--auto: incompatible DFlash2 dimensions, capture layers or verification block")
            # BF16/FP16 execution can expand smaller weights. The target's
            # shared embedding and vocabulary head are already in its inventory.
            packed = {}
            if muse_draft_gguf:
                packed = _muse_gguf_draft_sizes(draft_tensors)
            elif model.family == "muse_glimmer":
                packed = _packed_fp4_sizes(draft_tensors, args, muse=True)
            weights = sum(packed.get(t.name, max(t.bytes, 2 * math.prod(t.shape))) for t in draft_tensors)
            model.dflash = DFlashBudget(weights, block, verify, layers, len(captures), kv_width, window, vocab)
        else:
            if model.family == "qwen4" and draft_meta.get("general.architecture") == "qwen4exp":
                # The upstream sidecar repeats the target head and embedding. Only its draft block is loaded.
                draft_tensors = [t for t in draft_tensors if t.name.startswith("blk.")]
            tensors += [Tensor(draft_tensor_name(t.name, metadata["num_nextn_predict_layers"])
                               if deepseek_draft else t.name if t.name.startswith("mtp.") else "mtp." + t.name,
                               t.shape, t.bytes, t.kind) for t in draft_tensors]
    mmproj = getattr(args, "mmproj", "")
    if mmproj and metadata.get("gguf_architecture") == "deepseek41":
        from .deepseek_v41_gguf import vision_config
        metadata.update(vision_config(mmproj, metadata))
        _, vision_tensors = inventory(mmproj)
        tensors += [Tensor("vision." + t.name, t.shape, t.bytes, t.kind) for t in vision_tensors]
    elif mmproj and model.family == "muse_glimmer":
        # Match AppendVision. Encoded matrices become FP16, vectors and the
        # position table stay FP32. The first media request moves the tower.
        _, vision_tensors = inventory(mmproj)
        for t in vision_tensors:
            item_bytes = 4 if len(t.shape) == 1 or t.name == "v.position_embd.weight" else 2
            tensors.append(Tensor("model.vision_tower." + t.name, t.shape,
                                  math.prod(t.shape) * item_bytes, "F32" if item_bytes == 4 else "F16"))
    elif mmproj and model.family == "qwen4":
        _, vision_tensors = inventory(mmproj)
        tensors += [Tensor("model.visual." + t.name, t.shape, t.bytes, t.kind) for t in vision_tensors]
    return metadata, tensors, model


def prepare(args, metadata, tensors, model, mode, mapping, *, costs=None):
    """Validate backend capabilities and normalize budgets without mutating args."""
    from .util import _memory_size_bytes
    if args.multimodal and (model.family != "qwen4" or not model.vision_config):
        raise ValueError("--auto --multimodal requires a Qwen4 checkpoint with a vision configuration")
    planning_args = copy.copy(args)
    if args.moe_device == "cpu" and not hasattr(args, "_host_moe_shared"):
        from .env import env
        planning_args._host_moe_shared = env.use_numas
    for name in ("moe_cuda_cache", "moe_cpu_cache"):
        if getattr(planning_args, name) != "auto":
            setattr(planning_args, name, _memory_size_bytes(getattr(planning_args, name)))
    if (model.family in ("glm5", "deepseek_v41") and args.moe_device == "cpu" and
            args.moe_cuda_cache == "auto" and not planning_args._host_moe_shared):
        raise ValueError("Hybrid auto: this model's CUDA expert cache requires --moe_device numa or disk")
    if model.family == "qwen4" and mode == "tp":
        # Match Qwen4's native head partition checks before selecting TP over PP.
        config = metadata.get("text_config", metadata)
        arch = metadata.get("general.architecture")
        def heads(hf, gg, default):
            return int(metadata.get(arch + "." + gg, default) if arch else config.get(hf, default))
        ranks = len(mapping)
        kv = heads("num_key_value_heads", "attention.head_count_kv", 2)
        split = (heads("num_attention_heads", "attention.head_count", 32),
                 heads("linear_num_key_heads", "ssm.group_count", 16),
                 heads("linear_num_value_heads", "ssm.time_step_rank", 48))
        if kv <= 0 or (kv % ranks and ranks % kv) or any(n <= 0 or n % ranks for n in split):
            raise ValueError("Qwen4 TP degree is incompatible with the attention head counts")
    if model.family == "deepseek_v41" and mode == "tp" and len(mapping) > 1:
        config = metadata.get("text_config", metadata)
        heads = int(config.get("num_attention_heads", config.get("n_heads", 64)))
        groups, ranks = int(config.get("o_groups", 8)), len(mapping)
        if (heads <= 0 or groups <= 0 or heads % ranks or (heads // ranks) % 32 or
                heads % groups or (heads // ranks) % (heads // groups)):
            raise ValueError("Hybrid auto: DeepSeek attention would fall back from TP; choose an aligned TP degree or a single CUDA device")
    notes = []
    if (model.family == "qwen4" and "general.architecture" in metadata and
            args.moe_device == "disk" and args.moe_cuda_cache == "auto"):
        # The disk backend currently admits GGUF GPU records only for GLM.
        planning_args.moe_cuda_cache = 0
        notes.append("Qwen4 GGUF disk experts use the CPU cache; automatic CUDA expert cache is 0")
    if costs is None:
        costs = weight_costs(tensors, model, planning_args)
    return planning_args, costs, notes


def resolve(args, query_gpu):
    """Validate and calculate completely before modifying any CLI field."""
    if not requested(args):
        return None
    validate_options(args)
    mode, mapping = devices(args)
    metadata, tensors, model = model_inputs(args)
    planning_args, costs, notes = prepare(args, metadata, tensors, model, mode, mapping)
    gpu = {d: query_gpu(d) for d in mapping}
    if model.vision_bytes:
        owner = _vision_owner(planning_args, mapping)
        if owner not in gpu:
            gpu[owner] = query_gpu(owner)
    result = plan(planning_args, model, costs, mode, mapping, gpu, host_memory())
    if notes:
        result["notes"] = notes
    for name in AUTO_OPTIONS:
        if getattr(args, name) == "auto":
            setattr(args, name, result[name])
    # Bound native automatic KV allocation by the capacity included in the plan.
    if args.tokens <= 0:
        args.tokens = result["total_tokens"]
    if args.max_batch <= 0:
        args.max_batch = result["max_batch"]
    print("[hybrid auto] " + json.dumps(result, sort_keys=True), flush=True)
    return result
