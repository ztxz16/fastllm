"""Small, dependency-free helpers for reading GGUF model metadata.

Only requested values are materialized. This keeps model discovery cheap even
when a GGUF embeds hundreds of thousands of tokenizer tokens and BPE merges.
"""

import copy
import json
import os
import struct
from functools import lru_cache


_GGUF_UINT8 = 0
_GGUF_INT8 = 1
_GGUF_UINT16 = 2
_GGUF_INT16 = 3
_GGUF_UINT32 = 4
_GGUF_INT32 = 5
_GGUF_FLOAT32 = 6
_GGUF_BOOL = 7
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_UINT64 = 10
_GGUF_INT64 = 11
_GGUF_FLOAT64 = 12

_SCALAR_FORMATS = {
    _GGUF_UINT8: "B",
    _GGUF_INT8: "b",
    _GGUF_UINT16: "H",
    _GGUF_INT16: "h",
    _GGUF_UINT32: "I",
    _GGUF_INT32: "i",
    _GGUF_FLOAT32: "f",
    _GGUF_BOOL: "?",
    _GGUF_UINT64: "Q",
    _GGUF_INT64: "q",
    _GGUF_FLOAT64: "d",
}


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF metadata")
    return data


def _read_number(stream, fmt):
    return struct.unpack("<" + fmt, _read_exact(stream, struct.calcsize(fmt)))[0]


def _read_string(stream, materialize=True):
    length = _read_number(stream, "Q")
    if materialize:
        return _read_exact(stream, length).decode("utf-8")
    stream.seek(length, os.SEEK_CUR)
    return None


def _read_scalar(stream, value_type, materialize):
    if value_type == _GGUF_STRING:
        return _read_string(stream, materialize)
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is None:
        raise ValueError("unsupported GGUF metadata type %d" % value_type)
    size = struct.calcsize(fmt)
    if not materialize:
        stream.seek(size, os.SEEK_CUR)
        return None
    return struct.unpack("<" + fmt, _read_exact(stream, size))[0]


def _read_value(stream, value_type, materialize):
    if value_type != _GGUF_ARRAY:
        return _read_scalar(stream, value_type, materialize)
    element_type = _read_number(stream, "I")
    count = _read_number(stream, "Q")
    if element_type == _GGUF_ARRAY:
        raise ValueError("nested GGUF metadata arrays are invalid")
    if not materialize and element_type != _GGUF_STRING:
        fmt = _SCALAR_FORMATS.get(element_type)
        if fmt is None:
            raise ValueError("unsupported GGUF array type %d" % element_type)
        stream.seek(struct.calcsize(fmt) * count, os.SEEK_CUR)
        return None
    values = [] if materialize else None
    for _ in range(count):
        value = _read_scalar(stream, element_type, materialize)
        if materialize:
            values.append(value)
    return values


def _read_basalt_metadata(stream):
    # Basalt v2 has a section directory followed by independent payloads.
    magic, version, count, size = struct.unpack("<8sIIQ40x", _read_exact(stream, 64))
    if (magic != b"BASALTMF" or version != 2 or not 1 <= count <= 511 or
            size != os.fstat(stream.fileno()).st_size):
        raise ValueError("invalid Basalt v2 directory")
    meta = None
    for _ in range(count):
        name, offset, length = struct.unpack("<64sQQ48x", _read_exact(stream, 128))
        if name.split(b"\0", 1)[0] == b"meta":
            if (meta is not None or offset < 65536 or offset % (2 << 20) or
                    not 0 < length <= min(size - offset, 256 << 20)):
                raise ValueError("invalid Basalt metadata section")
            meta = offset, length
    if meta is None:
        raise ValueError("missing Basalt metadata")
    stream.seek(meta[0])
    metadata = json.loads(_read_exact(stream, meta[1]))
    if metadata.get("gguf_kv", {}).get("general.architecture") != "qwen4exp":
        raise ValueError("Basalt reader requires a Qwen4Exp text backbone")
    return metadata


def read_gguf_metadata(path, keys):
    """Return selected GGUF key/value pairs without loading tensor data."""
    wanted = set(keys)
    if not wanted:
        return {}
    result = {}
    with open(path, "rb") as stream:
        if str(path).lower().endswith(".basalt"):
            values = _read_basalt_metadata(stream)["gguf_kv"]
            return {key: values[key] for key in wanted if key in values}
        if _read_exact(stream, 4) != b"GGUF":
            raise ValueError("not a GGUF file: %s" % path)
        version = _read_number(stream, "I")
        if version not in (2, 3):
            raise ValueError("unsupported GGUF version %d" % version)
        _read_number(stream, "Q")  # tensor count
        metadata_count = _read_number(stream, "Q")
        for _ in range(metadata_count):
            key = _read_string(stream)
            value_type = _read_number(stream, "I")
            materialize = key in wanted
            value = _read_value(stream, value_type, materialize)
            if materialize:
                result[key] = value
                if wanted.issubset(result):
                    break
    return result


def read_gguf_tensor_info(path):
    """Read the tensor directory, skipping metadata values and tensor data."""
    tensors = {}
    with open(path, "rb") as stream:
        if _read_exact(stream, 4) != b"GGUF":
            raise ValueError("not a GGUF file: %s" % path)
        version = _read_number(stream, "I")
        if version not in (2, 3):
            raise ValueError("unsupported GGUF version %d" % version)
        tensor_count = _read_number(stream, "Q")
        metadata_count = _read_number(stream, "Q")
        for _ in range(metadata_count):
            _read_string(stream, materialize=False)
            _read_value(stream, _read_number(stream, "I"), materialize=False)
        for _ in range(tensor_count):
            name = _read_string(stream)
            dimensions = _read_number(stream, "I")
            if not 1 <= dimensions <= 4:
                raise ValueError("invalid GGUF tensor dimensions")
            shape = tuple(reversed([_read_number(stream, "Q") for _ in range(dimensions)]))
            kind = _read_number(stream, "I")
            _read_number(stream, "Q")  # offset
            if name in tensors:
                raise ValueError("duplicate GGUF tensor: " + name)
            tensors[name] = (shape, kind)
    return tensors


def read_gguf_tensor_names(path):
    return set(read_gguf_tensor_info(path))


_ARCHITECTURE_CONFIGS = {
    "inkling2_loop": ("inkling2_loop", "Inkling2LoopForConditionalGeneration"),
    "llama": ("llama", "LlamaForCausalLM"),
    "qwen2": ("qwen2", "Qwen2ForCausalLM"),
    "qwen3": ("qwen3", "Qwen3ForCausalLM"),
    "qwen3moe": ("qwen3_moe", "Qwen3MoeForCausalLM"),
    "qwen3_moe": ("qwen3_moe", "Qwen3MoeForCausalLM"),
    "qwen35": ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
    "qwen3_5": ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
    "qwen35moe": ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
    "qwen3_5_moe": ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
    "qwen4exp": ("qwen4_exp", "Qwen4ExpForCausalLM"),
    "muse-glimmer": ("muse_glimmer", "MuseGlimmerForConditionalGeneration"),
    "muse_glimmer": ("muse_glimmer", "MuseGlimmerForConditionalGeneration"),
    "deepseek41": ("deepseek_v41", "DeepseekV41ForCausalLM"),
    "deepseek2": ("deepseek_v2", "DeepseekV2ForCausalLM"),
    "deepseek_v2": ("deepseek_v2", "DeepseekV2ForCausalLM"),
    "deepseek_v3": ("deepseek_v3", "DeepseekV3ForCausalLM"),
    "glm-dsa": ("glm_moe_dsa", "GlmMoeDsaForCausalLM"),
    "glm_moe_dsa": ("glm_moe_dsa", "GlmMoeDsaForCausalLM"),
    "glm5next": ("glm5_next", "Glm5NextForConditionalGeneration"),
    "glm5-next": ("glm5_next", "Glm5NextForConditionalGeneration"),
    "minimax_m2": ("minimax_m2", "MiniMaxM2ForCausalLM"),
}


_V41_GGUF_ALIASES = {
    "num_hidden_layers": "block_count", "hidden_size": "embedding_length",
    "max_position_embeddings": "context_length", "num_attention_heads": "attention.head_count",
    "num_key_value_heads": "attention.head_count_kv", "head_dim": "attention.key_length",
    "qk_rope_head_dim": "rope.dimension_count", "q_lora_rank": "attention.q_lora_rank",
    "o_lora_rank": "attention.output_lora_rank", "o_groups": "attention.output_group_count",
    "rms_norm_eps": "attention.layer_norm_rms_epsilon", "rope_theta": "rope.freq_base",
    "n_routed_experts": "expert_count", "num_experts_per_tok": "expert_used_count",
    "moe_intermediate_size": "expert_feed_forward_length", "n_shared_experts": "expert_shared_count",
    "scoring_func": "expert_scoring_func", "routed_scaling_factor": "expert_weights_scale",
    "norm_topk_prob": "expert_weights_norm", "sliding_window": "attention.sliding_window",
    "compress_ratios": "attention.compress_ratios", "compress_rope_theta": "attention.compress_rope_freq_base",
    "index_n_heads": "attention.indexer.head_count", "index_head_dim": "attention.indexer.key_length",
    "index_topk": "attention.indexer.top_k", "candidate_block_size": "attention.candidate_block_size",
    "candidate_topk_blocks": "attention.candidate_topk_blocks",
    "candidate_source_layer_id": "attention.candidate_source_layer_id",
    "hc_mult": "hyper_connection.count", "hc_sinkhorn_iters": "hyper_connection.sinkhorn_iterations",
    "hc_eps": "hyper_connection.epsilon", "engram_layer_ids": "engram.layer_ids",
    "engram_num_embeddings": "engram.num_embeddings",
}
for _key in ("kv_source_layer_ids", "index_source_layer_ids", "engram_head_dim", "engram_n_heads",
             "engram_max_ngram_size", "engram_vocab_size", "engram_compressed_vocab_size", "engram_pad_token_id"):
    _V41_GGUF_ALIASES[_key] = _key

_V41_UPSTREAM_ALIASES = {
    "kv_source_layer_ids": "attention.kv_source_layers",
    "index_source_layer_ids": "attention.indexer.source_layers",
    "candidate_source_layer_id": "attention.indexer.candidate_source_layer",
    "candidate_topk_blocks": "attention.indexer.candidate_top_k_blocks",
    "candidate_block_size": "attention.indexer.candidate_block_size",
    "engram_layer_ids": "ple.layers", "engram_max_ngram_size": "ple.ngram_size",
    "engram_n_heads": "ple.heads_per_ngram", "engram_head_dim": "embedding_length_per_layer_input",
    "engram_pad_token_id": "engram.pad_token_id",
}


def deepseek_v41_config(metadata):
    """Shared discovery/planning translation; absent draft weights stay disabled."""
    config = {key: metadata["deepseek41." + source] for key, source in _V41_GGUF_ALIASES.items()
              if "deepseek41." + source in metadata}
    for key, source in _V41_UPSTREAM_ALIASES.items():
        if "deepseek41." + source in metadata:
            value = metadata["deepseek41." + source]
            if key in config and config[key] != value:
                raise ValueError("DeepSeek V4.1 GGUF has conflicting metadata for " + key)
            config[key] = value
    if "deepseek41.ple.layers" in metadata:
        layers = config["engram_layer_ids"]
        ngram = config.get("engram_max_ngram_size", 0)
        heads = config.get("engram_n_heads", 0)
        if (ngram <= 1 or heads <= 0 or not layers or
                any(not isinstance(v, int) or not 0 <= v < config.get("num_hidden_layers", 0) for v in layers) or
                any(a >= b for a, b in zip(layers, layers[1:]))):
            raise ValueError("DeepSeek V4.1 GGUF has invalid PLE dimensions or layer ids")
        cols = (ngram - 1) * heads
        sizes = metadata.get("deepseek41.ple.head_vocab_sizes", [])
        offsets = metadata.get("deepseek41.ple.head_offsets", [])
        multipliers = metadata.get("deepseek41.ple.layer_multipliers", [])
        if (len(sizes) != len(layers) * cols or
                len(offsets) != len(sizes) or
                len(multipliers) != len(layers) * ngram):
            raise ValueError("DeepSeek V4.1 GGUF has an incomplete PLE layout")
        total = 0
        for size, offset in zip(sizes, offsets):
            if not isinstance(size, int) or not 0 < size <= 2**31 - 1 or offset != total:
                raise ValueError("DeepSeek V4.1 GGUF has invalid PLE head ranges")
            total += size
        if any(not isinstance(v, int) or v <= 0 or v % 2 == 0 or v >= 2**63 for v in multipliers):
            raise ValueError("DeepSeek V4.1 GGUF has invalid Engram hash multipliers")
        config["engram_num_embeddings"] = [sum(sizes[i:i + cols]) for i in range(0, len(sizes), cols)]
        if any(rows > 2**31 - 1 for rows in config["engram_num_embeddings"]):
            raise ValueError("DeepSeek V4.1 GGUF Engram layer exceeds supported row count")
        token_map = metadata.get("deepseek41.engram.token_map", [])
        if not token_map or any(not isinstance(v, int) or not 0 <= v < 2**31 - 1 for v in token_map):
            raise ValueError("DeepSeek V4.1 GGUF has an invalid Engram token map")
        config["engram_compressed_vocab_size"] = max(token_map) + 1
        if not 0 <= config.get("engram_pad_token_id", -1) < len(token_map):
            raise ValueError("DeepSeek V4.1 GGUF has an invalid Engram pad token")
        if metadata.get("deepseek41.expert_gating_func") != 4:
            raise ValueError("DeepSeek V4.1 GGUF requires sqrtsoftplus expert gating")
        config["scoring_func"] = "sqrtsoftplus"
    config.update(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"],
                  gguf_architecture="deepseek41", num_nextn_predict_layers=0)
    config["rope_scaling"] = {target: metadata["deepseek41.rope.scaling." + source]
        for target, source in (("rope_type", "type"), ("factor", "factor"),
                               ("original_max_position_embeddings", "original_context_length"),
                               ("beta_fast", "yarn_beta_fast"), ("beta_slow", "yarn_beta_slow"))
        if "deepseek41.rope.scaling." + source in metadata}
    return config


@lru_cache(maxsize=8)
def _get_gguf_model_config_cached(path, _file_size, _mtime_ns):
    """Build and cache the small HF-shaped config used by Python startup."""
    sampling_keys = {
        "general.sampling.top_k": "top_k",
        "general.sampling.top_p": "top_p",
        "general.sampling.temp": "temperature",
        "general.sampling.penalty_repeat": "repetition_penalty",
    }
    metadata = read_gguf_metadata(
        path, {"general.architecture", "tokenizer.ggml.pre", *sampling_keys})
    gguf_arch = str(metadata.get("general.architecture", ""))
    if not gguf_arch:
        raise ValueError("GGUF has no general.architecture metadata: %s" % path)
    model_type, architecture = _ARCHITECTURE_CONFIGS.get(
        gguf_arch, (gguf_arch.replace("-", "_"), ""))
    config = {
        "model_type": model_type,
        "gguf_architecture": gguf_arch,
    }
    if architecture:
        config["architectures"] = [architecture]
    if gguf_arch == "qwen4exp" and "tokenizer.ggml.pre" in metadata:
        config["gguf_tokenizer_pre"] = metadata["tokenizer.ggml.pre"]
    if gguf_arch == "deepseek41":
        keys = {"deepseek41." + value for value in _V41_GGUF_ALIASES.values()}
        keys.update("deepseek41." + value for value in _V41_UPSTREAM_ALIASES.values())
        keys.update("deepseek41." + value for value in (
            "ple.head_vocab_sizes", "ple.head_offsets", "ple.layer_multipliers",
            "engram.token_map", "expert_gating_func"))
        keys.update("deepseek41.rope.scaling." + name for name in
                    ("type", "factor", "original_context_length", "yarn_beta_fast", "yarn_beta_slow"))
        config.update(deepseek_v41_config(read_gguf_metadata(path, keys)))
        tokens = read_gguf_metadata(path, {"tokenizer.ggml.tokens"}).get("tokenizer.ggml.tokens", [])
        if tokens:
            config["vocab_size"] = len(tokens)
            if "<｜deepseek_image｜>" in tokens:
                config["image_token_id"] = tokens.index("<｜deepseek_image｜>")
    generation_config = {
        target: metadata[source]
        for source, target in sampling_keys.items()
        if source in metadata
    }
    if generation_config:
        config["_fastllm_generation_config"] = generation_config
    return config


def get_gguf_model_config(path):
    """Read model discovery data, invalidating the cache if the file changes."""
    path = os.path.realpath(path)
    file_stat = os.stat(path)
    return copy.deepcopy(_get_gguf_model_config_cached(
        path, file_stat.st_size, file_stat.st_mtime_ns))


_GPT2_PRETOKENIZER_PATTERNS = {
    "inkling2": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ),
    "hy_v4": (
        r"\p{N}{1,3}",
        r"[一-龥぀-ゟ゠-ヿ]+",
        r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
    ),
    "glm4": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
        r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|"
        r"\s+(?!\S)|\s+",
    ),
    "qwen35": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
        r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
        r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|"
        r"\s+(?!\S)|\s+",
    ),
    "qwen2": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
        r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|"
        r"\s+(?!\S)|\s+",
    ),
    "gpt-2": (
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+|"
        r" ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
    ),
}


def _gguf_merge_pair(value):
    separator = value.find(" ", 1)
    if separator < 0:
        return None
    return value[:separator], value[separator + 1:]


def try_load_gguf_tokenizer(path):
    """Reconstruct a fast tokenizer entirely from GGUF metadata.

    The native tokenizer remains available as a fallback. Using the Rust
    tokenizer backend here also reproduces Unicode pre-tokenizer presets such
    as qwen35, which cannot be inferred from BPE merges alone.
    """
    try:
        from tokenizers import AddedToken, Regex, Tokenizer
        from tokenizers import decoders, models, normalizers, pre_tokenizers
    except Exception:
        return None

    keys = {
        "general.architecture",
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.model",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.chat_template",
    }
    try:
        metadata = read_gguf_metadata(path, keys)
        tokens = metadata.get("tokenizer.ggml.tokens") or []
        if not tokens:
            return None
        tokenizer_model = metadata.get("tokenizer.ggml.model", "")
        tokenizer_pre = metadata.get("tokenizer.ggml.pre", "")
        muse = metadata.get("general.architecture") in ("muse-glimmer", "muse_glimmer")
        vocab = {token: index for index, token in enumerate(tokens)}

        if tokenizer_model == "gpt2":
            merges = []
            for value in metadata.get("tokenizer.ggml.merges") or []:
                pair = _gguf_merge_pair(value)
                if pair is not None:
                    merges.append(pair)
            # Qwen4 and Muse use tiktoken-style direct vocabulary matches.
            options = {"ignore_merges": True} if muse or tokenizer_pre == "qwen4" else {}
            backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, **options))
            preset = "qwen35" if tokenizer_pre == "qwen4" else tokenizer_pre
            if muse and tokenizer_pre in ("llama4", "inkling2"):
                preset = "inkling2"
            patterns = _GPT2_PRETOKENIZER_PATTERNS.get(preset, ())
            if patterns:
                backend.pre_tokenizer = pre_tokenizers.Sequence([
                    *(pre_tokenizers.Split(Regex(p), behavior="isolated", invert=False) for p in patterns),
                    pre_tokenizers.ByteLevel(
                        add_prefix_space=False,
                        trim_offsets=False,
                        use_regex=False),
                ])
            else:
                backend.pre_tokenizer = pre_tokenizers.ByteLevel(
                    add_prefix_space=False,
                    trim_offsets=False,
                    use_regex=True)
            if tokenizer_pre == "qwen35":
                backend.normalizer = normalizers.NFC()
            backend.decoder = decoders.ByteLevel(
                add_prefix_space=False, trim_offsets=False, use_regex=False)
        elif tokenizer_model in ("llama", "t5"):
            scores = metadata.get("tokenizer.ggml.scores") or []
            if len(scores) != len(tokens):
                return None
            unknown_id = metadata.get("tokenizer.ggml.unknown_token_id")
            backend = Tokenizer(models.Unigram(
                list(zip(tokens, scores)),
                unk_id=unknown_id,
                byte_fallback=True))
            backend.pre_tokenizer = pre_tokenizers.Metaspace(
                replacement="▁", prepend_scheme="always")
            backend.decoder = decoders.Metaspace(
                replacement="▁", prepend_scheme="always")
        elif tokenizer_model == "bert":
            unknown_id = metadata.get("tokenizer.ggml.unknown_token_id")
            unknown_token = (
                tokens[unknown_id]
                if isinstance(unknown_id, int) and 0 <= unknown_id < len(tokens)
                else "[UNK]")
            backend = Tokenizer(models.WordPiece(
                vocab=vocab, unk_token=unknown_token))
            backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        else:
            return None

        token_types = metadata.get("tokenizer.ggml.token_type") or []
        special_tokens = []
        for index, token_type in enumerate(token_types[:len(tokens)]):
            if token_type in (3, 4):
                special_tokens.append(AddedToken(
                    tokens[index], normalized=False, special=True))
        if special_tokens:
            backend.add_special_tokens(special_tokens)

        def token_for_id(key):
            token_id = metadata.get(key)
            if isinstance(token_id, int) and 0 <= token_id < len(tokens):
                return tokens[token_id]
            return None

        if muse:
            from .muse_glimmer import MuseTokenizer
            return MuseTokenizer.from_gguf(
                path, backend, metadata.get("tokenizer.chat_template"),
                token_for_id("tokenizer.ggml.bos_token_id"), token_for_id("tokenizer.ggml.eos_token_id"),
                metadata.get("tokenizer.ggml.add_bos_token", True))
        try:
            from transformers import PreTrainedTokenizerFast
        except ImportError:
            return None
        wrapper = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            bos_token=token_for_id("tokenizer.ggml.bos_token_id"),
            eos_token=token_for_id("tokenizer.ggml.eos_token_id"),
            unk_token=token_for_id("tokenizer.ggml.unknown_token_id"),
            pad_token=token_for_id("tokenizer.ggml.padding_token_id"),
            clean_up_tokenization_spaces=False,
        )
        wrapper.chat_template = metadata.get("tokenizer.chat_template") or None
        wrapper.name_or_path = path
        return wrapper
    except Exception as error:
        print("Load tokenizer from GGUF metadata failed: %s" % error)
        return None
