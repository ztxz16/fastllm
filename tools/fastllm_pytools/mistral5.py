"""FastLLM runtime for Mistral 5 Nano consolidated checkpoints."""

import argparse
import ctypes as ct
import json
import operator
import os
from functools import lru_cache
from pathlib import Path
from threading import RLock


VOCAB_SIZE = 262144
MAX_PREFILL = 4096
TP_BACKENDS = ("auto", "p2p", "nccl")
REASONING_EFFORTS = ("low", "high", "max")


class _Sampling(ct.Structure):
    _fields_ = [("temperature", ct.c_float), ("top_k", ct.c_int), ("top_p", ct.c_float)]


class _Prompt(ct.Structure):
    _fields_ = [("ids", ct.POINTER(ct.c_int)), ("count", ct.c_int), ("sampling", _Sampling),
                ("lane", ct.c_int), ("token", ct.c_int), ("reused", ct.c_int)]


def validate_penalties(*, repeat_penalty=None, repetition_penalty=None,
                       frequency_penalty=None, presence_penalty=None):
    # Compare before narrowing sampling parameters to the native float ABI.
    if (repeat_penalty not in (None, 1) or repetition_penalty not in (None, 1) or
            frequency_penalty not in (None, 0) or presence_penalty not in (None, 0)):
        raise ValueError("Nano requires repetition_penalty=1 and frequency_penalty=presence_penalty=0")


def sampling_params(temperature, top_k, top_p):
    top_k = operator.index(top_k)
    if not 0 <= temperature <= 100 or not 0 <= top_k <= VOCAB_SIZE or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling parameters")
    return temperature, top_k, top_p


def _sampling(configs):
    rows = [_Sampling(*sampling_params(*cfg)) for cfg in configs]
    return (_Sampling * len(rows))(*rows) if any(row.temperature for row in rows) else None


def _batch(lanes, sampling, minimum, max_batch, width=4):
    # Native graphs are keyed by increasing lane ID. Keep sampling and
    # the output permutation tied to the same ordering.
    lanes = list(map(operator.index, lanes))
    n = len(lanes)
    if (not minimum <= n <= width or len(set(lanes)) != n
            or min(lanes) < 0 or max(lanes) >= max_batch):
        raise ValueError(f"Expected {minimum}-{width} distinct active lanes")
    if sampling is not None and len(sampling) != n:
        raise ValueError("Expected one sampling tuple per lane")
    order = sorted(range(n), key=lanes.__getitem__)
    ids = (ct.c_int * n)(*(lanes[i] for i in order))
    params = _sampling(sampling[i] for i in order) if sampling is not None else None
    return ids, order, params


@lru_cache(maxsize=1)
def _library():
    from .llm import fastllm_lib as lib

    if not hasattr(lib, "fastllm_nano_open_v3"):
        raise RuntimeError("Rebuild fastllm_tools for this version of Mistral 5 Nano with Linux CUDA 12 or newer")
    lib.fastllm_nano_error.argtypes = []
    lib.fastllm_nano_error.restype = ct.c_char_p
    int_ptr = ct.POINTER(ct.c_int)
    lib.fastllm_nano_open_v3.argtypes = ([ct.c_char_p] + [ct.c_int] * 5 + [ct.c_ulonglong] +
                                        [ct.c_int] * 2 + [ct.c_ulonglong] * 2 + [ct.c_int] * 5)
    lib.fastllm_nano_speculate.argtypes = [ct.c_void_p, ct.c_int, int_ptr, ct.c_int,
                                         ct.c_float, int_ptr, int_ptr, ct.POINTER(_Sampling)]
    lib.fastllm_nano_speculate.restype = ct.c_int
    lib.fastllm_nano_batch.argtypes = [ct.c_void_p, ct.c_int, int_ptr, int_ptr, ct.POINTER(_Sampling)]
    lib.fastllm_nano_batch.restype = ct.c_int
    lib.fastllm_nano_open_v3.restype = ct.c_void_p
    if hasattr(lib, "fastllm_nano_encode_image"):
        lib.fastllm_nano_encode_image.argtypes = [
            ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p)]
        lib.fastllm_nano_encode_image.restype = ct.c_int
    if hasattr(lib, "fastllm_nano_decode_width"):
        lib.fastllm_nano_prefill.argtypes = [ct.c_void_p, ct.POINTER(_Prompt), ct.c_int]
        lib.fastllm_nano_prefill.restype = ct.c_int
        lib.fastllm_nano_decode_width.argtypes = [ct.c_void_p]
        lib.fastllm_nano_decode_width.restype = ct.c_int
        lib.fastllm_nano_draft_stats.argtypes = [ct.c_void_p, ct.POINTER(ct.c_ulonglong)]
        lib.fastllm_nano_draft_stats.restype = ct.c_int
    lib.fastllm_nano_release.argtypes = [ct.c_void_p, ct.c_int]
    lib.fastllm_nano_release.restype = ct.c_int
    lib.fastllm_nano_stats.argtypes = [ct.c_void_p, ct.POINTER(ct.c_ulonglong)]
    lib.fastllm_nano_stats.restype = ct.c_int
    lib.fastllm_nano_step.argtypes = [
        ct.c_void_p, ct.c_int, int_ptr, ct.c_int, ct.c_int,
        ct.POINTER(ct.c_float), ct.POINTER(ct.c_ushort), ct.c_void_p, ct.c_int, ct.POINTER(_Sampling),
    ]
    lib.fastllm_nano_step.restype = ct.c_int
    lib.fastllm_nano_free.argtypes = [ct.c_void_p]
    lib.fastllm_nano_free.restype = None
    return lib


def _check_prefill_tokens(value):
    if type(value) is not int or not 64 <= value <= MAX_PREFILL or value % 64:
        raise ValueError(f"Nano prefill_tokens must be a multiple of 64 in [64, {MAX_PREFILL}]")


class Nano:
    """One CUDA session. Each generate call starts a new sequence."""

    def __init__(self, directory, device=0, max_context=8192, *, expert_slots=512,
                 kv_resident=0, prefix_cache=False, gpu_budget_mib=0, max_batch=1,
                 prefix_records=0, prefix_bytes=512 << 20, host_bytes=(1 << 64) - 1,
                 prefill_tokens=MAX_PREFILL, pipeline_device=None, tensor_device=None, mtp=0, draft_min_p=0,
                 tp_backend="auto"):
        self._lock = RLock()
        self._handle = None
        self._tokenizer = None
        self.path = Path(directory)
        self.max_context = operator.index(max_context)
        device = operator.index(device)
        self.device = device
        self.mtp = operator.index(mtp)
        self.drafted = self.accepted = self.rounds = 0
        self.mtp_batches = {}
        self.draft_min_p = draft_min_p
        if self.mtp not in range(4) or self.mtp and pipeline_device is not None:
            raise ValueError("Nano MTP supports depths 1-3 without pipeline parallelism")
        if tp_backend not in TP_BACKENDS or (tp_backend != "auto" and tensor_device is None):
            raise ValueError("tp_backend must be auto, or p2p/nccl with two TP devices")
        tensor_peer = -1 if tensor_device is None else operator.index(tensor_device)
        if tensor_device is not None and (not 0 <= tensor_peer < 2**31 or tensor_peer == device
                                          or pipeline_device is not None):
            raise ValueError("Nano TP needs two distinct GPUs and no pipeline parallelism")
        peer = -1 if pipeline_device is None else operator.index(pipeline_device)
        if not -1 <= peer < 2**31 or peer == device:
            raise ValueError("Invalid pipeline peer")
        self.max_batch = operator.index(max_batch)
        if not 1 <= self.max_batch <= 128 or not 0 <= prefix_records < 2**31:
            raise ValueError("Invalid batch size or prefix cache limits")
        if not 0 <= prefix_bytes < 2**64 or not 0 <= host_bytes < 2**64:
            raise ValueError("Invalid host memory limit")
        prefill_tokens = operator.index(prefill_tokens)
        _check_prefill_tokens(prefill_tokens)
        if not 0 < self.max_context <= 1048576 or not 0 <= device < 2**31:
            raise ValueError("Invalid CUDA device or context length")
        slots, hot = operator.index(expert_slots), operator.index(kv_resident)
        budget = operator.index(gpu_budget_mib)
        if not 0 <= budget < 2**44:
            raise ValueError("Invalid GPU budget")
        if not 10 <= slots <= 512 or not 0 <= hot <= self.max_context:
            raise ValueError("Invalid expert slot count or KV length")
        self._lib = _library()
        self._handle = self._lib.fastllm_nano_open_v3(
            os.fsencode(self.path), device, self.max_context, slots, hot,
            bool(prefix_cache), budget << 20, self.max_batch, prefix_records if prefix_cache else 0,
            prefix_bytes, host_bytes, prefill_tokens, peer, self.mtp, tensor_peer,
            TP_BACKENDS.index(tp_backend))
        if not self._handle:
            raise RuntimeError(self._lib.fastllm_nano_error().decode())

        stats = self.stats
        self.elastic = bool(stats["elastic"])
        self.tp_backend = ("none", "p2p", "nccl", "host")[stats["tp_backend"]]
        self.decode_width = min(4, self.max_batch)
        if hasattr(self._lib, "fastllm_nano_decode_width"):
            self.decode_width = self._lib.fastllm_nano_decode_width(self._handle)
            if self.decode_width < 1:
                raise RuntimeError(self._lib.fastllm_nano_error().decode())
        if stats["base_slots"] < 512:
            self.decode_width = min(self.decode_width, stats["base_slots"] // (20 if self.mtp else 10))

    @property
    def draft_min_p(self):
        return self._draft_min_p

    @draft_min_p.setter
    def draft_min_p(self, value):
        if value != "auto" and (not isinstance(value, (float, int)) or not 0 <= value <= 1):
            raise ValueError("draft_min_p must be auto or a probability")
        if value and not self.mtp:
            raise ValueError("draft_min_p requires MTP")
        self._draft_min_p = value

    def release_lane(self, lane):
        """Retire a completed sequence and return unused KV storage to experts."""
        lane = operator.index(lane)
        if not 0 <= lane < self.max_batch:
            raise ValueError("Invalid lane")
        with self._lock:
            if self._handle and self._lib.fastllm_nano_release(self._handle, lane):
                raise RuntimeError(self._lib.fastllm_nano_error().decode())

    @property
    def stats(self):
        with self._lock:
            if not self._handle:
                raise RuntimeError("Nano session closed")
            buf = (ct.c_ulonglong * 9)()
            if self._lib.fastllm_nano_stats(self._handle, buf):
                raise RuntimeError(self._lib.fastllm_nano_error().decode())
            return dict(zip(("hits", "misses", "gpu_bytes", "host_bytes",
                             "expert_slots", "reused_tokens", "base_slots", "elastic", "tp_backend"), buf))

    def close(self):
        with self._lock:
            if self._handle:
                self._lib.fastllm_nano_free(self._handle)
                self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

            self._tokenizer = MistralTokenizer.from_file(str(self.path / "tekken.json"))
        return self._tokenizer

    def _encode(self, prompt, reasoning_effort):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        return self.tokenizer.encode_chat_completion(
            ChatCompletionRequest.from_openai(messages=messages, reasoning_effort=reasoning_effort))

    def encode_chat(self, prompt, reasoning_effort=None):
        return self._encode(prompt, reasoning_effort).tokens

    def _step(self, ids, fresh, logits=None, states=None, *, lane=0, images=None, sampling=None):
        if not self._handle:
            raise RuntimeError("Nano session closed")
        if logits is not None and not isinstance(logits, ct.c_float * VOCAB_SIZE):
            raise ValueError("Expected one FP32 logit per vocabulary entry")
        if states is not None and not isinstance(states, ct.c_ushort * (40 * 3 * 3072)):
            raise ValueError("Expected BF16 residuals for all 40 blocks")
        if images and (ids is None or not fresh):
            raise ValueError("Image embeddings require a new request")
        if ids is None:
            tokens, count = None, 1
        else:
            count = len(ids)
            if not 0 < count <= self.max_context or any(not 0 <= i < VOCAB_SIZE for i in ids):
                raise ValueError("Invalid prompt length or token ID")
            if images:
                from .mistral5_vision import encode_images
                image_rows = ids.count(10)
                features = encode_images(self._lib, self._handle, images, image_rows)
                rows = iter(range(-1, -image_rows - 1, -1))
                ids = [next(rows) if i == 10 else i for i in ids]
            tokens = (ct.c_int * count)(*ids)
        token = self._lib.fastllm_nano_step(
            self._handle, lane, tokens, count, fresh, logits, states,
            features if images else None, image_rows if images else 0,
            _sampling([sampling]) if sampling is not None else None)
        if token < 0:
            raise RuntimeError(self._lib.fastllm_nano_error().decode())
        return token

    def prefill_batch(self, lanes, prompts, sampling=None, *, return_reused=False):
        """Start text requests in idle lanes and return their first tokens in caller order."""
        lanes = list(map(operator.index, lanes))
        prompts = [list(map(operator.index, ids)) for ids in prompts]
        if not lanes or len(lanes) != len(prompts) or len(set(lanes)) != len(lanes):
            raise ValueError("Expected one distinct lane per Nano prompt")
        if min(lanes) < 0 or max(lanes) >= self.max_batch:
            raise ValueError("Nano prompt lane out of range")
        if any(not 0 < len(ids) <= self.max_context or min(ids) < 0 or max(ids) >= VOCAB_SIZE
               for ids in prompts):
            raise ValueError("Invalid Nano text prompt")
        params = [(0., 1, 1.)] * len(lanes) if sampling is None else [sampling_params(*p) for p in sampling]
        if len(params) != len(lanes):
            raise ValueError("Expected one sampling tuple per lane")
        with self._lock:
            if not self._handle:
                raise RuntimeError("Nano session closed")
            if not hasattr(self._lib, "fastllm_nano_prefill"):
                result = []
                for lane, ids, cfg in zip(lanes, prompts, params):
                    token = self._step(ids, True, lane=lane, sampling=cfg)
                    result.append((token, self.stats["reused_tokens"]) if return_reused else token)
                return result
            result = []
            while len(result) < len(lanes):
                start = len(result)
                group = prompts[start:start+4]
                desc = (_Prompt * len(group))()
                for j, ids in enumerate(group):
                    i = start + j
                    desc[j] = _Prompt((ct.c_int * len(ids))(*ids), len(ids), _Sampling(*params[i]), lanes[i])
                n = self._lib.fastllm_nano_prefill(self._handle, desc, len(group))
                if n <= 0:
                    raise RuntimeError(self._lib.fastllm_nano_error().decode())
                for j in range(n):
                    token = desc[j].token
                    result.append((token, desc[j].reused) if return_reused else token)
            return result

    def decode_batch(self, lanes, sampling=None):
        """Advance a group of independent requests by one token."""
        ids, order, params = _batch(lanes, sampling, 2, self.max_batch, self.decode_width)
        out = (ct.c_int * len(ids))()
        with self._lock:
            if self._lib.fastllm_nano_batch(self._handle, len(ids), ids, out, params):
                raise RuntimeError(self._lib.fastllm_nano_error().decode())
        result = [None] * len(ids)
        for i, target in enumerate(order):
            result[target] = out[i]
        return result

    def speculate_batch(self, lanes, limit=None, *, sampling=None):
        """Commit per-lane IDs. Optional sampling contains (temperature, top_k, top_p) per lane."""
        limit = self.mtp if limit is None else operator.index(limit)
        if not 1 <= limit <= self.mtp:
            raise ValueError("Invalid MTP depth")
        ids, order, params = _batch(lanes, sampling, 1, self.max_batch, self.decode_width)
        if len(ids) > 4 and (self.draft_min_p != "auto" or params is not None):
            raise ValueError("Wide MTP requires adaptive greedy decoding")
        batch = len(ids)
        threshold = -1.0 if self.draft_min_p == "auto" else self.draft_min_p
        out, counts = (ct.c_int * (batch * (limit + 1)))(), (ct.c_int * batch)()
        with self._lock:
            width = self._lib.fastllm_nano_speculate(
                self._handle, batch, ids, limit, threshold, out, counts, params)
            if width < 0:
                raise RuntimeError(self._lib.fastllm_nano_error().decode())
            self.rounds += 1
            # Selective verification can propose a different number of tokens per lane.
            if hasattr(self._lib, "fastllm_nano_draft_stats"):
                totals = (ct.c_ulonglong * 2)()
                if self._lib.fastllm_nano_draft_stats(self._handle, totals):
                    raise RuntimeError(self._lib.fastllm_nano_error().decode())
                self.drafted, self.accepted = totals
            else:
                self.drafted += width * batch
                self.accepted += sum(counts) - batch
            key = (batch, width)
            self.mtp_batches[key] = self.mtp_batches.get(key, 0) + 1
        result = [None] * batch
        for i, target in enumerate(order):
            offset = i * (width + 1)
            result[target] = out[offset:offset + counts[i]]
        return result

    def _advance(self, lanes, remaining, sampling):
        """One round, bounded by the shortest request in the batch."""
        with self._lock:
            if self.mtp and remaining > (self.mtp if self.max_batch == 1 else 1):
                if len(lanes) > 4 and (self.draft_min_p != "auto" or any(cfg[0] for cfg in sampling)):
                    return [ids for start in range(0, len(lanes), 4)
                            for ids in self._advance(lanes[start:start+4], remaining, sampling[start:start+4])]
                return self.speculate_batch(lanes, min(self.mtp, remaining - 1), sampling=sampling)
            if len(lanes) == 1:
                return [[self._step(None, False, lane=lanes[0], sampling=sampling[0])]]
            return [[token] for token in self.decode_batch(lanes, sampling)]

    def _tokens(self, ids, limit, eos_id, sampling, images=None):
        if limit < 1 or len(ids) + limit - 1 > self.max_context:
            raise ValueError("Prompt and requested output exceed the context or output limit")
        with self._lock:
            tokens = [self._step(ids, True, images=images, sampling=sampling)]
            while True:
                for token in tokens:
                    yield token
                    limit -= 1
                    if token == eos_id or not limit:
                        return
                tokens = self._advance([0], limit, [sampling])[0]

    def generate(self, input_ids, max_new_tokens=256, eos_id=2, *, images=None, temperature=0, top_k=0, top_p=1):
        """Sample token IDs, greedy at temperature zero. Pass eos_id=None for fixed-length measurements."""
        return list(self._tokens(list(map(operator.index, input_ids)), operator.index(max_new_tokens), eos_id,
                                 (temperature, top_k, top_p), images))

    def chat(self, prompt, max_new_tokens=2048, reasoning_effort=None, *, temperature=0, top_k=0, top_p=1):
        """Return the assistant turn, preserving reasoning boundaries."""
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        encoded = self._encode(prompt, reasoning_effort)
        eos = self.tokenizer.instruct_tokenizer.tokenizer.eos_id
        output = self.generate(encoded.tokens, max_new_tokens, eos, images=encoded.images,
                               temperature=temperature, top_k=top_k, top_p=top_p)
        if output[-1] == eos:
            output.pop()
        return self.tokenizer.decode(output, special_token_policy=SpecialTokenPolicy.KEEP)


def is_nano(path):
    with open(Path(path) / "params.json", encoding="utf-8") as file:
        config = json.load(file)
    return (config.get("dim") == 3072 and config.get("n_layers") == 72 and
            config.get("moe", {}).get("num_experts") == 512 and
            config.get("gdp", {}).get("num_householder") == 3)


class NanoModel:
    """One shared checkpoint per device, one private state per live request."""
    is_mistral5_nano = True
    native_context_window = 1048576
    enable_thinking = True
    reasoning_efforts = REASONING_EFFORTS

    def __init__(self, path, devices, context, batch):
        self.path = Path(path)
        self.devices = devices
        self.max_batch = batch
        self.max_context = context
        self.configured_context_window_limit = context
        self.kvmem_enabled = False
        self.engines = []
        self.options = {}
        self.default_generation_config = dict(temperature=0., top_p=1., top_k=0, repetition_penalty=1.)
        self.config = {"model_type": self.get_type()}
        from importlib.util import find_spec
        self.supports_images = find_spec("PIL") is not None

    def get_max_input_len(self):
        return self.max_context

    def get_vocab_size(self):
        return VOCAB_SIZE

    def get_max_batch(self):
        return self.max_batch

    def get_type(self):
        return "mistral5_nano"

    def supports_prepared_chat_ids(self):
        return False

    def set_verbose(self, enabled):
        self.verbose = enabled

    def stream_response(self, query, history=None, do_sample=False, **kwargs):
        """Interactive chat. The HTTP adapter schedules concurrent requests separately."""
        import codecs
        validate_penalties(repeat_penalty=kwargs.get("repeat_penalty"),
                           repetition_penalty=kwargs.get("repetition_penalty"),
                           frequency_penalty=kwargs.get("frequency_penalty"),
                           presence_penalty=kwargs.get("presence_penalty"))

        sampling = (kwargs.get("temperature", 1.) if do_sample else 0.,
                    max(0, kwargs.get("top_k", 0)), kwargs.get("top_p", 1.))
        messages = []
        for question, answer in history or []:
            messages.extend([dict(role="user", content=question),
                             dict(role="assistant", content=answer)])
        messages.append(dict(role="user", content=query))
        engine = self.engines[0]
        ids = engine.encode_chat(messages, "low")
        tokenizer = self.tokenizer.instruct_tokenizer.tokenizer
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        limit = min(kwargs.get("max_length", 2048), self.max_context - len(ids) + 1)
        thinking = False
        for token in engine._tokens(ids, limit, tokenizer.eos_id, sampling):
            if token == tokenizer.eos_id:
                break
            if token in (34, 35):
                thinking = token == 34
            elif not thinking:
                yield decoder.decode(tokenizer.id_to_byte_piece(token))
        yield decoder.decode(b"", final=True)

    def set_kvmem(self, *, enabled=True, max_tokens=None, resident_tokens=None,
                  sink_tokens=128, recent_tokens=2048, retrieval_tokens=4096,
                  prefill_tokens=MAX_PREFILL, host_mib="auto", retrieval_interval=64, sliding_host_tokens=0):
        """Exact per-position selection. As in QSA, sparse page policy knobs do not apply."""
        if self.engines:
            raise RuntimeError("Configure KVMem before loading the checkpoint")
        if type(enabled) is not bool:
            raise TypeError("enabled must be bool")
        if not enabled:
            self.kvmem_enabled = False
            for name in ("kv_resident", "prefill_tokens", "host_bytes"):
                self.options.pop(name, None)
            return
        if sliding_host_tokens:
            raise ValueError("Nano has no sliding-window layers")
        if any(type(n) is not int or n < 0 for n in (sink_tokens, recent_tokens, retrieval_tokens)) or (
                type(retrieval_interval) is not int or retrieval_interval < 1):
            raise ValueError("Invalid KVMem retrieval parameters")
        if max_tokens is None:
            max_tokens = self.max_context
        if type(max_tokens) is not int or not 0 < max_tokens <= self.max_context:
            raise ValueError("KVMem max_tokens exceeds the context")
        if resident_tokens is None:
            resident_tokens = min(max_tokens, 8192)
        if type(resident_tokens) is not int or not 0 < resident_tokens <= max_tokens:
            raise ValueError("Invalid KVMem resident_tokens")
        if host_mib != "auto" and (type(host_mib) is not int or not 0 < host_mib < 2**44):
            raise ValueError("Invalid KVMem host_mib")
        _check_prefill_tokens(prefill_tokens)
        # All eight target KV layers use one BF16 key and value of width 256.
        host = (max_tokens - resident_tokens) * 8192 * self.max_batch
        if host_mib != "auto" and host > host_mib << 20:
            raise ValueError("KVMem host budget cannot hold all cold rows across replicas")
        self.max_context = self.configured_context_window_limit = max_tokens
        self.kvmem_enabled = True
        self.options.update(kv_resident=resident_tokens, prefill_tokens=prefill_tokens, host_bytes=host)

    def load(self):
        try:
            for i, device in enumerate(self.devices):
                count = len(range(i, self.max_batch, len(self.devices)))
                self.engines.append(Nano(self.path, device, self.max_context, max_batch=count, **self.options))
            self.tokenizer = self.engines[0].tokenizer
            self.supports_images &= hasattr(self.engines[0]._lib, "fastllm_nano_encode_image")
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        for engine in self.engines:
            engine.close()
        self.engines.clear()

    release_memory = close


def from_args(args):
    from .util import _arg_enabled, _draft_probability, _kvmem_options, _thread_tp_cuda_device_ids
    validate_penalties(repeat_penalty=getattr(args, "repeat_penalty", None))

    device = args.device or "cuda:0"
    if device == "cuda":
        device = "cuda:0"
    pipeline = device.startswith("cudapp=")
    if not pipeline and not device.startswith("cuda:"):
        raise ValueError("Nano expects cuda:0, cuda:0,1 for replicas or cudapp=0,1 for a split model")
    if pipeline:
        spec = device.split("=", 1)[1]
        device = "cuda:" + ("0,1" if spec == "2" else spec)
    devices = [int(x) for x in device[5:].split(",")]
    if len(set(devices)) != len(devices) or min(devices) < 0:
        raise ValueError("Expected distinct CUDA devices")
    tensor_peer = None
    if _arg_enabled(args.tp):
        if str(args.tp).strip().isdigit() and int(args.tp) != 2:
            raise ValueError("Nano TP supports exactly two devices")
        devices = _thread_tp_cuda_device_ids(args.tp)
        if pipeline or len(devices) != 2 or len(set(devices)) != 2:
            raise ValueError("Nano TP expects --tp 2 or --tp 0,1 without cudapp")
        tensor_peer = devices.pop()
    backend = getattr(args, "tp_backend", "auto")
    if backend != "auto" and tensor_peer is None:
        raise ValueError("--tp-backend requires --tp for Nano")
    if pipeline and len(devices) != 2:
        raise ValueError("Nano pipeline requires two GPUs")
    peer = devices.pop() if pipeline else None
    batch = args.max_batch if args.max_batch > 0 else len(devices)
    if not len(devices) <= batch <= 128:
        raise ValueError("max_batch must include at least one slot per device")
    context = args.max_context_length if args.max_context_length > 0 else 8192
    kv = json.loads(args.kvmem) if args.kvmem else {}
    if kv.get("enabled", True) and kv and args.max_context_length <= 0:
        context = kv.get("max_tokens", args.tokens if args.tokens > 0 else 1048576)
    if type(context) is not int or not 0 < context <= NanoModel.native_context_window:
        raise ValueError("Invalid Nano context length")
    if args.tokens > 0:
        # Nano reserves independent fixed-size lanes, including across replicas.
        context = min(context, args.tokens // batch)
        if not context:
            raise ValueError("--tokens must cover all Nano request slots")
    model = NanoModel(args.path, devices, context, batch)
    limit = args.auto_gpu_memory_limit
    if isinstance(limit, int) and limit < 1 << 20:
        raise ValueError("GPU budget below 1 MiB")
    prefix_size = args.prefix_cache_l2_bytes
    if not prefix_size and "prefix_cache_l2_bytes" not in getattr(args, "_auto_explicit", ()):
        prefix_size = 512 << 20
    prefix_enabled = args.prefix_cache
    if prefix_enabled == "":
        prefix_enabled = args.cache_history if args.cache_history != "" else True
    model.options = dict(
        pipeline_device=peer,
        tensor_device=tensor_peer,
        tp_backend=backend,
        mtp=args.mtp,
        draft_min_p=_draft_probability(args.mtp_min_p or 0),
        gpu_budget_mib=limit >> 20 if isinstance(limit, int) else 0,
        prefix_cache=_arg_enabled(prefix_enabled),
        prefix_records=8 if args.prefix_cache_snapshot_max_records < 0 else args.prefix_cache_snapshot_max_records,
        prefix_bytes=prefix_size,
    )
    if args.kvmem:
        model.set_kvmem(**_kvmem_options(args, model))
    return model.load()


def main(argv=None):
    from .util import _draft_probability
    parser = argparse.ArgumentParser(prog="ftllm mistral5", description=__doc__)
    parser.add_argument("model", help="Directory with params.json, tekken.json and consolidated shards")
    parser.add_argument("prompt")
    parser.add_argument("--pipeline-device", type=int, help="Run the second half on another GPU")
    parser.add_argument("--tp-backend", choices=TP_BACKENDS, default="auto")
    parser.add_argument("--tensor-device", type=int, help="Split routed experts and vocabulary across two GPUs")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-k", "--top_k", type=int, default=0)
    parser.add_argument("--top-p", "--top_p", type=float, default=1)
    parser.add_argument("--mtp", type=int, choices=range(4), default=0)
    parser.add_argument("--draft-min-p", "--mtp-min-p", type=_draft_probability, default=0)
    parser.add_argument("--device", type=int, default=0, help="Visible CUDA device index")
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--expert-slots", type=int, default=512, help="GPU slots per MoE layer (10-512)")
    parser.add_argument("--gpu-budget-mib", type=int, default=0, help="Plan resident experts within this budget")
    parser.add_argument("--kv-resident", type=int, default=0, help="Resident KV prefix tokens (0 means all)")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS,
                        help="Use the tokenizer default when omitted")
    args = parser.parse_args(argv)
    with Nano(args.model, args.device, args.max_context, expert_slots=args.expert_slots,
              kv_resident=args.kv_resident,
              gpu_budget_mib=args.gpu_budget_mib, pipeline_device=args.pipeline_device, tensor_device=args.tensor_device,
              tp_backend=args.tp_backend, mtp=args.mtp, draft_min_p=args.draft_min_p) as model:
        print(model.chat(args.prompt, args.max_new_tokens, args.reasoning_effort,
                         temperature=args.temperature, top_k=args.top_k, top_p=args.top_p))


if __name__ == "__main__":
    main()
