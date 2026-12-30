"""Local Muse Glimmer tokenization, ATEM rendering and RGB patch packing."""
import json
import math
import os
import re
import subprocess
import time
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image


def _raise_template_error(message):
    raise ValueError(message)


@lru_cache(maxsize=4)
def _template(source):
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        # The 1.5 template annotates assistant spans for training. Inference
        # needs the rendered body, including whitespace and nested control flow.
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=["jinja2.ext.loopcontrols", Generation])
    env.globals.update(raise_exception=_raise_template_error, strftime_now=time.strftime)
    env.filters["tojson"] = lambda value, **kw: json.dumps(value, **{"ensure_ascii": False, **kw})
    return env.from_string(source)


class MuseTokenizer:
    """Use tokenizer.json directly, including its built-in BOS postprocessor."""
    def __init__(self, directory):
        from tokenizers import Tokenizer
        path = Path(directory)
        config = json.loads((path / "tokenizer_config.json").read_bytes())
        self._setup(path, Tokenizer.from_file(str(path / "tokenizer.json")),
                    (path / "chat_template.jinja").read_text(encoding="utf-8"),
                    config["bos_token"], config["eos_token"])

    @classmethod
    def from_gguf(cls, path, backend, template, bos, eos, add_bos):
        if not template:
            template = Path(path).with_name("chat_template.jinja").read_text(encoding="utf-8")
        if not bos or not eos:
            raise ValueError("Muse GGUF is missing BOS or EOS metadata")
        if add_bos:
            from tokenizers.processors import TemplateProcessing
            backend.post_processor = TemplateProcessing(
                single=[bos, "$A"], special_tokens=[(bos, backend.token_to_id(bos))])
        obj = cls.__new__(cls)
        obj._setup(path, backend, template, bos, eos)
        return obj

    def _setup(self, path, backend, template, bos, eos):
        self.name_or_path = str(path)
        self.backend_tokenizer = backend
        self.chat_template = template
        self.bos_token, self.eos_token = bos, eos
        self.bos_token_id = self.convert_tokens_to_ids(self.bos_token)
        self.eos_token_id = self.convert_tokens_to_ids(self.eos_token)
        self._fastllm_avoid_duplicate_bos = True
        self._fastllm_muse = True

    def get_vocab(self):
        return self.backend_tokenizer.get_vocab()

    def get_added_vocab(self):
        return {token.content: i for i, token in self.backend_tokenizer.get_added_tokens_decoder().items()}

    def convert_tokens_to_ids(self, token):
        return self.backend_tokenizer.token_to_id(token)

    def encode(self, text, add_special_tokens=True):
        return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=False):
        if isinstance(ids, int):
            ids = [ids]
        return self.backend_tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, conversation, tokenize=True, **kwargs):
        if "reasoning_effort_map" in self.chat_template:
            # Muse 1.5 accepts four effort levels. The caller implements
            # direct answers via an explicit ATEM recipient after rendering.
            effort = kwargs.get("reasoning_effort") or kwargs.get("reasoning_strength")
            if effort:
                kwargs["reasoning_effort"] = "low" if effort in ("none", "off") else effort
        prompt = _template(self.chat_template).render(messages=conversation, bos_token=self.bos_token,
                                                       eos_token=self.eos_token, **kwargs)
        return self.encode(prompt, add_special_tokens=False) if tokenize else prompt


def _grid(height, width, unit, limit):
    """Choose whole merged patches under the checkpoint's token budget."""
    if min(height, width, unit, limit) <= 0:
        raise ValueError("Invalid Muse Glimmer media dimensions")
    h, w = height / unit, width / unit
    if h * w > limit:
        h = math.sqrt(limit * height / width)
        w = h * width / height
    candidates = set(product((math.floor(h), math.ceil(h)), (math.floor(w), math.ceil(w))))
    valid = [(a, b) for a, b in candidates if a > 0 and b > 0 and a * b <= limit]
    if not valid:
        return min(limit, max(1, round(h))), min(limit, max(1, round(w)))
    return min(valid, key=lambda pair: abs(pair[0] / pair[1] - height / width))


def _sample_indices(total, fps, cfg):
    if total <= 0 or fps <= 0:
        raise ValueError("Muse Glimmer needs a non-empty video and positive frame rate")
    step = cfg["temporal_patch_size"]
    count = min(total, cfg["num_frames"], int(total * cfg["fps"] / fps))
    count = min(total, max(step, count // step * step))
    return np.linspace(0, total - 1, count, dtype=np.int64).tolist()


def _video(source, cfg, count_only):
    if not isinstance(source, (str, os.PathLike)) or str(source).lower().endswith(".gif"):
        from .qwen35_multimodal_native import _load_video_source
        frames, fps, _ = _load_video_source(source)
        fps = fps or 24
        indices = _sample_indices(len(frames), fps, cfg)
        h, w = frames[0].shape[:2]
        return h, w, indices, fps, [] if count_only else [Image.fromarray(frames[i]) for i in indices]

    path = str(Path(source).resolve())
    try:
        probe = ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,nb_read_frames", "-of", "json"]
        meta = json.loads(subprocess.check_output([*probe, path]))["streams"][0]
        if not str(meta.get("nb_frames", "")).isdigit():
            meta = json.loads(subprocess.check_output([*probe, "-count_frames", path]))["streams"][0]
        total = int(meta.get("nb_read_frames") or meta["nb_frames"])
        rate = meta.get("avg_frame_rate")
        fps = float(Fraction(rate)) if rate and rate != "0/0" else 24.0
        h, w = meta["height"], meta["width"]
        indices = _sample_indices(total, fps, cfg)
        frames = []
        if not count_only:
            # Resize each sampled frame immediately to bound memory for high-resolution video.
            unit = cfg["patch_size"] * cfg["merge_size"]
            rows, cols = _grid(h, w, unit, cfg["max_video_frame_tokens"])
            size = (cols * unit, rows * unit)
            select = "+".join(f"eq(n\\,{i})" for i in indices)
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-noautorotate",
                   "-i", path, "-map", "0:v:0", "-vf", "select=" + select, "-vsync", "0",
                   "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE) as decoder:
                for _ in indices:
                    data = decoder.stdout.read(w * h * 3)
                    if len(data) != w * h * 3:
                        raise ValueError("Unexpected end of Muse Glimmer video")
                    frame = Image.frombytes("RGB", (w, h), data)
                    frames.append(frame.resize(size, Image.Resampling.LANCZOS))
                if decoder.wait():
                    raise ValueError("Could not decode Muse Glimmer video")
        return h, w, indices, fps, frames
    except FileNotFoundError as exc:
        raise ValueError("Video files require ffmpeg and ffprobe on PATH") from exc
    except (subprocess.CalledProcessError, IndexError, KeyError) as exc:
        raise ValueError("Invalid Muse Glimmer video") from exc


def _pack(frames, rows, cols, patch):
    size = (cols * patch, rows * patch)
    rgb = []
    for frame in frames:
        if frame.mode != "RGB":
            frame = frame.convert("RGB")
        if frame.size != size:
            frame = frame.resize(size, Image.Resampling.LANCZOS)
        rgb.append(np.asarray(frame))
    # [grid_h, grid_w, time, channel, patch_h, patch_w]
    a = np.stack(rgb).reshape(len(rgb), rows, patch, cols, patch, 3)
    return np.ascontiguousarray(a.transpose(1, 3, 0, 5, 2, 4).reshape(rows, cols, -1))


class MuseVision:
    def __init__(self, directory, tokenizer, *, projector=None):
        # None means the visual tower is part of a safetensors checkpoint.
        self.projector = projector
        self.config_path = Path(directory) / "processor_config.json"
        self.tokenizer = tokenizer
        self.device = "auto"

    def prepare(self, prompt, images, videos, count_only=False):
        if self.projector == "":
            raise ValueError("Muse GGUF media input requires --mmproj")
        if videos and self.projector and not re.search(r"-\d{5}-of-\d{5}\.gguf$", str(self.projector)):
            from .gguf_metadata import read_gguf_tensor_names
            if "v.patch_embd.weight.1" not in read_gguf_tensor_names(self.projector):
                raise ValueError("Image-only Muse projector. For video, provide both temporal patch weights.")
        if not self.config_path.is_file():
            raise ValueError("Missing Muse processor_config.json. For GGUF, pass the original model directory with --ori.")
        config = json.loads(self.config_path.read_bytes())
        payload = bytearray()
        tensors = []

        def append(name, dtype, array):
            tensors.append(dict(name=name, dtype=dtype, shape=list(array.shape),
                                offset_bytes=len(payload), nbytes=array.nbytes))
            payload.extend(memoryview(array).cast("B"))

        device = {"auto": -2, "cpu": -1, "cuda": 0}.get(self.device)
        if device is None:
            device = int(self.device.removeprefix("cuda:"))
        append("vision_device", "int32", np.array([device], dtype=np.int32))
        if prompt.count("<|patch|>") != len(images) or prompt.count("<|video|>") != len(videos):
            raise ValueError("Muse Glimmer media placeholders must match the supplied images and videos")
        image_iter, video_iter = iter(images), iter(videos)

        def expand(match):
            is_video = match.group() == "<|video|>"
            cfg = config["video_processor" if is_video else "image_processor"]
            patch, merge, step = cfg["patch_size"], cfg["merge_size"], cfg["temporal_patch_size"]
            if is_video:
                h, w, indices, fps, frames = _video(next(video_iter), cfg, count_only)
                limit = cfg["max_video_frame_tokens"]
            else:
                image = next(image_iter)
                if not isinstance(image, Image.Image):
                    image = Image.fromarray(np.asarray(image, dtype=np.uint8))
                w, h = image.size
                frames, indices, fps = [image], [0], 1
                limit = cfg["max_image_tokens"]
            rows, cols = _grid(h, w, patch * merge, limit)
            groups = []
            for i in range(0, len(indices), step):
                if not count_only:
                    group = [frames[min(i + k, len(frames) - 1)] for k in range(step)]
                    append("pixel_values", "uint8", _pack(group, rows * merge, cols * merge, patch))
                if is_video:
                    timestamp = cfg.get("frame_timestamp_format", "Time: {timestamp:.1f}s")
                    groups.append(timestamp.format(timestamp=indices[i] / fps) + "<|video|>" * (rows * cols))
            if is_video:
                return "<|vid_start|>" + "<|vid_frame_separator|>".join(groups) + "<|vid_end|>"
            return "<|image_start|>" + "<|patch|>" * (rows * cols) + "<|image_end|>"

        text = re.sub(r"<\|(?:patch|video)\|>", expand, prompt)
        # The checkpoint media processor also runs the tokenizer BOS postprocessor.
        ids = self.tokenizer.encode(text, add_special_tokens=True)
        return len(ids) if count_only else (ids, {"mode": "muse_glimmer", "tensors": tensors}, bytes(payload))
