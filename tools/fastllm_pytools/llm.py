import ctypes
import concurrent.futures
import functools
import math
import os
import glob
import threading
import asyncio
import copy
import json
import importlib.util
import importlib.metadata as importlib_metadata
import logging
import site
import sys
from array import array
from collections import OrderedDict
from typing import Optional, Tuple, Union, List, Callable, Dict, Any;

try:
    from .chat_template import apply_hf_chat_template, normalize_conversation
    from .inkling2_multimodal import image_messages, image_payload
except ImportError:
    from chat_template import apply_hf_chat_template, normalize_conversation
    from inkling2_multimodal import image_messages, image_payload

try:
    from .generation_errors import PromptTooLongError, CapacityUnavailableError
except ImportError:
    from generation_errors import PromptTooLongError, CapacityUnavailableError

try:
    from .gguf_metadata import get_gguf_model_config, try_load_gguf_tokenizer
except ImportError:
    from gguf_metadata import get_gguf_model_config, try_load_gguf_tokenizer

try:
    from .gemma4_multimodal import (
        build_gemma4_multimodal_payload,
        normalize_gemma4_conversation,
        prepare_gemma4_multimodal_inputs,
    )
except ImportError:
    from gemma4_multimodal import (
        build_gemma4_multimodal_payload,
        normalize_gemma4_conversation,
        prepare_gemma4_multimodal_inputs,
    )

try:
    from .qwen35_multimodal_native import (
        build_qwen35_multimodal_payload,
        build_qwen35_prompt,
        normalize_qwen35_conversation,
        prepare_qwen35_multimodal_inputs,
    )
except ImportError:
    from qwen35_multimodal_native import (
        build_qwen35_multimodal_payload,
        build_qwen35_prompt,
        normalize_qwen35_conversation,
        prepare_qwen35_multimodal_inputs,
    )

try:
    from .step3p7_multimodal_native import (
        build_step3p7_multimodal_payload,
        build_step3p7_prompt,
        normalize_step3p7_conversation,
        prepare_step3p7_multimodal_inputs,
    )
except ImportError:
    from step3p7_multimodal_native import (
        build_step3p7_multimodal_payload,
        build_step3p7_prompt,
        normalize_step3p7_conversation,
        prepare_step3p7_multimodal_inputs,
    )

try:
    from .deepseek_v41_multimodal import (
        build_deepseek_v41_multimodal_payload,
        normalize_deepseek_v41_conversation,
        prepare_deepseek_v41_multimodal_inputs,
    )
except ImportError:
    from deepseek_v41_multimodal import (
        build_deepseek_v41_multimodal_payload,
        normalize_deepseek_v41_conversation,
        prepare_deepseek_v41_multimodal_inputs,
    )

try:
    import sentencepiece # 先加载sentencepiece，防止libc冲突
except:
    pass

import platform
def _load_library(path: str):
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)
    if mode:
        return ctypes.CDLL(path, mode=mode)
    return ctypes.CDLL(path)

def _discover_nvidia_lib_dirs() -> List[str]:
    dirs = []
    # 1) Try python module specs (works when namespace packages are visible)
    candidates = [
        "nvidia.cuda_runtime.lib",
        "nvidia.cublas.lib",
        "nvidia.nccl.lib",
        "nvidia.curand.lib",
        "nvidia.cuda_nvrtc.lib",
    ]
    for module_name in candidates:
        try:
            spec = importlib.util.find_spec(module_name)
            if spec is not None and spec.submodule_search_locations is not None:
                for path in spec.submodule_search_locations:
                    if os.path.isdir(path):
                        dirs.append(path)
        except Exception:
            continue
    # 2) Fallback: scan site-packages directly (more robust across envs)
    search_roots = []
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if isinstance(user_site, str):
            search_roots.append(user_site)
    except Exception:
        pass
    for path in sys.path:
        if isinstance(path, str) and ("site-packages" in path or "dist-packages" in path):
            search_roots.append(path)

    for root in list(dict.fromkeys(search_roots)):
        if not isinstance(root, str) or not os.path.isdir(root):
            continue
        for libdir in glob.glob(os.path.join(root, "nvidia", "*", "lib")):
            if os.path.isdir(libdir):
                dirs.append(libdir)
        for libdir in glob.glob(os.path.join(root, "nvidia", "**", "lib"), recursive=True):
            if os.path.isdir(libdir):
                dirs.append(libdir)
    # 3) Fallback: locate by installed distributions metadata
    for dist_name in ["nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12", "nvidia-nccl-cu12"]:
        try:
            dist = importlib_metadata.distribution(dist_name)
            dist_root = str(dist.locate_file(""))
            for libdir in glob.glob(os.path.join(dist_root, "nvidia", "*", "lib")):
                if os.path.isdir(libdir):
                    dirs.append(libdir)
        except Exception:
            continue
    # De-duplicate while preserving order
    return list(dict.fromkeys(dirs))

def _find_pip_nccl() -> Optional[str]:
    """libnccl.so.2 shipped by a pip nvidia-nccl-* wheel, if installed."""
    try:
        spec = importlib.util.find_spec("nvidia.nccl")
    except Exception:
        return None
    if spec is None or spec.submodule_search_locations is None:
        return None
    for root in spec.submodule_search_locations:
        candidate = os.path.join(root, "lib", "libnccl.so.2")
        if os.path.isfile(candidate):
            return candidate
    return None

def _preload_cuda_runtime_dependencies() -> Dict[str, Any]:
    # Try system runtime first. If a machine only has pip nvidia-* packages,
    # the fallback search below will preload those shared libraries.
    diagnostics = {
        "lib_dirs": [],
        "loaded": [],
        "failed": [],
        "unresolved": [],
    }
    base_names = [
        "libcudart.so.12",
        "libcublas.so.12",
        "libcublasLt.so.12",
        "libnccl.so.2",
    ]
    unresolved = set(base_names)
    # NCCL: prefer the pip wheel (nvidia-nccl-*) when present. That is the copy
    # torch links against; all libnccl.so.2 share one SONAME, so whichever is
    # loaded first with RTLD_GLOBAL wins for the whole process. Preloading an
    # older system NCCL first makes a later `import torch` fail with
    # "undefined symbol: ncclCommWindowDeregister" (transformers imports torch
    # to load tokenizers), and the HF tokenizer silently falls back.
    pip_nccl = _find_pip_nccl()
    if pip_nccl is not None:
        try:
            _load_library(pip_nccl)
            diagnostics["loaded"].append(pip_nccl)
            unresolved.discard("libnccl.so.2")
        except Exception as e:
            diagnostics["failed"].append(f"{pip_nccl}: {e}")
            pip_nccl = None
    for libname in [
        "libcuda.so.1",
        "libcudart.so.12", "libcudart.so",
        "libcublasLt.so.12", "libcublasLt.so",
        "libcublas.so.12", "libcublas.so",
        "libnccl.so.2", "libnccl.so",
    ]:
        if pip_nccl is not None and libname.startswith("libnccl.so"):
            continue
        try:
            _load_library(libname)
            diagnostics["loaded"].append(libname)
            if libname.startswith("libcudart.so.12"):
                unresolved.discard("libcudart.so.12")
            elif libname.startswith("libcublasLt.so.12"):
                unresolved.discard("libcublasLt.so.12")
            elif libname.startswith("libcublas.so.12"):
                unresolved.discard("libcublas.so.12")
            elif libname.startswith("libnccl.so.2"):
                unresolved.discard("libnccl.so.2")
        except Exception as e:
            diagnostics["failed"].append(f"{libname}: {e}")
            continue

    if not unresolved:
        diagnostics["unresolved"] = sorted(unresolved)
        return diagnostics

    lib_dirs = _discover_nvidia_lib_dirs()
    diagnostics["lib_dirs"] = lib_dirs
    attempted_failures = set()
    # Dependency chain may require multiple passes (e.g. load libcublasLt first,
    # then libcublas can be loaded in a later pass).
    while unresolved:
        progressed = False
        for libdir in lib_dirs:
            for base in list(unresolved):
                for libpath in sorted(glob.glob(os.path.join(libdir, f"{base}*")), reverse=True):
                    try:
                        _load_library(libpath)
                        diagnostics["loaded"].append(libpath)
                        unresolved.discard(base)
                        progressed = True
                        break
                    except Exception as e:
                        fail_key = f"{libpath}: {e}"
                        if fail_key not in attempted_failures:
                            diagnostics["failed"].append(fail_key)
                            attempted_failures.add(fail_key)
                        continue
        if not progressed:
            break
    diagnostics["unresolved"] = sorted(unresolved)
    return diagnostics

if platform.system() == 'Windows':
    fastllm_lib = ctypes.CDLL(os.path.join(os.path.split(os.path.realpath(__file__))[0], "fastllm_tools.dll"), winmode=0)
elif platform.system() == 'Darwin':
    fastllm_lib = ctypes.cdll.LoadLibrary(os.path.join(os.path.split(os.path.realpath(__file__))[0], "libfastllm_tools.dylib"))
else:
    succ = False
    for extraLibName in ["libnuma.so.1"]:
        try:
            _load_library(os.path.join(os.path.split(os.path.realpath(__file__))[0], extraLibName))
            print("Load", extraLibName)
        except:
            continue
    preload_diagnostics = _preload_cuda_runtime_dependencies()
    load_errors = []
    for libname in ["libfastllm_tools.so", "libfastllm_tools-cu11.so", "libfastllm_tools-cpu.so"]:
        try:
            fastllm_lib = _load_library(os.path.join(os.path.split(os.path.realpath(__file__))[0], libname))
            if libname == "libfastllm_tools-cpu.so" and load_errors and any(
                os.path.isfile(os.path.join(os.path.dirname(os.path.realpath(__file__)), name))
                for name in ("libfastllm_tools.so", "libfastllm_tools-cu11.so")
            ):
                print("Warning: CUDA library loading failed; running with CPU fallback. "
                      + "; ".join(load_errors), file=sys.stderr)
            print("Load", libname)
            succ = True
            break
        except OSError as e:
            load_errors.append(f"{libname}: {e}")
            continue
        except Exception as e:
            # e.g. Error loading libfastllm_tools.so: /root/anaconda3/envs/ftllm/bin/../lib/libstdc++.so.6: version `GLIBCXX_3.4.32' not found (required by /root/anaconda3/envs/ftllm/lib/python3.12/site-packages/ftllm/libfastllm_tools.so)
            print(f"Error loading {libname}: {e}")
            load_errors.append(f"{libname}: {e}")
            continue
    if (not(succ)):
        if len(load_errors) > 0:
            print("FastLLM load errors:")
            for err in load_errors:
                print(" -", err)
            # Debug logs for CUDA/NCCL runtime probing (enable when troubleshooting).
            # print("FastLLM loader debug:")
            # lib_dirs = preload_diagnostics.get("lib_dirs", [])
            # if len(lib_dirs) > 0:
            #     print(" - discovered nvidia lib dirs:")
            #     for p in lib_dirs:
            #         print("   *", p)
            # else:
            #     print(" - discovered nvidia lib dirs: (none)")
            # unresolved = preload_diagnostics.get("unresolved", [])
            # if len(unresolved) > 0:
            #     print(" - unresolved runtime libs:", ", ".join(unresolved))
            # loaded_libs = preload_diagnostics.get("loaded", [])
            # if len(loaded_libs) > 0:
            #     print(" - loaded runtime libs:")
            #     for p in loaded_libs:
            #         print("   *", p)
            # failed_libs = preload_diagnostics.get("failed", [])
            # if len(failed_libs) > 0:
            #     print(" - runtime load failures (first 10):")
            #     for err in failed_libs[:10]:
            #         print("   *", err)
            print("If CUDA/NCCL runtime is missing, try:")
            print("pip install -U nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-nccl-cu12")
        print("Load fastllm failed. (Try update glibc)")
        exit(0)

_MODEL_LOAD_PROGRESS_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_uint64,
)
_model_load_progress_callback_ref = None
_model_load_progress_handler = None

if hasattr(fastllm_lib, "set_model_load_progress_callback"):
    fastllm_lib.set_model_load_progress_callback.argtypes = [ctypes.c_void_p]
    fastllm_lib.set_model_load_progress_callback.restype = None

def _dispatch_model_load_progress(stage, current, total, completed_bytes, total_bytes):
    handler = _model_load_progress_handler
    if handler is None:
        return
    try:
        handler(
            stage.decode("utf-8", errors="replace") if stage else "",
            int(current),
            int(total),
            int(completed_bytes),
            int(total_bytes),
        )
    except Exception:
        logging.exception("Model load progress callback failed")

def set_model_load_progress_callback(callback):
    global _model_load_progress_callback_ref
    global _model_load_progress_handler

    native_setter = getattr(fastllm_lib, "set_model_load_progress_callback", None)
    if callback is None:
        if native_setter is not None:
            native_setter(None)
        _model_load_progress_handler = None
        _model_load_progress_callback_ref = None
        return

    _model_load_progress_handler = callback
    _model_load_progress_callback_ref = _MODEL_LOAD_PROGRESS_CALLBACK_TYPE(
        _dispatch_model_load_progress
    )
    if native_setter is not None:
        native_setter(ctypes.cast(_model_load_progress_callback_ref, ctypes.c_void_p))

def report_model_load_progress(stage, current = 0, total = 0,
                               completed_bytes = 0, total_bytes = 0):
    handler = _model_load_progress_handler
    if handler is not None:
        handler(stage, current, total, completed_bytes, total_bytes)

fastllm_lib.has_device.argtypes = [ctypes.c_char_p]
fastllm_lib.has_device.restype = ctypes.c_bool

fastllm_lib.disable_cuda_malloc.argtypes = []

if hasattr(fastllm_lib, "set_cuda_graph"):
    fastllm_lib.set_cuda_graph.argtypes = [ctypes.c_bool]
    fastllm_lib.set_cuda_graph.restype = None

fastllm_lib.export_llm_model_fromhf.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_bool, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]

fastllm_lib.create_llm_model.argtypes = [ctypes.c_char_p]
fastllm_lib.create_llm_model.restype = ctypes.c_int

fastllm_lib.create_llm_model_fromhf.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_char_p, ctypes.c_bool, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
fastllm_lib.create_llm_model_fromhf.restype = ctypes.c_int

if hasattr(fastllm_lib, "create_llm_model_fromhf_with_context"):
    fastllm_lib.create_llm_model_fromhf_with_context.argtypes = (
        fastllm_lib.create_llm_model_fromhf.argtypes + [ctypes.c_int, ctypes.c_char_p])
    fastllm_lib.create_llm_model_fromhf_with_context.restype = ctypes.c_int
    if hasattr(fastllm_lib, "create_llm_model_fromhf_with_projection"):
        fastllm_lib.create_llm_model_fromhf_with_projection.argtypes = (
            fastllm_lib.create_llm_model_fromhf_with_context.argtypes + [ctypes.c_bool, ctypes.c_int])
        fastllm_lib.create_llm_model_fromhf_with_projection.restype = ctypes.c_int
    if hasattr(fastllm_lib, "create_pd_prefill_model_fromhf_with_context"):
        fastllm_lib.create_pd_prefill_model_fromhf_with_context.argtypes = fastllm_lib.create_llm_model_fromhf_with_context.argtypes
        fastllm_lib.create_pd_prefill_model_fromhf_with_context.restype = ctypes.c_int
    fastllm_lib.get_llm_context_result.argtypes = []
    fastllm_lib.get_llm_context_result.restype = ctypes.c_char_p
    fastllm_lib.get_llm_context_config.argtypes = [ctypes.c_int]
    fastllm_lib.get_llm_context_config.restype = ctypes.c_char_p

fastllm_lib.create_llm_model_fromhf_with_config.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_char_p]
fastllm_lib.create_llm_model_fromhf_with_config.restype = ctypes.c_int

fastllm_lib.create_llm_model_from_gguf.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
fastllm_lib.create_llm_model_from_gguf.restype = ctypes.c_int

if hasattr(fastllm_lib, "create_llm_model_from_gguf_with_context"):
    fastllm_lib.create_llm_model_from_gguf_with_context.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_char_p]
    fastllm_lib.create_llm_model_from_gguf_with_context.restype = ctypes.c_int

if hasattr(fastllm_lib, "create_llm_model_from_gguf_with_mtp"):
    fastllm_lib.create_llm_model_from_gguf_with_mtp.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    fastllm_lib.create_llm_model_from_gguf_with_mtp.restype = ctypes.c_int

if hasattr(fastllm_lib, "create_llm_model_from_gguf_with_mmproj"):
    fastllm_lib.create_llm_model_from_gguf_with_mmproj.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    fastllm_lib.create_llm_model_from_gguf_with_mmproj.restype = ctypes.c_int

fastllm_lib.create_llm_tokenizer_fromhf.argtypes = [ctypes.c_char_p]
fastllm_lib.create_llm_tokenizer_fromhf.restype = ctypes.c_int

fastllm_lib.add_eos_token.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]

fastllm_lib.token_decode.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
fastllm_lib.token_decode.restype = ctypes.c_int

fastllm_lib.token_encode_string.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
fastllm_lib.token_encode_string.restype = ctypes.c_int

fastllm_lib.launch_response_llm_model.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                                  ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_float, ctypes.c_int,
                                                  ctypes.c_float, ctypes.c_float, ctypes.c_bool,
                                                  ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
fastllm_lib.launch_response_llm_model.restype = ctypes.c_int

if hasattr(fastllm_lib, "enable_dfly2_llm_model"):
    fastllm_lib.enable_dfly2_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]
    fastllm_lib.enable_dfly2_llm_model.restype = ctypes.c_bool

if hasattr(fastllm_lib, "launch_response_clover_llm_model"):
    fastllm_lib.launch_response_clover_llm_model.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p]
    fastllm_lib.launch_response_clover_llm_model.restype = ctypes.c_int
    fastllm_lib.configure_clover_llm_model.argtypes = [ctypes.c_int, ctypes.c_char_p]
    fastllm_lib.configure_clover_llm_model.restype = ctypes.c_bool
    fastllm_lib.get_clover_error.argtypes = []
    fastllm_lib.get_clover_error.restype = ctypes.c_char_p

if hasattr(fastllm_lib, "prepare_inkling_image_prompt"):
    fastllm_lib.prepare_inkling_image_prompt.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    fastllm_lib.prepare_inkling_image_prompt.restype = ctypes.c_int

fastllm_lib.launch_response_llm_model_multimodal.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                                            ctypes.c_char_p, ctypes.c_void_p, 
                                                            ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_float, ctypes.c_int,
                                                            ctypes.c_float, ctypes.c_float, ctypes.c_bool,
                                                            ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
fastllm_lib.launch_response_llm_model_multimodal.restype = ctypes.c_int
if hasattr(fastllm_lib, "get_multimodal_request_error"):
    fastllm_lib.get_multimodal_request_error.argtypes = [ctypes.c_int]
    fastllm_lib.get_multimodal_request_error.restype = ctypes.c_char_p

    def _check_multimodal_handle(result, func, args):
        if result < 0:
            raise ValueError(fastllm_lib.get_llm_context_result().decode("utf-8", errors="replace"))
        return result

    fastllm_lib.launch_response_llm_model_multimodal.errcheck = _check_multimodal_handle


fastllm_lib.add_cache_llm_model.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

fastllm_lib.fetch_response_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]
fastllm_lib.fetch_response_llm_model.restype = ctypes.c_int

fastllm_lib.fetch_response_tokens_batch_llm_model.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int
]
fastllm_lib.fetch_response_tokens_batch_llm_model.restype = ctypes.c_int

fastllm_lib.fetch_response_tokens_batch_with_statistics_llm_model.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.POINTER(ctypes.c_int)
]
fastllm_lib.fetch_response_tokens_batch_with_statistics_llm_model.restype = ctypes.c_int

fastllm_lib.fetch_response_logits_llm_model.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
fastllm_lib.fetch_response_logits_llm_model.restype = ctypes.c_int

fastllm_lib.response_str_llm_model.argtypes = [ctypes.c_int, ctypes.c_char_p,
                                               ctypes.c_int, ctypes.c_bool, ctypes.c_float, ctypes.c_int,
                                               ctypes.c_float, ctypes.c_float, ctypes.c_bool]
fastllm_lib.response_str_llm_model.restype = ctypes.c_char_p

fastllm_lib.launch_response_str_llm_model.argtypes = [ctypes.c_int, ctypes.c_char_p,
                                                     ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_float, ctypes.c_int,
                                                     ctypes.c_float, ctypes.c_float, ctypes.c_bool,
                                                     ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
fastllm_lib.launch_response_str_llm_model.restype = ctypes.c_int

for _launch_name in ("launch_response_llm_model", "launch_response_str_llm_model"):
    if hasattr(fastllm_lib, _launch_name + "_with_session"):
        _old_launch = getattr(fastllm_lib, _launch_name)
        _new_launch = getattr(fastllm_lib, _launch_name + "_with_session")
        _new_launch.argtypes = _old_launch.argtypes + [ctypes.c_char_p]
        _new_launch.restype = ctypes.c_int

fastllm_lib.fetch_response_str_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]
fastllm_lib.fetch_response_str_llm_model.restype = ctypes.c_char_p

fastllm_lib.can_fetch_response_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]
fastllm_lib.can_fetch_response_llm_model.restype = ctypes.c_bool

fastllm_lib.get_response_statistics_llm_model.argtypes = [
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int)
]
fastllm_lib.get_response_statistics_llm_model.restype = ctypes.c_bool

_get_response_observation = getattr(
    fastllm_lib, "get_response_observation_llm_model", None)
if _get_response_observation is not None:
    _get_response_observation.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.c_char_p, ctypes.c_int]
    _get_response_observation.restype = ctypes.c_bool

_register_request_observation = getattr(
    fastllm_lib, "register_request_observation_llm_model", None)
if _register_request_observation is not None:
    _register_request_observation.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
    _register_request_observation.restype = None

_unregister_request_observation = getattr(
    fastllm_lib, "unregister_request_observation_llm_model", None)
if _unregister_request_observation is not None:
    _unregister_request_observation.argtypes = [ctypes.c_int, ctypes.c_int]
    _unregister_request_observation.restype = None

_unregister_request_observation_by_id = getattr(
    fastllm_lib, "unregister_request_observation_by_id_llm_model", None)
if _unregister_request_observation_by_id is not None:
    _unregister_request_observation_by_id.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
    _unregister_request_observation_by_id.restype = None
_unregister_request_observation_checked = getattr(
    fastllm_lib, "unregister_request_observation_checked_llm_model", None)
if _unregister_request_observation_checked is not None:
    _unregister_request_observation_checked.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
    _unregister_request_observation_checked.restype = None

_get_request_status = getattr(fastllm_lib, "get_request_status_llm_model", None)
if _get_request_status is not None:
    _get_request_status.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                                    ctypes.c_void_p, ctypes.c_int]
    _get_request_status.restype = ctypes.c_bool

_get_request_diagnostics = getattr(fastllm_lib, "get_request_diagnostics_llm_model", None)
if _get_request_diagnostics is not None:
    _get_request_diagnostics.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                                        ctypes.c_void_p, ctypes.c_int]
    _get_request_diagnostics.restype = ctypes.c_bool

_next_observation_seq = getattr(fastllm_lib, "next_fastllm_observation_seq", None)
if _next_observation_seq is not None:
    _next_observation_seq.argtypes = []
    _next_observation_seq.restype = ctypes.c_ulonglong

fastllm_lib.abort_response_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]

fastllm_lib.make_history_llm_model.argtype = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
fastllm_lib.make_history_llm_model.restype = ctypes.c_char_p

fastllm_lib.make_input_llm_model.argtype = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p]
fastllm_lib.make_input_llm_model.restype = ctypes.c_char_p

fastllm_lib.add_tokenizer_word_llm_model.argtype = [ctypes.c_int, ctypes.c_char_p, ctypes.c_float, ctypes.c_int]

fastllm_lib.set_special_tokens_llm_model.argtype = [ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

fastllm_lib.set_device_map.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
fastllm_lib.set_moe_device_map.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
fastllm_lib.set_layered_moe_device_map.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
fastllm_lib.set_moe_device_layers.argtypes = [ctypes.c_int]
fastllm_lib.set_ngram_device.argtypes = [ctypes.c_char_p]
fastllm_lib.set_moe_cuda_cache.argtypes = [ctypes.c_uint64]
if hasattr(fastllm_lib, "set_moe_cache_policy"):
    fastllm_lib.set_moe_cache_policy.argtypes = [
        ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_bool]
    fastllm_lib.set_moe_cache_policy.restype = ctypes.c_bool
if hasattr(fastllm_lib, "fastllm_moe_cuda_cache_stats"):
    fastllm_lib.fastllm_moe_cuda_cache_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_bool]
    fastllm_lib.fastllm_moe_cuda_cache_stats.restype = ctypes.c_bool
fastllm_lib.set_moe_cpu_cache.argtypes = [ctypes.c_uint64]
fastllm_lib.get_disk_moe_cache_stats.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
if hasattr(fastllm_lib, "get_disk_moe_cache_stats_v2"):
    fastllm_lib.get_disk_moe_cache_stats_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int]
    fastllm_lib.get_disk_moe_cache_stats_v2.restype = ctypes.c_int

fastllm_lib.apply_chat_template.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
fastllm_lib.apply_chat_template.restype = ctypes.c_char_p

fastllm_lib.supports_kvmem_prefix_cache_llm_model.argtypes = [ctypes.c_int]
fastllm_lib.supports_kvmem_prefix_cache_llm_model.restype = ctypes.c_bool
fastllm_lib.set_kvmem_llm_model.argtypes = (
    [ctypes.c_int, ctypes.c_bool] + [ctypes.c_int] * 6 + [ctypes.c_uint64, ctypes.c_int])
fastllm_lib.set_kvmem_llm_model.restype = ctypes.c_char_p
if hasattr(fastllm_lib, "set_kvmem_llm_model_v2"):
    fastllm_lib.set_kvmem_llm_model_v2.argtypes = fastllm_lib.set_kvmem_llm_model.argtypes + [ctypes.c_int]
    fastllm_lib.set_kvmem_llm_model_v2.restype = ctypes.c_char_p

fastllm_lib.set_kv_cache_limit_llm_model.argtypes = [ctypes.c_int, ctypes.c_int64]

fastllm_lib.set_max_batch_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]

fastllm_lib.get_max_batch_llm_model.argtypes = [ctypes.c_int]
fastllm_lib.get_max_batch_llm_model.restype = ctypes.c_int

fastllm_lib.set_max_context_length_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]
fastllm_lib.set_max_context_length_llm_model.restype = ctypes.c_int

fastllm_lib.get_kv_cache_token_limit_llm_model.argtypes = [ctypes.c_int]
fastllm_lib.get_kv_cache_token_limit_llm_model.restype = ctypes.c_int

if hasattr(fastllm_lib, "get_chunked_prefill_size_llm_model"):
    fastllm_lib.get_chunked_prefill_size_llm_model.argtypes = [ctypes.c_int]
    fastllm_lib.get_chunked_prefill_size_llm_model.restype = ctypes.c_int
fastllm_lib.set_chunked_prefill_size_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]
fastllm_lib.set_prefill_batching_llm_model.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
fastllm_lib.set_prefill_batching_llm_model.restype = ctypes.c_bool
if hasattr(fastllm_lib, "set_prefill_coalescing_llm_model"):
    fastllm_lib.set_prefill_coalescing_llm_model.argtypes = [ctypes.c_int] * 6
    fastllm_lib.set_prefill_coalescing_llm_model.restype = ctypes.c_bool

if hasattr(fastllm_lib, "set_kv_admission_reserve_llm_model"):
    fastllm_lib.set_kv_admission_reserve_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]
    fastllm_lib.set_kv_admission_reserve_llm_model.restype = ctypes.c_bool
if hasattr(fastllm_lib, "set_prefill_scheduling_llm_model"):
    fastllm_lib.set_prefill_scheduling_llm_model.argtypes = [ctypes.c_int, ctypes.c_bool,
        ctypes.c_int, ctypes.c_bool, ctypes.c_int, ctypes.c_int]
    fastllm_lib.set_prefill_scheduling_llm_model.restype = ctypes.c_bool

if hasattr(fastllm_lib, "set_model_indexer_compute_dtype"):
    fastllm_lib.set_model_indexer_compute_dtype.argtypes = [ctypes.c_int, ctypes.c_char_p]
    fastllm_lib.set_model_indexer_compute_dtype.restype = ctypes.c_char_p

fastllm_lib.set_model_indexer_dtype.argtypes = [ctypes.c_int, ctypes.c_char_p]
fastllm_lib.set_model_indexer_dtype.restype = None
if hasattr(fastllm_lib, "set_model_indexer_tp_storage"):
    fastllm_lib.set_model_indexer_tp_storage.argtypes = [ctypes.c_int, ctypes.c_char_p]
    fastllm_lib.set_model_indexer_tp_storage.restype = None
fastllm_lib.set_model_kv_cache_dtype.argtypes = [ctypes.c_int, ctypes.c_char_p]

fastllm_lib.set_verbose_llm_model.argtypes = [ctypes.c_int, ctypes.c_bool]

fastllm_lib.warmup_llm_model.argtypes = [ctypes.c_int]
fastllm_lib.warmup_llm_model.restype = ctypes.c_char_p
if hasattr(fastllm_lib, "warmup_pd_prefill_llm_model"):
    fastllm_lib.warmup_pd_prefill_llm_model.argtypes = [ctypes.c_int]
    fastllm_lib.warmup_pd_prefill_llm_model.restype = ctypes.c_char_p
if hasattr(fastllm_lib, "configure_attention_parallel_llm_model"):
    fastllm_lib.configure_attention_parallel_llm_model.argtypes = [ctypes.c_int, ctypes.c_int]
    fastllm_lib.configure_attention_parallel_llm_model.restype = ctypes.c_char_p

fastllm_lib.get_max_input_len_llm_model.argtypes = [ctypes.c_int]
fastllm_lib.get_max_input_len_llm_model.restype = ctypes.c_int

fastllm_lib.get_struct_llm_model.argtypes = [ctypes.c_int]
fastllm_lib.get_struct_llm_model.restype = ctypes.c_char_p

fastllm_lib.get_type_llm_model.argtypes = [ctypes.c_int]
fastllm_lib.get_type_llm_model.restype = ctypes.c_char_p

fastllm_lib.embedding_sentence.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_bool, ctypes.POINTER(ctypes.c_int)]
fastllm_lib.embedding_sentence.restype = ctypes.POINTER(ctypes.c_float)

fastllm_lib.embedding_tokens.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_bool, ctypes.POINTER(ctypes.c_int)]
fastllm_lib.embedding_tokens.restype = ctypes.POINTER(ctypes.c_float)

fastllm_lib.reranker_compute_score.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
fastllm_lib.reranker_compute_score.restype = ctypes.POINTER(ctypes.c_float)

fastllm_lib.t2s_decode.argtypes = [ctypes.c_char_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p, 
    ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), 
    ctypes.POINTER(ctypes.c_int64), 
    ctypes.POINTER(ctypes.c_float)]
fastllm_lib.t2s_decode.restype = ctypes.POINTER(ctypes.c_int64)

fastllm_data_type_dict = {
    "": 0,
    "auto": 100003,
    "int2g": 11,
    "int4g": 9,
    "int4": 8,
    "int8": 3,
    "float16": 7,
    "fp16": 7,
    "half": 7,
    "bfloat16": 1,
    "bf16": 1,
    "float32": 0,
    "fp8": 10,
    "float8": 10,
    "fp8_e4m3": 10,
}

def export_llm_model_fromhf(path : str,
                            output : str,
                            dtype : str = "float16",
                            moe_dtype : str = "",
                            lora: str = "",
                            dtype_config: str = ""):
    if (dtype == "auto"):
        dtype = "float16"

    int4g_groupcnt = 128;
    if ((dtype.startswith("int4g") or dtype.startswith("int2g")) and len(dtype) > 5):
        try:
            int4g_groupcnt = int(dtype[5:])
            dtype = dtype[:5]
        except:
            print("dtype should be like \"int4g256\"")
            exit(0)
    if (dtype not in fastllm_data_type_dict):
        print("dtype should be one of ", list(fastllm_data_type_dict.keys()))
        exit(0)

    moe_int4g_groupcnt = 128
    use_moe_dtype = False
    if (moe_dtype != ""):
        if ((moe_dtype.startswith("int4g") or moe_dtype.startswith("int2g")) and len(moe_dtype) > 5):
            try:
                moe_int4g_groupcnt = int(moe_dtype[5:])
                moe_dtype = moe_dtype[:5]
            except:
                print("dtype should be like \"int4g256\"")
                exit(0)
        if (moe_dtype not in fastllm_data_type_dict):
            print("moe_dtype should be one of ", list(fastllm_data_type_dict.keys()))
            exit(0)
        use_moe_dtype = True
    
    if (dtype_config != "" and os.path.exists(dtype_config)):
        with open(dtype_config, "r", encoding="utf-8") as file:
            dtype_config = file.read()

    fastllm_lib.export_llm_model_fromhf(path.encode(), fastllm_data_type_dict[dtype], int4g_groupcnt, lora.encode(), output.encode(), 
                                        use_moe_dtype, fastllm_data_type_dict[moe_dtype], moe_int4g_groupcnt, dtype_config.encode());

def softmax(a):
    max_value = a[0]
    for i in a:
        max_value = max(max_value, i)
    sum = 0.0
    for i in range(len(a)):
        a[i] = math.exp(a[i] - max_value)
        sum += a[i]
    for i in range(len(a)):
        a[i] /= sum

def has_device(device_type: str) -> bool:
    return fastllm_lib.has_device(device_type.encode())

def set_cpu_threads(threads: int):
    fastllm_lib.set_cpu_threads(threads);

def get_cpu_threads() -> int:
    return fastllm_lib.get_cpu_threads();

def print_ins_info():
    fastllm_lib.print_cpu_ins();

def set_cpu_kvcache(cpu_kvcache):
    fastllm_lib.set_kvcache_in_cpu(ctypes.c_bool(cpu_kvcache));

def get_cpu_kvcache():
    return fastllm_lib.get_kvcache_in_cpu();

def set_cpu_historycache(cpu_historycache):
    fastllm_lib.set_historycache_in_cpu(ctypes.c_bool(cpu_historycache));

def get_cpu_historycache():
    return fastllm_lib.get_historycache_in_cpu();

def set_cuda_embedding(cuda_embedding):
    fastllm_lib.set_cuda_embedding(ctypes.c_bool(cuda_embedding));

def set_cuda_graph(cuda_graph):
    native_setter = getattr(fastllm_lib, "set_cuda_graph", None)
    if native_setter is None:
        return False
    native_setter(ctypes.c_bool(cuda_graph))
    return True

def set_cuda_slab(mb: int):
    fastllm_lib.set_cuda_slab(ctypes.c_int(mb));

def set_moe_cuda_cache(bytes_: int, device_bytes=None):
    """Set cache budgets before loading; a scalar call clears device overrides."""
    bytes_ = int(bytes_)
    if bytes_ < 0 or bytes_ > (1 << 64) - 1:
        raise ValueError("MoE CUDA cache size must fit in uint64")
    budgets = {} if device_bytes is None else {int(d): int(b) for d, b in device_bytes.items()}
    if any(d < 0 or d > (1 << 31) - 1 or b < 0 or b > bytes_ for d, b in budgets.items()):
        raise ValueError("Per-device cache budgets must be nonnegative and within the scalar ceiling")
    setter = getattr(fastllm_lib, "set_moe_cuda_cache_device", None)
    if budgets and setter is None:
        raise RuntimeError("Per-device cache planning requires a matching native library")
    fastllm_lib.set_moe_cuda_cache(ctypes.c_uint64(bytes_))
    if budgets:
        setter.argtypes = [ctypes.c_int, ctypes.c_uint64]
        setter.restype = None
        for device, budget in budgets.items():
            setter(device, budget)

def get_cuda_memory_info(device: int):
    """Return free/total CUDA bytes for a visible ordinal, or fail closed."""
    query = getattr(fastllm_lib, "get_cuda_memory_info", None)
    if query is None:
        raise RuntimeError("Hybrid auto requires a matching native library")
    query.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
    query.restype = ctypes.c_bool
    values = (ctypes.c_uint64 * 2)()
    if not query(int(device), values):
        raise RuntimeError("Cannot measure memory on CUDA device %d" % device)
    return {"free": int(values[0]), "total": int(values[1])}

def cuda_supports_compact_nvfp4_moe(device: int):
    query = getattr(fastllm_lib, "cuda_supports_compact_nvfp4_moe", None)
    if query is None:
        return False
    query.argtypes = [ctypes.c_int]
    query.restype = ctypes.c_bool
    return bool(query(device))

def set_moe_cache_policy(*, half_life=128., update_interval=1, max_replacements=96,
                         max_bytes=0, min_heat=1., margin=1., factor=1.,
                         min_residence=0, prefill_prior=0., rank_by_bytes=False):
    """Configure GGUF/NVFP4/FP8 hybrid decode admission before model loading.

    Counts and byte limits apply per device/update, across all layers. max_bytes=0
    imposes no byte cap; max_replacements=0 disables decode admission.
    One decode step may verify several speculative tokens. half_life=0 disables
    decay. prefill_prior weights rescaled prompt heat and
    does not discard resident payloads. Existing cache policies keep their config.
    """
    for name, value, minimum in (("update_interval", update_interval, 1),
                                  ("max_replacements", max_replacements, 0),
                                  ("min_residence", min_residence, 0)):
        if not isinstance(value, int) or not minimum <= value <= (1 << 31) - 1:
            raise ValueError(f"{name} must be an integer in [{minimum}, 2147483647]")
    if not isinstance(max_bytes, int) or not 0 <= max_bytes <= (1 << 64) - 1:
        raise ValueError("max_bytes must fit in uint64")
    for name, value, minimum in (("half_life", half_life, 0), ("min_heat", min_heat, 0),
                                  ("margin", margin, 0), ("factor", factor, 1),
                                  ("prefill_prior", prefill_prior, 0)):
        if not math.isfinite(value) or value < minimum:
            raise ValueError(f"{name} must be finite and >= {minimum}")
    if prefill_prior > 1:
        raise ValueError("prefill_prior must be in [0, 1]")
    native = getattr(fastllm_lib, "set_moe_cache_policy", None)
    if native is None:
        raise RuntimeError("MoE cache policy configuration requires an updated native library")
    if not native(half_life, update_interval, max_replacements, max_bytes,
                  min_heat, margin, factor, min_residence, prefill_prior, rank_by_bytes):
        raise ValueError("Invalid MoE cache policy configuration")

def get_moe_cuda_cache_stats(device: int = 0, reset: bool = False):
    """Synchronize a CUDA device and read expert-cache query counters outside inference timing.

    Hits/misses include GPU-assigned queries and prefetch, excluding CPU-only
    routes. Use get_moe_cuda_cache_route_stats for full hybrid route residency.
    Reset clears these query counters only; cached weights and LRU residency are retained.
    Byte and slot counts cover all prepared expert tables on the selected device.
    """
    query = getattr(fastllm_lib, "fastllm_moe_cuda_cache_stats", None)
    if query is None:
        raise RuntimeError("GPU expert-cache statistics require an updated CUDA build")
    values = (ctypes.c_uint64 * 5)()
    if not query(int(device), values, bool(reset)):
        raise RuntimeError("Could not read GPU expert-cache statistics")
    result = dict(zip(("hits", "misses", "payload_bytes", "slots", "records"), values))
    routes = result["hits"] + result["misses"]
    result["hit_rate"] = result["hits"] / routes if routes else None
    return result

def get_moe_cuda_cache_route_stats(device: int = 0, phase: str = None):
    """Read cumulative hybrid expert-route counters between requests.

    Residency is measured across all routed experts before CPU/GPU dispatch,
    excluding prefetch lookups. Includes draft and small-prefill calls through
    the hybrid backend; grouped prefill, multi-GPU EP and pure-GPU mode are
    not counted. Optional phase: decode, verify, draft, small_prefill. Phase
    attribution requires explicit model scopes; untagged calls and deferred
    cache admissions are excluded. Host inference must be idle; this also
    synchronizes the GPU.
    Subtract snapshots for per-request counts; cache and scheduler are retained.
    """
    phases = {"decode": 0, "verify": 1, "draft": 2, "small_prefill": 3}
    if phase is not None and phase not in phases:
        raise ValueError("Unknown MoE route phase: " + str(phase))
    query = getattr(fastllm_lib, "fastllm_moe_cuda_cache_phase_stats" if phase is not None else
                    "fastllm_moe_cuda_cache_route_stats", None)
    if query is None:
        raise RuntimeError("Full-route expert-cache statistics require an updated CUDA build")
    query.argtypes = [ctypes.c_int] + ([ctypes.c_int] if phase is not None else []) + [ctypes.POINTER(ctypes.c_uint64)]
    query.restype = ctypes.c_bool
    values = (ctypes.c_uint64 * 8)()
    args = [int(device)] + ([phases[phase]] if phase is not None else []) + [values]
    if not query(*args):
        raise RuntimeError("Could not read full-route expert-cache statistics")
    result = dict(zip(("calls", "routes", "resident_routes", "nonresident_routes",
                       "gpu_routes", "cpu_routes", "resident_gpu_routes", "prefetched_experts"), values))
    routes = result["routes"]
    result["hit_rate"] = result["resident_routes"] / routes if routes else None
    result["gpu_fraction"] = result["gpu_routes"] / routes if routes else None
    return result

def get_moe_cuda_cache_prefill_stats(device: int = 0):
    """Read native host-prefill cache transport counts between requests.

    Includes direct resident aliases and on-device restoration of shared NUMA
    layouts. Grouped GGUF has a separate path and is not included. Reused bytes
    count host uploads avoided; temporary on-device conversion is not a hit
    penalty. Synchronizes the device; subtract snapshots without resetting.
    """
    query = getattr(fastllm_lib, "fastllm_moe_cuda_cache_prefill_stats", None)
    if query is None:
        raise RuntimeError("Prefill cache statistics require an updated CUDA build")
    query.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
    query.restype = ctypes.c_bool
    values = (ctypes.c_uint64 * 8)()
    if not query(int(device), values):
        raise RuntimeError("Could not read prefill cache statistics")
    return dict(zip(("calls", "gpu_experts", "gpu_routes", "resident_experts", "resident_routes",
                     "reused_bytes", "uploaded_bytes", "admitted_experts"), values))

def set_moe_cpu_cache(bytes_: int):
    bytes_ = int(bytes_)
    if bytes_ < 0 or bytes_ > (1 << 64) - 1:
        raise ValueError("MoE CPU cache size must fit in uint64")
    fastllm_lib.set_moe_cpu_cache(ctypes.c_uint64(bytes_))

def get_disk_moe_cache_stats():
    """Process-wide route counts, resident bytes and bounded cache workspace stats."""
    names = ("cpu_bytes", "cuda_bytes", "cpu_hits", "cuda_hits", "misses",
             "disk_bytes", "uploads", "cpu_evictions", "cuda_evictions",
             "cpu_cuda_overlap_bytes", "cuda_demotions", "cuda_demotion_bytes",
             "cpu_workspace_bytes", "cpu_buffer_reuses", "cpu_buffer_allocations",
             "cpu_reclaims", "async_maintenance",
             "cpu_buffer_mmaps", "cpu_buffer_munmaps", "cpu_buffer_splits", "cpu_buffer_coalesces",
             "canonical_promotion_checks", "canonical_promotion_rejects", "canonical_residence_rejects",
             "canonical_upload_bytes", "canonical_upload_us", "canonical_download_us",
             "decode_handoff_d2h_copies", "decode_handoff_d2h_bytes", "decode_handoff_wait_us",
             "decode_output_h2d_copies", "decode_output_h2d_bytes",
             "resident_readback_copies", "resident_readback_bytes", "resident_readback_wait_us")
    if hasattr(fastllm_lib, "get_disk_moe_cache_stats_v2"):
        values = (ctypes.c_uint64 * len(names))()
        count = fastllm_lib.get_disk_moe_cache_stats_v2(values, len(names))
        return dict(zip(names[:count], values))
    values = (ctypes.c_uint64 * 9)()
    fastllm_lib.get_disk_moe_cache_stats(values)
    return dict(zip(names[:9], values))

def disable_cuda_malloc():
    fastllm_lib.disable_cuda_malloc();

def set_enable_amx(enable_amx):
    fastllm_lib.set_enable_amx(ctypes.c_bool(enable_amx));

def set_max_tokens(max_tokens):
    fastllm_lib.set_max_tokens(ctypes.c_int(max_tokens));

def set_page_size(page_size):
    fastllm_lib.set_page_size(ctypes.c_int(page_size));

def set_gpu_mem_ratio(ratio):
    fastllm_lib.set_gpu_mem_ratio(ctypes.c_float(ratio));

def set_cuda_shared_expert(cuda_shared_expert):
    fastllm_lib.set_cuda_shared_expert(ctypes.c_bool(cuda_shared_expert));

def set_cpu_low_mem(low_mem):
    fastllm_lib.set_cpu_low_mem(ctypes.c_bool(low_mem));

def get_cpu_low_mem():
    return fastllm_lib.get_cpu_low_mem();

def set_device_map(device_map, is_moe = False):
    devices = [];
    values = [];
    if (isinstance(device_map, str)):
        devices.append(device_map);
        values.append(1);
    elif (isinstance(device_map, list)):
        devices = [str(x) for x in device_map];
        values = [1 for x in device_map];
    elif (isinstance(device_map, dict)):
        devices = [str(x) for x in device_map.keys()];
        values = [int(device_map[x]) for x in device_map.keys()];
    else:
        print("set_device_map error.");
        return;
    device_str = ''.join(devices);
    device_len = [len(x) for x in devices];
    if (is_moe):
        fastllm_lib.set_moe_device_map(len(device_len),
                               (ctypes.c_int * len(device_len))(*device_len),
                               device_str.encode(),
                               (ctypes.c_int * len(values))(*values));
    else:
        fastllm_lib.set_device_map(len(device_len),
                               (ctypes.c_int * len(device_len))(*device_len),
                               device_str.encode(),
                               (ctypes.c_int * len(values))(*values));

def set_layered_moe_device_map(device_map):
    devices = [];
    values = [];
    if (isinstance(device_map, str)):
        devices.append(device_map);
        values.append(1);
    elif (isinstance(device_map, list)):
        devices = [str(x) for x in device_map];
        values = [1 for x in device_map];
    elif (isinstance(device_map, dict)):
        devices = [str(x) for x in device_map.keys()];
        values = [int(device_map[x]) for x in device_map.keys()];
    else:
        print("set_layered_moe_device_map error.");
        return;
    device_str = ''.join(devices);
    device_len = [len(x) for x in devices];
    fastllm_lib.set_layered_moe_device_map(len(device_len),
                           (ctypes.c_int * len(device_len))(*device_len),
                           device_str.encode(),
                           (ctypes.c_int * len(values))(*values));

def set_moe_device_layers(layers: int):
    fastllm_lib.set_moe_device_layers(ctypes.c_int(layers));

def set_ngram_device(device: str):
    fastllm_lib.set_ngram_device(str(device).encode())

def t2s_decode(safetensors_path, xy_pos, k_cache, v_cache, y, pe):
    bsz = xy_pos.shape[0]
    src_len = v_cache[0].shape[1]
    assert bsz == 1
    assert xy_pos.shape[1] == 1 and xy_pos.shape[2] == 512
    assert len(k_cache) == 24 and len(v_cache) == 24
    assert k_cache[0].shape[0] == bsz and k_cache[0].shape[1] == src_len and k_cache[0].shape[2] == 512
    assert y.shape[0] == bsz
    assert pe.shape[0] == 1 and pe.shape[1] == 4000 and pe.shape[2] == 512 

    y = y.cpu()
    pe_list = pe.view(4000 * 512).tolist();
    pe_p = (ctypes.c_float * len(pe_list))(*pe_list)
    kk = []
    k_cache_ct = []
    vv = []
    v_cache_ct = []
    for i in range(len(k_cache)):
        kk.append(k_cache[i].contiguous())
        vv.append(v_cache[i].contiguous())
        k_cache_ct.append(ctypes.cast(kk[-1].data_ptr(), ctypes.c_void_p))
        v_cache_ct.append(ctypes.cast(vv[-1].data_ptr(), ctypes.c_void_p))

    ret_c = fastllm_lib.t2s_decode(
        safetensors_path.encode(),
        src_len, y.shape[1], 
        ctypes.cast(xy_pos.data_ptr(), ctypes.c_void_p),
        (ctypes.c_void_p * len(k_cache_ct))(*k_cache_ct),
        (ctypes.c_void_p * len(v_cache_ct))(*v_cache_ct),
        ctypes.cast(y.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
        pe_p)
    num = ret_c[0];
    ret = []
    for i in range(num):
        ret.append(ret_c[i+1]);
    return ret

def from_hf(model,
            tokenizer = None,
            pre_prompt = None,
            user_role = None,
            bot_role = None,
            history_sep = None,
            dtype = "float16"):
    from ftllm import hf_model;
    return hf_model.create(model, tokenizer, pre_prompt = pre_prompt, user_role = user_role,
                           bot_role = bot_role, history_sep = history_sep, dtype = dtype);

class tokenizer:
    def __init__ (self, path : str,
                  id : int = -99999,
                  system_prompt : str = ""):
        self.systemp_prompt = system_prompt
        if (id != -99999):
            self.model = id
        else:
            if path.lower().endswith((".gguf", ".basalt")) and os.path.isfile(path):
                self.model = fastllm_lib.create_llm_tokenizer_fromhf(path.encode())
            elif os.path.isfile(path):
                self.model = fastllm_lib.create_llm_tokenizer(path.encode());
            elif os.path.isdir(path):
                self.model = fastllm_lib.create_llm_tokenizer_fromhf(path.encode());
            else:
                print("path error: ", path);
                exit(0)
        self.thread_local_obj = threading.local()
        self.tokenizer_decode_token_cache = None
    
    def apply_chat_template(
        self,
        conversation: Union[List[Dict[str, str]], List[List[Dict[str, str]]], "Conversation"],
        chat_template: Optional[str] = None,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        #padding: bool = False,
        #truncation: bool = False,
        #max_length: Optional[int] = None,
        #return_tensors: Optional[Union[str, TensorType]] = None,
        #return_dict: bool = False,
        #tokenizer_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Union[str, List[int], List[str], List[List[int]]]:
        if isinstance(conversation, (list, tuple)) and (
            isinstance(conversation[0], (list, tuple)) or hasattr(conversation[0], "messages")
        ):
            conversations = conversation
            is_batched = True
        else:
            conversations = [conversation]
            is_batched = False
        strs = []        
        for conversation in conversations:
            messages = []
            for it in conversation:
                if it["role"] == "system":
                    messages += ["system", it["content"]]
            for it in conversation:
                if it["role"] != "system":
                    messages += [it["role"], it["content"]]
            poss = []
            lens = []
            all = b''
            for i in range(len(messages)):
                messages[i] = messages[i].encode()
                all += messages[i]
                poss.append(0 if i == 0 else poss[-1] + lens[-1])
                lens.append(len(messages[i]))
            strs.append(fastllm_lib.apply_chat_template(self.model, all, len(messages), (ctypes.c_int * len(poss))(*poss), (ctypes.c_int * len(lens))(*lens)).decode())
        if (is_batched):
            return strs
        else:
            return strs[0]
        
    def encode(
        self,
        text: str,
        #text_pair: Optional[Union[TextInput, PreTokenizedInput, EncodedInput]] = None,
        #add_special_tokens: bool = True,
        #padding: Union[bool, str, PaddingStrategy] = False,
        #truncation: Union[bool, str, TruncationStrategy] = None,
        #max_length: Optional[int] = None,
        #stride: int = 0,
        #return_tensors: Optional[Union[str, TensorType]] = None,
        **kwargs,
    ) -> List[int]:
        content = text
        output_buffer_init_len = 1024
        if "tokenizer_encode_string__output_buffer" not in dir(self.thread_local_obj) or self.thread_local_obj.tokenizer_encode_string__output_buffer is None:
            self.thread_local_obj.tokenizer_encode_string__output_buffer = (ctypes.c_int * output_buffer_init_len)()

        buffer = self.thread_local_obj.tokenizer_encode_string__output_buffer
        buffer_len = len(buffer)
        result_len = fastllm_lib.token_encode_string(self.model, content.encode(), buffer_len, buffer)
        if result_len > buffer_len:
            if result_len > 10240:
                # 要处理的数据过长，使用一次性的buffer
                temp_buffer = (ctypes.c_int * result_len)()
                ret = fastllm_lib.token_encode_string(self.model, content.encode(), result_len, temp_buffer)
                return [i for i in temp_buffer]
            else:
                # 扩展buffer大小
                new_buffer_len = round(math.ceil(result_len / 1024.0)) * 1024
                buffer = (ctypes.c_int * new_buffer_len)()
                self.thread_local_obj.tokenizer_encode_string__output_buffer = buffer
                result_len = fastllm_lib.token_encode_string(self.model, content.encode(), new_buffer_len, buffer)

        return [buffer[i] for i in range(result_len)]

# copy from transformers
class GenerationConfig:
    def __init__(self, **kwargs):
        # Parameters that control the length of the output
        self.max_length = kwargs.pop("max_length", 20)
        self.max_new_tokens = kwargs.pop("max_new_tokens", 256)
        self.min_length = kwargs.pop("min_length", 0)
        self.min_new_tokens = kwargs.pop("min_new_tokens", None)
        self.early_stopping = kwargs.pop("early_stopping", False)
        self.max_time = kwargs.pop("max_time", None)
        self.stop_strings = kwargs.pop("stop_strings", None)

        # Parameters that control the generation strategy used
        self.do_sample = kwargs.pop("do_sample", False)
        self.num_beams = kwargs.pop("num_beams", 1)
        self.num_beam_groups = kwargs.pop("num_beam_groups", 1)
        self.penalty_alpha = kwargs.pop("penalty_alpha", None)
        self.use_cache = kwargs.pop("use_cache", True)

        # Parameters for manipulation of the model output logits
        self.temperature = kwargs.pop("temperature", 1.0)
        self.top_k = kwargs.pop("top_k", 1)
        self.top_p = kwargs.pop("top_p", 1.0)
        self.min_p = kwargs.pop("min_p", None)
        self.typical_p = kwargs.pop("typical_p", 1.0)
        self.epsilon_cutoff = kwargs.pop("epsilon_cutoff", 0.0)
        self.eta_cutoff = kwargs.pop("eta_cutoff", 0.0)
        self.diversity_penalty = kwargs.pop("diversity_penalty", 0.0)
        self.repetition_penalty = kwargs.pop("repetition_penalty", 1.0)
        self.encoder_repetition_penalty = kwargs.pop("encoder_repetition_penalty", 1.0)
        self.length_penalty = kwargs.pop("length_penalty", 1.0)
        self.no_repeat_ngram_size = kwargs.pop("no_repeat_ngram_size", 0)
        self.bad_words_ids = kwargs.pop("bad_words_ids", None)
        self.force_words_ids = kwargs.pop("force_words_ids", None)
        self.renormalize_logits = kwargs.pop("renormalize_logits", False)
        self.constraints = kwargs.pop("constraints", None)
        self.forced_bos_token_id = kwargs.pop("forced_bos_token_id", None)
        self.forced_eos_token_id = kwargs.pop("forced_eos_token_id", None)
        self.remove_invalid_values = kwargs.pop("remove_invalid_values", False)
        self.exponential_decay_length_penalty = kwargs.pop("exponential_decay_length_penalty", None)
        self.suppress_tokens = kwargs.pop("suppress_tokens", None)
        self.begin_suppress_tokens = kwargs.pop("begin_suppress_tokens", None)
        self.forced_decoder_ids = kwargs.pop("forced_decoder_ids", None)
        self.sequence_bias = kwargs.pop("sequence_bias", None)
        self.token_healing = kwargs.pop("token_healing", False)
        self.guidance_scale = kwargs.pop("guidance_scale", None)
        self.low_memory = kwargs.pop("low_memory", None)
        #watermarking_config = kwargs.pop("watermarking_config", None)
        #if watermarking_config is None:
        #    self.watermarking_config = None
        #elif isinstance(watermarking_config, WatermarkingConfig):
        #    self.watermarking_config = watermarking_config
        #else:
        #    self.watermarking_config = WatermarkingConfig.from_dict(watermarking_config)

        # Parameters that define the output variables of `generate`
        self.num_return_sequences = kwargs.pop("num_return_sequences", 1)
        self.output_attentions = kwargs.pop("output_attentions", False)
        self.output_hidden_states = kwargs.pop("output_hidden_states", False)
        self.output_scores = kwargs.pop("output_scores", False)
        self.output_logits = kwargs.pop("output_logits", None)
        self.return_dict_in_generate = kwargs.pop("return_dict_in_generate", False)

        # Special tokens that can be used at generation time
        self.pad_token_id = kwargs.pop("pad_token_id", None)
        self.bos_token_id = kwargs.pop("bos_token_id", None)
        self.eos_token_id = kwargs.pop("eos_token_id", None)

        # Generation parameters exclusive to encoder-decoder models
        self.encoder_no_repeat_ngram_size = kwargs.pop("encoder_no_repeat_ngram_size", 0)
        self.decoder_start_token_id = kwargs.pop("decoder_start_token_id", None)

        # Assistant generation
        self.num_assistant_tokens = kwargs.pop("num_assistant_tokens", 5)
        self.num_assistant_tokens_schedule = kwargs.pop("num_assistant_tokens_schedule", "heuristic")

        # Cache implementation
        self.cache_implementation = kwargs.pop("cache_implementation", None)
        self.cache_config = kwargs.pop("cache_config", None)
        #if self.cache_implementation is not None:
        #    cache_config_class = NEEDS_CACHE_CONFIG[self.cache_implementation]
        #    if self.cache_config is None:
        #        self.cache_config = cache_config_class()
        #    elif isinstance(self.cache_config, dict):
        #        self.cache_config = cache_config_class.from_dict(self.cache_config)
        self.return_legacy_cache = kwargs.pop("return_legacy_cache", True)

        # Prompt lookup decoding
        self.prompt_lookup_num_tokens = kwargs.pop("prompt_lookup_num_tokens", None)
        self.max_matching_ngram_size = kwargs.pop("max_matching_ngram_size", None)

        # Wild card
        self.generation_kwargs = kwargs.pop("generation_kwargs", {})

        # The remaining attributes do not parametrize `.generate()`, but are informative and/or used by the hub
        # interface.
        self._from_model_config = kwargs.pop("_from_model_config", False)
        self._commit_hash = kwargs.pop("_commit_hash", None)
        self.transformers_version = kwargs.pop("transformers_version", "fastllm")

        # Additional attributes without default values
        if not self._from_model_config:
            # we don't want to copy values from the model config if we're initializing a `GenerationConfig` from a
            # model's default configuration file
            for key, value in kwargs.items():
                try:
                    setattr(self, key, value)
                except AttributeError as err:                    
                    raise err
        # Validate the values of the attributes
        # self.validate(is_init = True)

class TokenizerCache:
    def __init__ (self):
        from collections import deque
        self.caches = deque(maxlen = 100)
        self.lock = threading.Lock()
    
    def add(self, prompt, tokens):
        # A cancelled stream may still hold its mutable history lists.
        entry = (tuple(prompt), tuple(tuple(part) for part in tokens))
        with self.lock:
            self.caches.append(entry)
    
    def prompt_can_match(self, prompt, cur_len, s):
        return prompt.startswith(s, cur_len)
    
    def tokenize_with_cache(self, tokenizer, prompt: str):
        max_len = 0
        best_tokens = ()
        best_parts = 0
        # Input preparation and completed streams run on different threads.
        # Keep matching/tokenization outside the short publication lock.
        with self.lock:
            entries = tuple(self.caches)
        for it in entries:
            cur_len = 0
            parts = 0
            for segment in it[0]:
                if not self.prompt_can_match(prompt, cur_len, segment):
                    break
                cur_len += len(segment)
                parts += 1
            if cur_len > max_len:
                max_len = cur_len
                best_tokens = it[1]
                best_parts = parts

        if (max_len > 0):
            # Published token segments are immutable. Materialize only the
            # winning history once, preserving segment boundaries and tie order.
            use_cache_tokens = []
            for part in best_tokens[:best_parts]:
                use_cache_tokens.extend(part)
            use_cache_tokens.extend(tokenizer.encode(prompt[max_len : ], add_special_tokens = False))
            return use_cache_tokens
        else:
            return encode_hf_prompt(tokenizer, prompt)

def _token_content(value):
    if isinstance(value, dict):
        return value.get("content")
    return value

def _is_step3p5_model_dir(path):
    if not path or not os.path.isdir(path):
        return False
    try:
        with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as f:
            config = json.load(f)
        architectures = config.get("architectures", [])
        architecture = str(architectures[0]) if isinstance(architectures, list) and len(architectures) > 0 else ""
        model_type = str(config.get("model_type", ""))
        text_model_type = ""
        if isinstance(config.get("text_config"), dict):
            text_model_type = str(config["text_config"].get("model_type", ""))
        return architecture == "Step3p5ForCausalLM" or model_type == "step3p5" or text_model_type == "step3p5"
    except Exception:
        return False

def _attach_local_chat_template(tokenizer, path):
    if tokenizer is None:
        return tokenizer
    if not getattr(tokenizer, "chat_template", None):
        template_path = os.path.join(path, "chat_template.jinja")
        if os.path.exists(template_path):
            with open(template_path, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()
    return tokenizer

def _load_fast_tokenizer_from_tokenizer_json(path):
    tokenizer_file = os.path.join(path, "tokenizer.json")
    if not os.path.exists(tokenizer_file):
        return None
    from transformers import PreTrainedTokenizerFast
    kwargs = {"tokenizer_file": tokenizer_file}
    config_path = os.path.join(path, "tokenizer_config.json")
    special_path = os.path.join(path, "special_tokens_map.json")
    for cfg_path in [config_path, special_path]:
        if not os.path.exists(cfg_path):
            continue
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            for key in ["bos_token", "eos_token", "pad_token", "unk_token"]:
                value = _token_content(cfg.get(key))
                if value is not None and key not in kwargs:
                    kwargs[key] = value
        except Exception:
            pass
    tokenizer = PreTrainedTokenizerFast(**kwargs)
    try:
        tokenizer.name_or_path = path
    except Exception:
        pass
    return _attach_local_chat_template(tokenizer, path)

def encode_hf_prompt(tokenizer, prompt: str):
    bos_token = getattr(tokenizer, "bos_token", None)
    avoid_duplicate_bos = getattr(tokenizer, "_fastllm_avoid_duplicate_bos", False)
    add_special_tokens = not (avoid_duplicate_bos and bos_token and prompt.startswith(bos_token))
    return tokenizer.encode(prompt, add_special_tokens = add_special_tokens)

def _same_template_input(left, right):
    # Templates can iterate tool properties and arguments in insertion order.
    # Ordinary dict equality would allow reusing IDs for a different prompt.
    if isinstance(left, dict) and isinstance(right, dict):
        return (list(left) == list(right) and
                all(_same_template_input(left[key], right[key]) for key in left))
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return (len(left) == len(right) and
                all(_same_template_input(a, b) for a, b in zip(left, right)))
    return left == right

# transformers 会对这些模型真的去修补 pre_tokenizer 的正则，别去动它们。
_MISTRAL_TOKENIZER_MODEL_TYPES = {
    "mistral", "mistral3", "voxtral", "ministral", "pixtral",
}


def _hf_tokenizer_compat_kwargs(path):
    """transformers>=5 对缺少 transformers_version 的本地目录会报 fix_mistral_regex 告警。

    这个告警只是提示（不传该参数时 transformers 并不会改动 tokenizer），但对
    DeepSeek 这类非 Mistral 模型是纯噪音——本地转换/裁剪出来的目录几乎都没有
    transformers_version 字段。显式传 fix_mistral_regex=False 表示“确认不需要
    这个修补”，从源头消掉告警，同时把行为固定下来，不再依赖调用处的全局
    logging.disable。
    """
    try:
        import transformers
        if int(str(transformers.__version__).split(".")[0]) < 5:
            return {}
        config_path = os.path.join(path, "config.json")
        if not os.path.isfile(config_path):
            return {}
        with open(config_path, encoding = "utf-8") as config_file:
            model_type = str(json.load(config_file).get("model_type", ""))
        if model_type in _MISTRAL_TOKENIZER_MODEL_TYPES:
            return {}
        return {"fix_mistral_regex": False}
    except Exception:
        return {}


def try_load_hf_tokenizer(path):
    # Qwen4 ships the Jinja template and Hugging Face tokenizer together.
    compat = os.path.join(path, "tokenizer-compat")
    if not os.path.isfile(os.path.join(path, "tokenizer.json")) and os.path.isfile(os.path.join(compat, "tokenizer.json")):
        path = compat
    if _is_step3p5_model_dir(path):
        ret = _load_fast_tokenizer_from_tokenizer_json(path)
        if ret is not None:
            return ret
    try:
        import logging
        # 1. 保存当前的日志级别
        original_level = logging.root.manager.disable
        original_use_torch = os.environ.get("USE_TORCH")
        try:
            # tokenizer 加载不需要 torch；显式关闭可避免无 torch 环境下 transformers 导入失败
            os.environ["USE_TORCH"] = "0"
            # 2. 完全禁止所有 logging 输出
            logging.disable(logging.CRITICAL)  # 禁用所有日志（包括 ERROR, WARNING, INFO, DEBUG）
            from transformers import AutoTokenizer
            compat_kwargs = _hf_tokenizer_compat_kwargs(path)
            try:
                ret = AutoTokenizer.from_pretrained(
                    path, trust_remote_code = True, **compat_kwargs)
            except (ValueError, AttributeError):
                # Transformers versions that lack the model config can still
                # load the checkpoint's Python tokenizer directly.
                with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
                    tokenizer_class = json.load(f).get("tokenizer_class")
                if tokenizer_class != "ErnieChatTokenizer":
                    raise
                from transformers.dynamic_module_utils import get_class_from_dynamic_module
                cls = get_class_from_dynamic_module("tokenization_ernie.ErnieChatTokenizer", path)
                ret = cls.from_pretrained(path)
            except TypeError as error:
                # Newer Qwen2 tokenizers already supply this keyword to their
                # backend. Retry without our compatibility override.
                if "fix_mistral_regex" not in compat_kwargs or "multiple values" not in str(error) or "fix_mistral_regex" not in str(error):
                    raise
                ret = AutoTokenizer.from_pretrained(path, trust_remote_code = True)
        finally:
            logging.disable(original_level)  # 恢复原来的日志级别
            if original_use_torch is None:
                os.environ.pop("USE_TORCH", None)
            else:
                os.environ["USE_TORCH"] = original_use_torch
    except Exception as error:
        ret = _load_fast_tokenizer_from_tokenizer_json(path) if _is_step3p5_model_dir(path) else None
        if ret is None:
            print("Load AutoTokenizer failed. (you can try install transformers)")
            print(f"  reason: {type(error).__name__}: {error}")
            print("  WARNING: falling back to the FastLLM native tokenizer. For checkpoints that ship "
                  "tokenizer.json (e.g. DeepSeek-V4/V4.1) it can split text differently from the "
                  "official tokenizer, which silently degrades output quality.")
            print("Try load fastllm tokenizer.")
        else:
            return ret
    ret = _attach_local_chat_template(ret, path)
    return ret

class model:
    def __init__ (self, path : str,
                  id : int = -99999,
                  dtype : str = "float16",
                  kv_cache_dtype : str = "auto",
                  moe_dtype : str = "",
                  system_prompt : str = "",
                  eos_token: List[str] = [],
                  tokenizer_type = "auto", 
                  model_json: str = "", 
                  graph: type = None, 
                  lora: str = "", 
                  dtype_config: str = "",
                  ori_model_path: str = "", 
                  chat_template: str = "",
                  tool_call_parser: str = "auto",
                  external_mtp_path: str = "",
                  mmproj_path: str = "",
                  max_context_length: int = -1,
                  rope_scaling = None,
                  indexer_dtype: str = "auto",
                  indexer_tp_storage: str = "replicated",
                  indexer_compute_dtype: str = "auto", pd_prefill: bool = False,
                  dfly2_block_size: int = 0, projection_type: str = ""):
        if projection_type:
            if projection_type not in ("fp8", "fp8_e4m3", "fp4"):
                raise ValueError("projection_type must be fp8, fp8_e4m3 or fp4")
            if id != -99999 or graph is not None or model_json or not os.path.isdir(path):
                raise ValueError("projection_type requires a Hugging Face safetensors directory")
            if not hasattr(fastllm_lib, "create_llm_model_fromhf_with_projection"):
                raise RuntimeError("Rebuild the FastLLM library for projection_type support")
        if dfly2_block_size and not hasattr(fastllm_lib, "enable_dfly2_llm_model"):
            raise RuntimeError("The loaded FastLLM library requires a rebuild for DFly2")
        if indexer_compute_dtype not in ("auto", "fp8", "fp8_direct"):
            raise ValueError("indexer_compute_dtype must be auto, fp8 or fp8_direct")
        if indexer_compute_dtype != "auto" and not hasattr(fastllm_lib, "set_model_indexer_compute_dtype"):
            raise RuntimeError("The loaded FastLLM library does not support FP8 Indexer compute; rebuild FastLLM.")
        if indexer_dtype not in ("auto", "fp8", "fp8_e4m3"):
            raise ValueError("indexer_dtype must be auto, fp8 or fp8_e4m3")
        if indexer_tp_storage not in ("replicated", "layer_shard", "context_shard"):
            raise ValueError("indexer_tp_storage must be replicated, layer_shard or context_shard")
        if indexer_tp_storage != "replicated" and not hasattr(fastllm_lib, "set_model_indexer_tp_storage"):
            raise RuntimeError("The loaded FastLLM library does not support Indexer TP storage; rebuild FastLLM.")
        if (isinstance(max_context_length, bool) or not isinstance(max_context_length, int) or
                max_context_length != -1 and not 0 < max_context_length <= 2147483647):
            raise ValueError("max_context_length must be a positive 32-bit integer")
        if isinstance(rope_scaling, dict):
            rope_scaling = json.dumps(rope_scaling, allow_nan=False)
        elif rope_scaling is None:
            rope_scaling = ""
        if not isinstance(rope_scaling, str):
            raise ValueError("rope_scaling must be yarn or a JSON object")
        context_requested = max_context_length > 0 or bool(rope_scaling)
        is_basalt = str(path).lower().endswith(".basalt")
        is_gguf_container = os.path.isfile(path) and (is_basalt or str(path).lower().endswith(".gguf"))
        if context_requested and (id != -99999 or graph is not None or model_json or
                                  not (os.path.isdir(path) or is_gguf_container)):
            raise ValueError("Context options require a Hugging Face model directory, GGUF file, or Basalt file")
        context_loader = ("create_llm_model_from_gguf_with_context" if is_gguf_container else
                          "create_llm_model_fromhf_with_context")
        if context_requested and not hasattr(fastllm_lib, context_loader):
            raise RuntimeError("The native FastLLM library must be rebuilt to support context options")
        self.context_config = None
        if (graph != None):
            current_graph = graph()
            if (os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json"))):
                if (os.path.isfile(os.path.join(path, "config.json"))):
                    current_graph.config = json.load(open(os.path.join(path, "config.json"), "r"))
                if (os.path.isfile(os.path.join(path, "tokenizer_config.json"))):
                    current_graph.tokenizer_config = json.load(open(os.path.join(path, "tokenizer_config.json"), "r"))
                if (os.path.isfile(os.path.join(path, "generation_config.json"))):
                    current_graph.generation_config = json.load(open(os.path.join(path, "generation_config.json"), "r"))
                current_graph.build()
                model_json = str(current_graph)
            else:
                print("When using a custom Graph, only model folders in HF format can be read.")
                exit(0)    

        int4g_groupcnt = 128;
        if ((dtype.startswith("int4g") or dtype.startswith("int2g")) and len(dtype) > 5):
            try:
                int4g_groupcnt = int(dtype[5:])
                dtype = dtype[:5]
            except:
                print("dtype should be like \"int4g256\"")
                exit(0)    
        if (dtype not in fastllm_data_type_dict):
            print("dtype should be one of ", list(fastllm_data_type_dict.keys()))
            exit(0)

        moe_int4g_groupcnt = 128
        use_moe_dtype = False
        if (moe_dtype != ""):
            if ((moe_dtype.startswith("int4g") or moe_dtype.startswith("int2g")) and len(moe_dtype) > 5):
                try:
                    moe_int4g_groupcnt = int(moe_dtype[5:])
                    moe_dtype = moe_dtype[:5]
                except:
                    print("dtype should be like \"int4g256\"")
                    exit(0)
            if (moe_dtype not in fastllm_data_type_dict):
                print("moe_dtype should be one of ", list(fastllm_data_type_dict.keys()))
                exit(0)
            use_moe_dtype = True
        
        self.save_history = False
        self.tokenizer_cache = TokenizerCache()
        self.current_tokenizer_cache = dict()
        
        self.hf_tokenizer = None
        self.enable_thinking = True
        self._gguf_generation_config = {}

        self.tool_call_parser = tool_call_parser
        self.force_chat_template = False

        # 确定配置根目录（用于加载 generation_config.json）
        config_base_path = None
        self.model_path = path
        self._weight_archive = os.path.abspath(path) if is_basalt and is_gguf_container and id == -99999 else None
        self.mmproj_path = ""

        if id != -99999:
            # 使用已存在的 model id，无法自动关联配置文件，保持默认配置
            self.model = id
        else:
            if is_gguf_container:
                ori_config_path = os.path.join(ori_model_path, "config.json")
                if ori_model_path and os.path.isfile(ori_config_path):
                    with open(ori_config_path, "r", encoding="utf-8") as f:
                        self.config = json.load(f)
                else:
                    gguf_config = get_gguf_model_config(path)
                    self._gguf_generation_config = gguf_config.pop(
                        "_fastllm_generation_config", {})
                    self.config = gguf_config
                if ori_model_path and os.path.isdir(ori_model_path):
                    report_model_load_progress("tokenizer", 0, 1)
                    try:
                        self.hf_tokenizer = try_load_hf_tokenizer(ori_model_path)
                    finally:
                        report_model_load_progress("tokenizer", 1, 1)
                else:
                    report_model_load_progress("tokenizer", 0, 1)
                    try:
                        if self.config.get("gguf_architecture") != "deepseek41":
                            self.hf_tokenizer = try_load_gguf_tokenizer(path)
                    finally:
                        report_model_load_progress("tokenizer", 1, 1)
                if (external_mtp_path and mmproj_path and self.config.get("gguf_architecture") not in ("deepseek41", "qwen4exp")
                        and self.config.get("model_type") not in ("qwen4_moe", "qwen4_exp", "qwen3_8_flash_next")):
                    raise ValueError("external MTP and mmproj cannot be used together")
                if self.config.get("gguf_architecture") == "deepseek41":
                    from .deepseek_v41_gguf import dspark_config, vision_config
                    if external_mtp_path:
                        self.config.update(dspark_config(external_mtp_path, self.config))
                    if mmproj_path:
                        self.config.update(vision_config(mmproj_path, self.config))
                if mmproj_path and self.config.get("gguf_architecture") == "qwen4exp":
                    from .gguf_metadata import read_gguf_metadata
                    fields = ("patch_size", "spatial_merge_size")
                    vision = read_gguf_metadata(mmproj_path, {"clip.vision." + k for k in fields})
                    self.config["vision_config"] = {k: vision["clip.vision." + k] for k in fields}
                if context_requested or is_basalt or (external_mtp_path and mmproj_path):
                    if not hasattr(fastllm_lib, "create_llm_model_from_gguf_with_context"):
                        raise RuntimeError("the loaded FastLLM library does not support combined GGUF add-ons")
                    self.model = fastllm_lib.create_llm_model_from_gguf_with_context(
                        path.encode(), ori_model_path.encode(),
                        external_mtp_path.encode(), mmproj_path.encode(),
                        max_context_length, rope_scaling.encode())
                    if self.model < 0:
                        raise ValueError(fastllm_lib.get_llm_context_result().decode("utf-8", errors="replace"))
                    if mmproj_path:
                        self.mmproj_path = mmproj_path
                elif external_mtp_path:
                    if not hasattr(fastllm_lib, "create_llm_model_from_gguf_with_mtp"):
                        raise RuntimeError(
                            "the loaded FastLLM library does not support "
                            "external MTP for GGUF")
                    self.model = fastllm_lib.create_llm_model_from_gguf_with_mtp(
                        path.encode(), ori_model_path.encode(),
                        external_mtp_path.encode())
                elif mmproj_path:
                    if not hasattr(
                            fastllm_lib,
                            "create_llm_model_from_gguf_with_mmproj"):
                        raise RuntimeError(
                            "the loaded FastLLM library does not support "
                            "mmproj for GGUF")
                    self.model = fastllm_lib.create_llm_model_from_gguf_with_mmproj(
                        path.encode(), ori_model_path.encode(),
                        mmproj_path.encode())
                    self.mmproj_path = mmproj_path
                else:
                    self.model = fastllm_lib.create_llm_model_from_gguf(
                        path.encode(), ori_model_path.encode())
                # 配置目录：优先用 ori_model_path（若存在且为目录），否则用 GGUF 文件所在目录
                if ori_model_path and os.path.isdir(ori_model_path):
                    config_base_path = ori_model_path
                else:
                    config_base_path = os.path.dirname(path)
                adjacent_config_path = os.path.join(
                    config_base_path, "config.json")
                if mmproj_path and os.path.isfile(adjacent_config_path):
                    with open(adjacent_config_path, "r", encoding="utf-8") as f:
                        self.config = json.load(f)
            elif os.path.isfile(path):
                # 其他格式的单文件模型（如 safetensors）
                self.model = fastllm_lib.create_llm_model(path.encode())
                config_base_path = os.path.dirname(path)
            elif os.path.isdir(path):
                # HuggingFace 格式目录
                if tokenizer_type != "fastllm":
                    report_model_load_progress("tokenizer", 0, 1)
                    try:
                        self.hf_tokenizer = try_load_hf_tokenizer(path)
                    finally:
                        report_model_load_progress("tokenizer", 1, 1)
                    if chat_template != "":
                        self.hf_tokenizer.chat_template = chat_template
                        self.force_chat_template = True
                skip_tokenizer = self._has_hf_chat_template()
                self._prepare_deepseek_v41_engram_meta(path)
                if model_json != "":
                    self.model = fastllm_lib.create_llm_model_fromhf_with_config(
                        path.encode(), fastllm_data_type_dict[dtype], int4g_groupcnt,
                        ctypes.c_bool(skip_tokenizer), model_json.encode())
                elif hasattr(fastllm_lib, "create_llm_model_fromhf_with_context"):
                    factory = fastllm_lib.create_llm_model_fromhf_with_context
                    extra = ()
                    if projection_type:
                        factory = fastllm_lib.create_llm_model_fromhf_with_projection
                        extra = (pd_prefill, 4 if projection_type == "fp4" else 8)
                    elif pd_prefill:
                        factory = getattr(fastllm_lib, "create_pd_prefill_model_fromhf_with_context", factory)
                    self.model = factory(
                        path.encode(), fastllm_data_type_dict[dtype], int4g_groupcnt,
                        ctypes.c_bool(skip_tokenizer), lora.encode(),
                        use_moe_dtype, fastllm_data_type_dict[moe_dtype], moe_int4g_groupcnt,
                        dtype_config.encode(), max_context_length, rope_scaling.encode(), *extra)
                    if self.model < 0:
                        raise ValueError(fastllm_lib.get_llm_context_result().decode("utf-8", errors="replace"))
                else:
                    self.model = fastllm_lib.create_llm_model_fromhf(
                        path.encode(), fastllm_data_type_dict[dtype], int4g_groupcnt,
                        ctypes.c_bool(skip_tokenizer), lora.encode(),
                        use_moe_dtype, fastllm_data_type_dict[moe_dtype], moe_int4g_groupcnt, dtype_config.encode())
                if os.path.isfile(os.path.join(path, "config.json")):
                    self.config = json.load(open(os.path.join(path, "config.json"), "r"))
                config_base_path = path
            else:
                print("path error: ", path)
                exit(0)
        if config_base_path is not None:
            self.model_path = config_base_path

        architecture = ""
        model_type = ""
        text_model_type = ""
        if isinstance(getattr(self, "config", None), dict):
            architectures = self.config.get("architectures")
            if isinstance(architectures, list) and len(architectures) > 0:
                architecture = architectures[0]
            model_type = str(self.config.get("model_type", ""))
            if isinstance(self.config.get("text_config"), dict):
                text_model_type = str(self.config["text_config"].get("model_type", ""))
        self.is_step3p5 = (architecture == "Step3p5ForCausalLM" or
                           model_type == "step3p5" or
                           text_model_type == "step3p5")
        if self.is_step3p5 and self.hf_tokenizer is not None:
            try:
                self.hf_tokenizer._fastllm_avoid_duplicate_bos = True
            except Exception:
                pass
        atype = ""
        if dtype in ("float16", "fp16", "half"):
            atype = "float16"
        elif dtype in ("bfloat16", "bf16"):
            atype = "bfloat16"
        if atype and (architecture == "Qwen3_5ForConditionalGeneration" or model_type.startswith("qwen3_5")):
            self.set_atype(atype)

        if dfly2_block_size and not fastllm_lib.enable_dfly2_llm_model(self.model, dfly2_block_size):
            raise ValueError("DFly2 requires compatible HY4-Flash draft weights and a block size of 2–16")

        self.direct_query = False;
        self.system_prompt = system_prompt;
        self.eos_token = [] + eos_token
        for token in self.eos_token:
            fastllm_lib.add_eos_token(self.model, token.encode(), len(token.encode()));

        # 为了减少重复申请释放buffer对象而使用的线程局部存储区对象池
        self.thread_local_obj = threading.local()
        self.text_input_token_cache_lock = threading.Lock()
        self.text_input_token_cache = OrderedDict()
        self.text_input_token_inflight = {}
        try:
            self.text_input_token_cache_limit = max(
                0, int(os.getenv("FASTLLM_TEXT_TOKEN_CACHE_SIZE", "128")))
        except ValueError:
            self.text_input_token_cache_limit = 128
        #self.thread_local_obj.tokenizer_encode_string__output_buffer = None
        #self.thread_local_obj.tokenizer_decode_token__output_buffer = None

        # tokenizer_decode_token 输出结果的静态缓存，手工触发构建
        # 由于token数量有限且不太多，所以缓存该结果来减少调用较为适合。
        # 不做成自动缓存是为了避免在多线程调用的时候对缓存dict加锁，同时也为不同场景提供选择空间
        self.tokenizer_decode_token_cache = None

        self.default_generation_config = {
            'repetition_penalty': 1.0,
            'top_p': 0.8,
            'top_k': 1,
            'temperature': 1.0
        }

        # DeepSeek-V4.1 Flash recommends temperature=1 and top_p=1.
        # Disable top-k truncation instead of inheriting the greedy top_k=1.
        if (architecture == "DeepseekV41ForCausalLM" or
                model_type in ("deepseek_v41", "deepseek_v41_text") or
                text_model_type == "deepseek_v41_text"):
            self.default_generation_config.update(top_p=1.0, top_k=0)

        # Modern GGUF files can embed the recommended sampler settings.  Use
        # them when there is no Hugging Face generation_config.json sidecar.
        self.default_generation_config.update({
            key: value
            for key, value in self._gguf_generation_config.items()
            if key in self.default_generation_config
        })

        if model_type == "clover_moe":
            self.default_generation_config.update(
                do_sample=False, top_p=1.0, top_k=0,
                repetition_penalty=1.05, presence_penalty=0.9, frequency_penalty=0.0)

        # 统一尝试加载 generation_config.json
        if config_base_path:
            generation_config_path = os.path.join(config_base_path, "generation_config.json")
            if os.path.isfile(generation_config_path):
                with open(generation_config_path, "r", encoding="utf-8") as f:
                    gen_cfg = json.load(f)
                    if model_type == "clover_moe":
                        self._clover_generation_config = gen_cfg
                        for key in self.default_generation_config:
                            if key in gen_cfg and gen_cfg[key] is not None:
                                self.default_generation_config[key] = gen_cfg[key]
                    elif gen_cfg.get('do_sample', False):
                        for key in ["repetition_penalty", "top_p", "top_k", "temperature"]:
                            if key in gen_cfg:
                                self.default_generation_config[key] = gen_cfg[key]
        print(f"[Fastllm] default generation config: {self.default_generation_config}")
        if (kv_cache_dtype != "" and kv_cache_dtype != "auto"):
            self.set_kv_cache_dtype(kv_cache_dtype)
        if indexer_dtype != "auto":
            fastllm_lib.set_model_indexer_dtype(self.model, indexer_dtype.encode())
        if indexer_compute_dtype != "auto":
            error = fastllm_lib.set_model_indexer_compute_dtype(self.model, indexer_compute_dtype.encode())
            if error:
                raise ValueError(error.decode("utf-8"))
        if indexer_tp_storage != "replicated":
            fastllm_lib.set_model_indexer_tp_storage(self.model, indexer_tp_storage.encode())
        self._refresh_context_config()

    def _refresh_context_config(self):
        getter = getattr(fastllm_lib, "get_llm_context_config", None)
        if getter is None:
            return
        self.context_config = json.loads(getter(self.model).decode("utf-8"))
        self.native_context_window = (self.context_config.get("model_context_window") or
                                      getattr(self, "native_context_window", None) or self.get_max_input_len())
        requested = self.context_config.get("configured_context_window_limit", -1)
        if self.context_config.get("configured"):
            self.configured_context_window_limit = requested if requested > 0 else None
        elif not hasattr(self, "configured_context_window_limit"):
            self.configured_context_window_limit = None
        if self.context_config.get("configured") and self.context_config["rope_parameters"]["rope_type"] == "yarn":
            config = getattr(self, "config", {})
            text_config = config.get("text_config", config)
            rope = dict(text_config.get("rope_parameters") or text_config.get("rope_scaling") or {})
            resolved = self.context_config["rope_parameters"]
            rope.update({k: v for k, v in resolved.items() if k != "rotary_dim"})
            rope.pop("type", None)
            text_config["rope_parameters"] = rope

    def encode(self, text: str, **kwargs) -> List[int]:
        output_buffer_init_len = 1024
        if "tokenizer_encode_string__output_buffer" not in dir(self.thread_local_obj) or self.thread_local_obj.tokenizer_encode_string__output_buffer is None:
            self.thread_local_obj.tokenizer_encode_string__output_buffer = (ctypes.c_int * output_buffer_init_len)()

        buffer = self.thread_local_obj.tokenizer_encode_string__output_buffer
        buffer_len = len(buffer)
        result_len = fastllm_lib.token_encode_string(self.model, text.encode(), buffer_len, buffer)
        if result_len > buffer_len:
            if result_len > 10240:
                temp_buffer = (ctypes.c_int * result_len)()
                fastllm_lib.token_encode_string(self.model, text.encode(), result_len, temp_buffer)
                return [temp_buffer[i] for i in range(result_len)]
            new_buffer_len = round(math.ceil(result_len / 1024.0)) * 1024
            buffer = (ctypes.c_int * new_buffer_len)()
            self.thread_local_obj.tokenizer_encode_string__output_buffer = buffer
            result_len = fastllm_lib.token_encode_string(self.model, text.encode(), new_buffer_len, buffer)
        return [buffer[i] for i in range(result_len)]

    def _decode_fastllm_token(self, token_id: int) -> bytes:
        output_buffer_init_len = 1024
        if "tokenizer_decode_token__output_buffer" not in dir(self.thread_local_obj) or self.thread_local_obj.tokenizer_decode_token__output_buffer is None:
            self.thread_local_obj.tokenizer_decode_token__output_buffer = (ctypes.c_char * output_buffer_init_len)()

        buffer = self.thread_local_obj.tokenizer_decode_token__output_buffer
        buffer_len = len(buffer)
        result_len = fastllm_lib.token_decode(self.model, token_id, buffer_len, buffer)
        if result_len > buffer_len:
            buffer = (ctypes.c_char * result_len)()
            self.thread_local_obj.tokenizer_decode_token__output_buffer = buffer
            fastllm_lib.token_decode(self.model, token_id, result_len, buffer)
        return bytes(buffer.value)
    
    def apply_chat_template(
        self,
        conversation: List[Dict[str, str]],
        chat_template: Optional[str] = None,
        add_generation_prompt: bool = False,
        **kwargs,
    ) -> str:
        messages = []
        for it in conversation:
            if it["role"] == "system":
                messages += ["system", it["content"]]
        for it in conversation:
            if it["role"] != "system":
                messages += [it["role"], it["content"]]
        poss = []
        lens = []
        all = b''
        for i in range(len(messages)):
            messages[i] = messages[i].encode()
            all += messages[i]
            poss.append(0 if i == 0 else poss[-1] + lens[-1])
            lens.append(len(messages[i]))
        str = fastllm_lib.apply_chat_template(self.model, all, len(messages), (ctypes.c_int * len(poss))(*poss), (ctypes.c_int * len(lens))(*lens)).decode()
        return str

    def generate(
        self,
        inputs,
        #generation_config = None,
        #logits_processor: Optional[LogitsProcessorList] = None,
        #stopping_criteria: Optional[StoppingCriteriaList] = None,
        #prefix_allowed_tokens_fn: Optional[Callable[[int, torch.Tensor], List[int]]] = None,
        #synced_gpus: Optional[bool] = None,
        #assistant_model: Optional["PreTrainedModel"] = None,
        #streamer: Optional["BaseStreamer"] = None,
        #negative_prompt_ids: Optional[torch.Tensor] = None,
        #negative_prompt_attention_mask: Optional[torch.Tensor] = None,
        **kwargs) : #-> Union[GenerateOutput, torch.LongTensor]:
        if (str(type(inputs)).find("torch.Tensor") != -1):
            inputs = inputs.tolist()
        config = GenerationConfig(**kwargs)        
        stop_token_len, stop_token_list = self.stop_token_ctypes(None)
        handles = []
        for i in range(len(inputs)):
            handles.append(fastllm_lib.launch_response_llm_model(self.model, len(inputs[i]),
                                                       (ctypes.c_int * len(inputs[i]))(*inputs[i]),
                                                       ctypes.c_int(config.max_new_tokens), ctypes.c_int(0), ctypes.c_bool(config.do_sample), 
                                                       ctypes.c_float(config.top_p), ctypes.c_int(config.top_k),
                                                       ctypes.c_float(config.temperature), ctypes.c_float(config.repetition_penalty), ctypes.c_bool(False),
                                                       stop_token_len, stop_token_list))
        outputs = inputs
        for i in range(len(inputs)):
            while True:
                cur_token = fastllm_lib.fetch_response_llm_model(self.model, handles[i])
                if cur_token <= -1:
                    break
                outputs[i].append(cur_token)
        return outputs
        
    def _get_architecture(self) -> str:
        try:
            archs = self.config.get("architectures") if isinstance(getattr(self, "config", None), dict) else None
            if isinstance(archs, list) and len(archs) > 0:
                return str(archs[0])
        except Exception:
            pass
        return ""

    def _is_qwen35(self) -> bool:
        if self._get_architecture() in {
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_8FlashNextForConditionalGeneration"}:
            return True
        config = getattr(self, "config", {})
        if not isinstance(config, dict):
            return False
        return str(config.get("model_type", "")).startswith("qwen3_5")

    def _uses_qwen35_vision(self) -> bool:
        return (self._is_qwen35() or self._get_architecture() == "Qwen4MoeForConditionalGeneration" or
                (bool(getattr(self, "mmproj_path", "")) and self.config.get("gguf_architecture") == "qwen4exp"))

    def _render_qwen35_text_prompt(
            self, conversation, add_generation_prompt=True,
            enable_thinking=None) -> str:
        if enable_thinking is None:
            enable_thinking = self.enable_thinking
        return build_qwen35_prompt(
            tokenizer=None,
            conversation=copy.deepcopy(conversation),
            image_grid_thw=None,
            video_grid_thw=None,
            video_timestamps=None,
            merge_size=1,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )

    def _prepare_deepseek_v41_engram_meta(self, path: str) -> None:
        """DeepSeek-V4.1 的 Engram 哈希依赖 tokenizer 归一化派生的 token 映射，
        C++ 侧在加载时读取 engram_meta.json；这里在模型创建前保证它存在。"""
        config_path = os.path.join(path, "config.json")
        if not os.path.isfile(config_path):
            return
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except Exception:
            return
        model_type = str(config.get("model_type", ""))
        if model_type not in ("deepseek_v41", "deepseek_v41_text"):
            return
        try:
            from ftllm.deepseek_v41_engram import ensure_engram_meta
            ensure_engram_meta(path)
        except Exception as e:
            print("[ftllm] warning: failed to prepare DeepSeek-V4.1 engram meta:", e)

    def _is_deepseek_v41(self) -> bool:
        if self._get_architecture() == "DeepseekV41ForCausalLM":
            return True
        try:
            mt = self.config.get("model_type", "") if isinstance(getattr(self, "config", None), dict) else ""
            return str(mt) in ("deepseek_v41", "deepseek_v41_text")
        except Exception:
            return False

    def _is_deepseek_v4(self) -> bool:
        """DeepSeek-V4 系列（含 V4.1）：共用 encoding 风格的 prompt 渲染与工具调用处理。"""
        if self._is_deepseek_v41():
            return True
        if self._get_architecture() == "DeepseekV4ForCausalLM":
            return True
        try:
            mt = self.config.get("model_type", "") if isinstance(getattr(self, "config", None), dict) else ""
            return str(mt) == "deepseek_v4"
        except Exception:
            return False

    def remember_deepseek_v41_tool_output(self, raw, content, tool_calls,
                                          thinking=False, reasoning_content=None):
        if not self._is_deepseek_v41():
            return
        if not hasattr(self, "_deepseek_v41_tool_history"):
            from ftllm.deepseek_v41_history import ToolHistory
            self._deepseek_v41_tool_history = ToolHistory()
        self._deepseek_v41_tool_history.remember(raw, {
            "content": content, "tool_calls": tool_calls,
            "reasoning_content": reasoning_content,
        }, thinking=thinking)

    def _deepseek_encode_messages(self, reasoning_effort = None):
        """返回与当前模型版本匹配的官方 encode_messages（V4.1 的 DSML 标签与 V4 不同）。

        V4.1 额外支持数值 reasoning effort（1-100 或 low/high/max），由服务端
        透传进来；V4 的 encode_messages 没有这个参数，忽略即可。
        """
        if self._is_deepseek_v41():
            from ftllm.encoding_dsv41 import encode_messages
            return functools.partial(
                encode_messages, reasoning_effort=reasoning_effort,
                tool_history=getattr(self, "_deepseek_v41_tool_history", None))
        from ftllm.encoding_dsv4 import encode_messages
        return encode_messages

    def _uses_hf_deepseek_v4_tokenizer(self) -> bool:
        """Use the checkpoint tokenizer after rendering the official V4 prompt.

        DeepSeek-V4 ships ``encoding_dsv4.py`` instead of a Jinja chat
        template.  Prompt rendering therefore remains model-specific, but the
        resulting text uses the checkpoint's Hugging Face tokenizer when
        one was loaded. Standalone V4.1 GGUF uses the equivalent native
        pre-tokenizer and BPE through the ordinary native request path.
        """
        return (
            self._is_deepseek_v4()
            and not self.force_chat_template
            and self.hf_tokenizer is not None
        )

    def _is_laguna(self) -> bool:
        if self._get_architecture() in {"LagunaForCausalLM", "LagunaForConditionalGeneration"}:
            return True
        try:
            mt = self.config.get("model_type", "") if isinstance(getattr(self, "config", None), dict) else ""
            return str(mt) == "laguna"
        except Exception:
            return False

    def _is_kimi_k3(self) -> bool:
        if self._get_architecture() == "KimiK3ForConditionalGeneration":
            return True
        try:
            model_type = (
                self.config.get("model_type", "")
                if isinstance(getattr(self, "config", None), dict) else "")
            return str(model_type) == "kimi_k3"
        except Exception:
            return False

    def _is_glm5_next(self) -> bool:
        if self._get_architecture() == "Glm5NextForConditionalGeneration":
            return True
        try:
            config = (
                self.config
                if isinstance(getattr(self, "config", None), dict) else {})
            text_config = config.get("text_config")
            text_model_type = (
                text_config.get("model_type", "")
                if isinstance(text_config, dict) else "")
            return (
                str(config.get("model_type", "")) == "glm5_next"
                or str(text_model_type) == "glm5_next_text"
            )
        except Exception:
            return False

    def _has_hf_chat_template(self) -> bool:
        if self.hf_tokenizer is None:
            return False
        chat_template = getattr(self.hf_tokenizer, "chat_template", None)
        return isinstance(chat_template, str) and chat_template != ""

    def _uses_python_chat_renderer(self) -> bool:
        return self._is_kimi_k3() or self._get_architecture() == "Ernie5_5_MoeForCausalLM"

    def _can_apply_hf_chat_template(self) -> bool:
        if self._has_hf_chat_template():
            return True
        # These checkpoint tokenizers implement their conversation format in Python.
        return (
            self._uses_python_chat_renderer()
            and self.hf_tokenizer is not None
            and callable(getattr(self.hf_tokenizer,
                                 "apply_chat_template", None))
        )

    def _build_messages(self, query: str, history: List[Tuple[str, str]]) -> List[Dict[str, str]]:
        messages = []
        if (self.system_prompt != ""):
            messages.append({"role": "system", "content": self.system_prompt})
        for his in history:
            messages.append({"role": "user", "content": his[0]})
            messages.append({"role": "assistant", "content": his[1]})
        messages.append({"role": "user", "content": query})
        return messages

    def _inject_deepseek_v4_tools(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if not tools:
            return messages
        messages = copy.deepcopy(messages)
        messages.insert(0, {"role": "system", "tools": tools})
        return messages

    def _inkling_image_prompt(self, conversation, images, videos, add_generation_prompt, enable_thinking,
                              tools, thinking_effort, tool_choice, chat_template_kwargs, count_only=False):
        if videos:
            raise ValueError("Inkling 2 Mini accepts still images")
        if not self._has_hf_chat_template():
            raise ValueError("Inkling image input requires the checkpoint tokenizer and chat template")
        messages = image_messages(conversation, images)
        ids = apply_hf_chat_template(self.hf_tokenizer, messages, tokenize=True,
                                     add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking,
                                     tools=tools, thinking_effort=thinking_effort, tool_choice=tool_choice,
                                     chat_template_kwargs=chat_template_kwargs)
        tokens = (ctypes.c_int * len(ids))(*ids)
        sizes = (ctypes.c_int * (2 * len(images)))(*(dim for image in images for dim in (image.height, image.width)))
        prepare = fastllm_lib.prepare_inkling_image_prompt
        length = prepare(self.model, tokens, len(ids), sizes, len(images), None, 0, None)
        if length < 0:
            raise ValueError("Inkling image prompt needs matching image placeholders, valid dimensions and vision weights")
        if count_only:
            return length
        expanded = (ctypes.c_int * length)()
        offsets = (ctypes.c_int * len(images))()
        if prepare(self.model, tokens, len(ids), sizes, len(images), expanded, length, offsets) != length:
            raise ValueError("Failed to expand the Inkling image prompt")
        return expanded, offsets

    def _prepare_deepseek_v41_multimodal(self, conversation, images, tools, enable_thinking,
                                         reasoning_effort = None):
        """DeepSeek-V4.1 图文输入：官方 encode_messages 渲染带占位符的 prompt，再展开图像 span。
        有 HF tokenizer 时与纯文本路径一样用它编码，否则退回 fastllm 原生 tokenizer。"""
        from ftllm.encoding_dsv41 import encode_messages
        if self.hf_tokenizer is not None:
            encode_fn = lambda prompt: encode_hf_prompt(self.hf_tokenizer, prompt)
        else:
            encode_fn = lambda prompt: self.encode(prompt)
        conversation = normalize_deepseek_v41_conversation(copy.deepcopy(conversation), len(images))
        conversation = self._inject_deepseek_v4_tools(conversation, tools)
        thinking_mode = "thinking" if enable_thinking else "chat"
        return prepare_deepseek_v41_multimodal_inputs(
            conversation = conversation,
            images = images,
            model_config = self.config,
            encode_messages = encode_messages,
            encode_fn = encode_fn,
            thinking_mode = thinking_mode,
            reasoning_effort = reasoning_effort,
        )

    def get_prompt(self,
                   query: str,
                   history: List[Tuple[str, str]] = None) -> str:
        if (not(history)):
            history = [];
        messages = []

        # DeepSeek-V4 系列模型未提供 Jinja chat_template，使用官方 encoding_dsv4 编码
        if (self._is_deepseek_v4() and not self.force_chat_template):
            encode_messages = self._deepseek_encode_messages()
            thinking_mode = "thinking" if self.enable_thinking else "chat"
            return encode_messages(self._build_messages(query, history), thinking_mode=thinking_mode)

        if self._can_apply_hf_chat_template():
            if (self.system_prompt != ""):
                messages.append({"role": "system", "content": self.system_prompt})
            for his in history:
                messages.append({"role": "user", "content": his[0]})
                messages.append({"role": "assistant", "content": his[1]})
            messages.append({"role": "user", "content": query})
            return apply_hf_chat_template(self.hf_tokenizer, messages, tokenize = False,
                                          enable_thinking = self.enable_thinking,
                                          add_generation_prompt = True)
        elif self._is_qwen35():
            return self._render_qwen35_text_prompt(
                self._build_messages(query, history))
        else:
            if (self.system_prompt != ""):
                messages += ["system", self.system_prompt]
            for his in history:
                messages += ["user", his[0], "assistant", his[1]]
            messages += ["user", query]
            poss = []
            lens = []
            all = b''

            for i in range(len(messages)):
                messages[i] = messages[i].encode()
                all += messages[i]
                poss.append(0 if i == 0 else poss[-1] + lens[-1])
                lens.append(len(messages[i]))
            return fastllm_lib.apply_chat_template(self.model, all, len(messages), (ctypes.c_int * len(poss))(*poss), (ctypes.c_int * len(lens))(*lens)).decode()

    def save(self, path : str):
        fastllm_lib.save_llm_model(self.model, path.encode());

    def eval(self):
        return self;

    def get_vocab_size(self):
        """Return the output vocabulary bound used by unrestricted sampling."""
        config = getattr(self, "config", {})
        text_config = config.get("text_config") or config
        size = text_config.get("vocab_size")
        if size is None and self.hf_tokenizer is not None:
            size = max(self.hf_tokenizer.get_vocab().values(), default=-1) + 1
        if size is None:
            size = fastllm_lib.get_tokenizer_vocab_size(self.model)
        if int(size) <= 0:
            raise ValueError("Cannot determine vocabulary size for unrestricted sampling")
        return int(size)

    def build_tokenizer_decode_token_cache(self):
        if self.tokenizer_decode_token_cache is not None:
            return

        cache_dict = dict()
        vocab_size = fastllm_lib.get_tokenizer_vocab_size(self.model)
        for token_id in range(vocab_size):
            cache_dict[token_id] = self.tokenizer_decode_token(token_id)

        self.tokenizer_decode_token_cache = cache_dict

    def _apply_tool_call_constraint_to_native(
            self, tool_call_constraint: Optional[Dict[str, Any]]) -> bool:
        native_setter = getattr(
            fastllm_lib, "set_tool_call_constraint_llm_model", None)
        if native_setter is None:
            logging.debug(
                "Native FastLLM does not expose "
                "set_tool_call_constraint_llm_model yet; continuing without "
                "generation constraint.")
            return False
        # `null` is the clear signal for future model-level native backends.
        # This prevents one tool request's constraint from leaking into the
        # next no-tools request on the same loaded model.
        payload = json.dumps(
            tool_call_constraint,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        try:
            native_setter.argtypes = [ctypes.c_int, ctypes.c_char_p]
            native_setter.restype = ctypes.c_bool
            applied = bool(native_setter(self.model, payload))
        except Exception:
            logging.exception(
                "Native FastLLM failed to apply tool_call_constraint.")
            return False
        if not applied:
            logging.debug(
                "Native FastLLM declined tool_call_constraint; continuing "
                "without generation constraint.")
            return False
        logging.debug("Native FastLLM accepted tool_call_constraint.")
        return True
    
    def tokenizer_encode_string(self, content: str) -> List[int]:
        output_buffer_init_len = 1024
        if "tokenizer_encode_string__output_buffer" not in dir(self.thread_local_obj) or self.thread_local_obj.tokenizer_encode_string__output_buffer is None:
            self.thread_local_obj.tokenizer_encode_string__output_buffer = (ctypes.c_int * output_buffer_init_len)()

        buffer = self.thread_local_obj.tokenizer_encode_string__output_buffer
        buffer_len = len(buffer)
        result_len = fastllm_lib.token_encode_string(self.model, content.encode(), buffer_len, buffer)
        if result_len > buffer_len:
            if result_len > 10240:
                # 要处理的数据过长，使用一次性的buffer
                temp_buffer = (ctypes.c_int * result_len)()
                ret = fastllm_lib.token_encode_string(self.model, content.encode(), result_len, temp_buffer)
                return [i for i in temp_buffer]
            else:
                # 扩展buffer大小
                new_buffer_len = round(math.ceil(result_len / 1024.0)) * 1024
                buffer = (ctypes.c_int * new_buffer_len)()
                self.thread_local_obj.tokenizer_encode_string__output_buffer = buffer
                result_len = fastllm_lib.token_encode_string(self.model, content.encode(), new_buffer_len, buffer)

        return [buffer[i] for i in range(result_len)]
    
    def encode(self, content: str, **kwargs) -> List[int]:
        return self.tokenizer_encode_string(content)
    
    def tokenizer_decode_token(self, token_id: int) -> bytes:
        if self.tokenizer_decode_token_cache is not None:
            cache_result = self.tokenizer_decode_token_cache.get(token_id)
            if cache_result is not None:
                return cache_result

        output_buffer_init_len = 256
        if "tokenizer_decode_token__output_buffer" not in dir(self.thread_local_obj) or self.thread_local_obj.tokenizer_decode_token__output_buffer is None:
            self.thread_local_obj.tokenizer_decode_token__output_buffer = ctypes.create_string_buffer(output_buffer_init_len)

        buffer = self.thread_local_obj.tokenizer_decode_token__output_buffer
        ret = fastllm_lib.token_decode(self.model, token_id, len(buffer), buffer)
        if ret > 0:
            # buffer长度不够，扩展buffer大小
            new_buffer_len = round(math.ceil(ret / 16.0)) * 16
            buffer = ctypes.create_string_buffer(new_buffer_len)
            self.thread_local_obj.tokenizer_decode_token__output_buffer = buffer
            ret = fastllm_lib.token_decode(self.model, token_id, len(buffer), buffer)
            assert ret == 0

        buffer_bytes = buffer.raw
        result_len = len(buffer_bytes)
        for i in range(len(buffer_bytes)):
            if buffer_bytes[i] == 0:
                result_len = i
                break
        return buffer_bytes[:result_len]

    def stop_token_ctypes(self, stop_token_ids):
        if stop_token_ids is None:
            return 0, None
        else:
            return ctypes.c_int(len(stop_token_ids)), (ctypes.c_int * len(stop_token_ids))(*stop_token_ids)
    
    def trans_conversation(self, conversation: List[Dict[str, str]]) -> List[Dict[str, str]]:
        return normalize_conversation(self.get_struct(), conversation)

    def supports_prepared_chat_ids(self):
        tokenizer = self.hf_tokenizer
        return (self._can_apply_hf_chat_template() and
                getattr(self.trans_conversation, "__func__", None) is model.trans_conversation and
                not self._uses_hf_deepseek_v4_tokenizer() and
                not (getattr(tokenizer, "name", None) == "GLMTokenizer" and
                     hasattr(tokenizer, "build_chat_input")))

    def get_input_token_len(self, conversation: List[Dict[str, str]], add_generation_prompt = True,
                            enable_thinking = None, images: List = None, videos: List = None,
                            tools: List = None, thinking_effort = None,
                            tool_choice = None, chat_template_kwargs = None) -> int:
        if enable_thinking is None:
            enable_thinking = self.enable_thinking
        multimodal_images = list(images or [])
        multimodal_videos = list(videos or [])
        if multimodal_images or multimodal_videos:
            self.validate_multimodal_request(has_video=bool(multimodal_videos))
            architecture = self._get_architecture()
            if architecture == "Inkling2LoopForConditionalGeneration":
                return self._inkling_image_prompt(self.trans_conversation(conversation), multimodal_images, multimodal_videos,
                    add_generation_prompt, enable_thinking, tools, thinking_effort, tool_choice, chat_template_kwargs, count_only=True)
            if self._is_deepseek_v41():
                if multimodal_videos:
                    raise ValueError("DeepSeek-V4.1 does not support video input.")
                native_inputs = self._prepare_deepseek_v41_multimodal(
                    conversation, multimodal_images, tools, enable_thinking, thinking_effort)
                return len(native_inputs["input_ids"])
            if architecture == "Gemma4ForConditionalGeneration":
                if self.hf_tokenizer is None:
                    raise ValueError("Gemma4 multimodal token counting needs a Hugging Face tokenizer.")
                gemma_conversation = normalize_gemma4_conversation(
                    copy.deepcopy(conversation), len(multimodal_images)
                )
                native_inputs = prepare_gemma4_multimodal_inputs(
                    tokenizer = self.hf_tokenizer,
                    model_dir = self.model_path if self.model_path else self.hf_tokenizer.name_or_path,
                    model_config = self.config,
                    conversation = gemma_conversation,
                    images = multimodal_images,
                    add_generation_prompt = add_generation_prompt,
                    enable_thinking = enable_thinking,
                )
                return len(native_inputs["input_ids"])
            if self._uses_qwen35_vision():
                qwen_conversation = normalize_qwen35_conversation(
                    copy.deepcopy(conversation),
                    len(multimodal_images),
                    len(multimodal_videos),
                )
                model_dir = self.model_path if self.model_path else (self.hf_tokenizer.name_or_path if self.hf_tokenizer is not None else "")
                native_inputs = prepare_qwen35_multimodal_inputs(
                    tokenizer = self.hf_tokenizer,
                    model_dir = model_dir,
                    model_config = self.config,
                    conversation = qwen_conversation,
                    images = multimodal_images,
                    videos = multimodal_videos,
                    add_generation_prompt = add_generation_prompt,
                    enable_thinking = enable_thinking,
                    encode_vision = False,
                    encode_fn = self.encode,
                    tools = tools,
                    tool_choice = tool_choice,
                    chat_template_kwargs = chat_template_kwargs,
                )
                return len(native_inputs["input_ids"])
            if architecture == "Step3p7ForConditionalGeneration":
                step_conversation = normalize_step3p7_conversation(
                    copy.deepcopy(conversation),
                    len(multimodal_images),
                    len(multimodal_videos),
                )
                model_dir = self.model_path if self.model_path else (
                    self.hf_tokenizer.name_or_path if self.hf_tokenizer is not None else ""
                )
                native_inputs = prepare_step3p7_multimodal_inputs(
                    tokenizer = self.hf_tokenizer,
                    model_dir = model_dir,
                    model_config = self.config,
                    conversation = step_conversation,
                    images = multimodal_images,
                    videos = multimodal_videos,
                    add_generation_prompt = add_generation_prompt,
                    enable_thinking = enable_thinking,
                    encode_fn = self.encode,
                )
                return len(native_inputs["input_ids"])
        architecture = ""
        try:
            architecture = self.config["architectures"][0]
        except:
            architecture = ""
        if self._uses_hf_deepseek_v4_tokenizer():
            encode_messages = self._deepseek_encode_messages(thinking_effort)
            thinking_mode = "thinking" if enable_thinking else "chat"
            rendered_conversation = self._inject_deepseek_v4_tools(
                copy.deepcopy(conversation), tools)
            prompt = encode_messages(
                rendered_conversation, thinking_mode=thinking_mode)
            input_ids = encode_hf_prompt(self.hf_tokenizer, prompt)
            # The OpenAI server asks for the count immediately before launching
            # the same request.  Reuse the exact ids so count and execution can
            # never diverge across tokenizer versions or concurrent requests.
            self.thread_local_obj.pending_text_input_token_cache = {
                "conversation": copy.deepcopy(conversation),
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
                "tools": copy.deepcopy(tools),
                "thinking_effort": thinking_effort,
                "tool_choice": copy.deepcopy(tool_choice),
                "chat_template_kwargs": copy.deepcopy(chat_template_kwargs),
                "input_ids": list(input_ids),
            }
            return len(input_ids)
        if self._can_apply_hf_chat_template():
            template_conversation = self.trans_conversation(
                copy.deepcopy(conversation))
            cache_key = None
            if self.text_input_token_cache_limit > 0:
                try:
                    cache_key = json.dumps(
                        [template_conversation, add_generation_prompt,
                         enable_thinking, tools, thinking_effort, tool_choice,
                         chat_template_kwargs],
                        ensure_ascii = False,
                        # Templates can render tool properties/arguments in
                        # insertion order; distinct orders must not share IDs.
                        separators = (",", ":"))
                except (TypeError, ValueError):
                    cache_key = None

            owner = True
            pending = None
            input_ids = None
            if cache_key is not None:
                with self.text_input_token_cache_lock:
                    cached = self.text_input_token_cache.get(cache_key)
                    if cached is not None:
                        self.text_input_token_cache.move_to_end(cache_key)
                        input_ids = cached
                    else:
                        pending = self.text_input_token_inflight.get(cache_key)
                        if pending is None:
                            pending = concurrent.futures.Future()
                            self.text_input_token_inflight[cache_key] = pending
                        else:
                            owner = False

            if input_ids is None and not owner:
                input_ids = pending.result()
            elif input_ids is None:
                try:
                    input_ids = apply_hf_chat_template(
                        self.hf_tokenizer,
                        template_conversation,
                        add_generation_prompt = add_generation_prompt,
                        tokenize = True,
                        enable_thinking = enable_thinking,
                        tools = tools,
                        thinking_alias = True,
                        thinking_effort = thinking_effort,
                        tool_choice = tool_choice,
                        chat_template_kwargs = chat_template_kwargs)
                    # The cache, waiters and launch path only read these native C ints.
                    input_ids = array('i', input_ids)
                except BaseException as error:
                    if cache_key is not None:
                        with self.text_input_token_cache_lock:
                            self.text_input_token_inflight.pop(cache_key, None)
                            pending.set_exception(error)
                    raise
                if cache_key is not None:
                    with self.text_input_token_cache_lock:
                        self.text_input_token_cache[cache_key] = input_ids
                        self.text_input_token_cache.move_to_end(cache_key)
                        while (len(self.text_input_token_cache) >
                               self.text_input_token_cache_limit):
                            self.text_input_token_cache.popitem(last = False)
                        self.text_input_token_inflight.pop(cache_key, None)
                        pending.set_result(input_ids)
            # The OpenAI server asks for the prompt token count immediately
            # before launching the same request.  Keep that exact tokenization
            # for the launch path instead of rendering and tokenizing the chat
            # template a second time.  launch_stream_response validates and
            # consumes this one-shot cache before using it.
            self.thread_local_obj.pending_text_input_token_cache = {
                "conversation": copy.deepcopy(template_conversation),
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
                "tools": copy.deepcopy(tools),
                "thinking_effort": thinking_effort,
                "tool_choice": copy.deepcopy(tool_choice),
                "chat_template_kwargs": copy.deepcopy(chat_template_kwargs),
                "input_ids": input_ids,
            }
            return len(input_ids)
        else:
            if self._is_deepseek_v4() and not self.force_chat_template:
                encode_messages = self._deepseek_encode_messages()
                thinking_mode = "thinking" if enable_thinking else "chat"
                prompt = encode_messages(conversation, thinking_mode=thinking_mode)
            elif self._is_qwen35():
                prompt = self._render_qwen35_text_prompt(
                    conversation, add_generation_prompt, enable_thinking)
            elif architecture == "Step3p7ForConditionalGeneration":
                prompt = build_step3p7_prompt(
                    conversation = copy.deepcopy(conversation),
                    add_generation_prompt = add_generation_prompt,
                )
            else:
                prompt = self.apply_chat_template(conversation)
            return len(self.encode(prompt))

    def token_healing(self, 
                      prompt: str):
        if (self.hf_tokenizer == None):
            raise("Error: generate_text_token_healing need use transformers tokenizer")
        tokenizer = self.hf_tokenizer
        vocab_size = len(tokenizer.get_vocab())
        if (not hasattr(self, "vocab_cache")):
            self.vocab_cache = []
            self.max_vocab_len = 0
            for i in range(vocab_size):
                self.vocab_cache.append(tokenizer.decode([i]))
                self.max_vocab_len = max(self.max_vocab_len, len(self.vocab_cache[-1]))
        cur_set = set(range(vocab_size))
        logits = list(range(vocab_size))
        array = (ctypes.c_float * (vocab_size * 4))(*logits)

        common_token = encode_hf_prompt(tokenizer, prompt)
        for i in range(1, len(prompt) - 1):
            cur_prompt = prompt[:-i]
            right_prompt = prompt[len(cur_prompt):]
            if right_prompt != "":
                for id in list(cur_set):
                    if self.vocab_cache[id].find(right_prompt) == -1:
                        cur_set.remove(id)
            if (len(cur_set) == 0):
                break
            cur_token = tokenizer.encode(cur_prompt, add_special_tokens = True)
            for l in range(len(common_token)):
                if (l >= len(cur_token) or cur_token[l] != common_token[l]):
                    common_token = common_token[:l]
                    break

        last_ret = ""
        max_prob = -1e5
        cur_set = set(range(vocab_size))
        for i in range(len(prompt) - 1):
            cur_prompt = prompt[:-i] if i > 0 else prompt
            right_prompt = prompt[len(cur_prompt):]
            if right_prompt != "":
                for id in list(cur_set):
                    if self.vocab_cache[id].find(right_prompt) == -1:
                        cur_set.remove(id)
            if (len(cur_set) == 0):
                break

            cur_prob = 0.0
            real_input = tokenizer.encode(cur_prompt, add_special_tokens = True)
            for idx in range(len(common_token), len(real_input) + 1):
                input = real_input[ : idx]
                stop_token_len, stop_token_list = self.stop_token_ctypes(None)
                handle = fastllm_lib.launch_response_llm_model(self.model, len(input), (ctypes.c_int * len(input))(*input),
                                                            1, 0, False, 1, 1, 1, 1, True, stop_token_len, stop_token_list)
                ret = fastllm_lib.fetch_response_logits_llm_model(self.model, handle, array)
                out = list(array)[:vocab_size]
                softmax(out)
                if (idx < len(real_input)):
                    cur_prob += math.log(out[real_input[idx]])
                while True:
                    if (ret <= -1):
                        break
                    ret = fastllm_lib.fetch_response_logits_llm_model(self.model, handle, array)
            max_id = -1
            for i in cur_set:
                if max_id == -1 or out[i] > out[max_id]:
                    if (self.vocab_cache[i].startswith(right_prompt)):
                        max_id = i
            if max_id != -1:
                input.append(max_id)
                cur_prob += math.log(out[max_id])
                if cur_prob > max_prob:
                    max_prob = max_prob
                    last_ret = tokenizer.decode(input)
                #print(math.exp(cur_prob))
                #print(tokenizer.decode(input))
        return last_ret
        
    def response_logits(self,
                        query: str,
                        history: List[Tuple[str, str]] = None,
                        tokenizer = None,
                        stop_token_ids: List[int] = None,
                        ) -> str:
        prompt = query if self.direct_query else self.get_prompt(query, history);
        stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
        if (tokenizer == None and self.hf_tokenizer != None):
            tokenizer = self.hf_tokenizer
        if (tokenizer == None):
            vocab_size = fastllm_lib.get_tokenizer_vocab_size(self.model)
            handle = fastllm_lib.launch_response_str_llm_model(self.model, prompt.encode(),
                                                           ctypes.c_int(1), ctypes.c_int(0), ctypes.c_bool(False), ctypes.c_float(1), ctypes.c_int(1),
                                                           ctypes.c_float(1), ctypes.c_float(1), ctypes.c_bool(True),
                                                           stop_token_len, stop_token_list)
        else:
            input = encode_hf_prompt(tokenizer, prompt)
            handle = fastllm_lib.launch_response_llm_model(self.model, len(input), (ctypes.c_int * len(input))(*input),
                                                           1, 0, False, 1, 1, 1, 1, True, stop_token_len, stop_token_list)
            vocab_size = len(tokenizer.get_vocab())
        logits = list(range(vocab_size))
        array = (ctypes.c_float * (vocab_size * 4))(*logits)
        ret = fastllm_lib.fetch_response_logits_llm_model(self.model, handle, array)
        out = list(array)[:vocab_size]
        while (ret != -1):
            ret = fastllm_lib.fetch_response_logits_llm_model(self.model, handle, array)
        return out

    def response(self,
                 query: str,
                 history: List[Tuple[str, str]] = None,
                 max_length: int = 8192, do_sample = True, top_p = 0.8, top_k = 1, temperature = 1.0, repeat_penalty = 1.0,
                 stop_token_ids: List[int] = None) -> str:
        ret = "";
        for i in self.stream_response(query = query,
                                      history = history,
                                      max_length = max_length,
                                      do_sample = do_sample,
                                      top_p = top_p, top_k = top_k,
                                      temperature = temperature,
                                      repeat_penalty = repeat_penalty,
                                      one_by_one = True,
                                      stop_token_ids = stop_token_ids):
            ret += i;
        return ret;

    def stream_response(self,
                        query: Union[str, List[Dict[str, str]]],
                        history: List[Tuple[str, str]] = None,
                        max_length: int = 8192, do_sample = True, top_p = 0.8, top_k = 1, temperature = 1.0, repeat_penalty = 1.0,
                        one_by_one = True, stop_token_ids: List[int] = None, add_generation_prompt = True):
        conversation = None
        if (isinstance(query, List)):
            conversation = query
        if (self._can_apply_hf_chat_template() or
                self._uses_hf_deepseek_v4_tokenizer()):
            tokenizer = self.hf_tokenizer
            type = None
            if (hasattr(tokenizer, "name") 
                and tokenizer.name == "GLMTokenizer" 
                and hasattr(tokenizer, "build_chat_input")):
                type = "ChatGLM3"
            if (not(history)):
                history = [];
            if (type == "ChatGLM3"):
                input = tokenizer.build_chat_input(query, history=history)["input_ids"].reshape(-1).tolist()
            elif self._get_architecture() == "Ernie5_5_MoeForCausalLM" and (conversation or not self.direct_query):
                messages = conversation or self._build_messages(query, history)
                input = apply_hf_chat_template(tokenizer, self.trans_conversation(messages),
                                               add_generation_prompt=add_generation_prompt,
                                               tokenize=True, enable_thinking=self.enable_thinking)
            else:
                prompt = ""
                if (conversation != None and len(conversation) != 0):
                    if self._uses_hf_deepseek_v4_tokenizer():
                        encode_messages = self._deepseek_encode_messages()
                        thinking_mode = (
                            "thinking" if self.enable_thinking else "chat")
                        prompt = encode_messages(
                            conversation, thinking_mode=thinking_mode)
                    else:
                        prompt = apply_hf_chat_template(tokenizer, self.trans_conversation(conversation),
                                                        add_generation_prompt = add_generation_prompt,
                                                        tokenize = False,
                                                        enable_thinking = self.enable_thinking)
                    #input = apply_hf_chat_template(tokenizer, self.trans_conversation(conversation), add_generation_prompt = add_generation_prompt, tokenize = True)
                else:
                    prompt = query if self.direct_query else self.get_prompt(query, history)
                input = encode_hf_prompt(tokenizer, prompt)
                #print("prompt", prompt)

            stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
            handle = fastllm_lib.launch_response_llm_model(self.model, len(input), (ctypes.c_int * len(input))(*input),
                                                        max_length, 0, do_sample, top_p, top_k, temperature, repeat_penalty,
                                                        False, stop_token_len, stop_token_list)
            tokens = [];
            while True:
                if not(fastllm_lib.can_fetch_response_llm_model(self.model, handle)):
                    continue
                cur = fastllm_lib.fetch_response_llm_model(self.model, handle)
                if (cur <= -1):
                    break
                tokens.append(cur)
                ret = tokenizer.decode(tokens)
                if (ret.encode().find(b'\xef\xbf\xbd') == -1):
                    tokens.clear()
                    yield ret
                else:
                    yield ""
            if len(tokens) > 0:
                yield tokenizer.decode(tokens)
        else:
            prompt = ""
            if (conversation != None and len(conversation) != 0):
                if self._is_qwen35():
                    prompt = self._render_qwen35_text_prompt(
                        conversation, add_generation_prompt)
                elif self._is_deepseek_v4() and not self.force_chat_template:
                    encode_messages = self._deepseek_encode_messages()
                    thinking_mode = "thinking" if self.enable_thinking else "chat"
                    prompt = encode_messages(conversation, thinking_mode=thinking_mode)
                else:
                    prompt = self.apply_chat_template(conversation)
            else:
                prompt = query if self.direct_query else self.get_prompt(query, history)
            stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids);
            if (self.save_history):
                input = self.tokenizer_cache.tokenize_with_cache(self, prompt)
                handle = fastllm_lib.launch_response_llm_model(self.model, len(input), (ctypes.c_int * len(input))(*input),
                                                            ctypes.c_int(max_length), ctypes.c_int(0), ctypes.c_bool(do_sample), ctypes.c_float(top_p), ctypes.c_int(top_k),
                                                            ctypes.c_float(temperature), ctypes.c_float(repeat_penalty), ctypes.c_bool(False),
                                                            stop_token_len, stop_token_list);
                self.current_tokenizer_cache[handle] = [[prompt], [input]]
            else:
                handle = fastllm_lib.launch_response_str_llm_model(self.model, prompt.encode(),
                                                                ctypes.c_int(max_length), ctypes.c_int(0), ctypes.c_bool(do_sample), ctypes.c_float(top_p), ctypes.c_int(top_k),
                                                                ctypes.c_float(temperature), ctypes.c_float(repeat_penalty), ctypes.c_bool(False),
                                                                stop_token_len, stop_token_list);
            res = "";
            ret = b'';
            pending_tokens = []
            fail_cnt = 0;
            while True:
                if (self.save_history):
                    token = fastllm_lib.fetch_response_llm_model(self.model, handle)
                    if (token <= -1):
                        try:
                            cur_cache = self.current_tokenizer_cache.pop(handle)
                            self.tokenizer_cache.add(cur_cache[0], cur_cache[1])
                        except:
                            pass
                        break
                    ret += self._decode_fastllm_token(token)
                    pending_tokens.append(token)
                else:
                    ret += fastllm_lib.fetch_response_str_llm_model(self.model, handle);
                cur = "";
                try:
                    cur = ret.decode();
                    ret = b'';
                except:
                    fail_cnt += 1;
                    if (fail_cnt == 20):
                        break;
                    else:
                        continue;
                fail_cnt = 0;
                if (cur == "<flmeos>"):
                    break;
                if (self.save_history and handle in self.current_tokenizer_cache):
                    self.current_tokenizer_cache[handle][0].append(cur)
                    self.current_tokenizer_cache[handle][1].append([] + pending_tokens)
                    pending_tokens.clear()
                if one_by_one:
                    yield cur;
                else:
                    res += cur;
                    yield res;
    
    def add_cache(self,
                        prompt: str):
        if (self.hf_tokenizer != None):
            tokenizer = self.hf_tokenizer
            input = encode_hf_prompt(tokenizer, prompt);
            fastllm_lib.add_cache_llm_model(self.model, len(input), (ctypes.c_int * len(input))(*input));
        else:
            print("add_cache failed: need hf_tokenizer.")
            exit(0)
    
    def _is_clover(self):
        return (getattr(self, "config", None) or {}).get("model_type") == "clover_moe"

    def configure_pd(self, **options):
        if not hasattr(fastllm_lib, "configure_pd_llm_model"):
            raise RuntimeError("Rebuild FastLLM with Fast KV Manager support")
        fastllm_lib.configure_pd_llm_model.argtypes = [ctypes.c_int, ctypes.c_char_p]
        fastllm_lib.configure_pd_llm_model.restype = ctypes.c_bool
        fastllm_lib.get_pd_error.restype = ctypes.c_char_p
        if not fastllm_lib.configure_pd_llm_model(self.model, json.dumps(options, allow_nan=False).encode()):
            raise ValueError(fastllm_lib.get_pd_error().decode())

    def configure_clover(self, **options):
        if not self._is_clover():
            raise ValueError("Clover generation options require a Clover model")
        if not hasattr(fastllm_lib, "configure_clover_llm_model"):
            raise RuntimeError("Rebuild FastLLM with native Clover support")
        if not fastllm_lib.configure_clover_llm_model(
                self.model, json.dumps(options, allow_nan=False).encode()):
            raise ValueError(fastllm_lib.get_clover_error().decode())

    def _launch_clover(self, tokens, max_length, min_length, do_sample, top_p,
                       top_k, temperature, repeat_penalty, stop_token_ids, options):
        if not hasattr(fastllm_lib, "launch_response_clover_llm_model"):
            raise RuntimeError("Rebuild FastLLM with native Clover support")
        config = dict(getattr(self, "_clover_generation_config", {}))
        config.update(options or {})
        config.update(max_new_tokens=max_length, min_new_tokens=min_length,
                      do_sample=do_sample, top_p=top_p, top_k=top_k,
                      temperature=temperature, repetition_penalty=repeat_penalty,
                      stop_token_ids=list(stop_token_ids or []))
        handle = fastllm_lib.launch_response_clover_llm_model(
            self.model, len(tokens), (ctypes.c_int * len(tokens))(*tokens),
            json.dumps(config, allow_nan=False).encode())
        if handle < 0:
            raise ValueError(fastllm_lib.get_clover_error().decode())
        return handle

    def launch_stream_response(self,
                        query: Union[str, List[Dict[str, str]]],
                        history: List[Tuple[str, str]] = None,
                        max_length: int = 8192, min_length: int = 0, do_sample = None,
                        top_p = None, top_k = None, temperature = None, repeat_penalty = None,
                        one_by_one = True, stop_token_ids: List[int] = None, add_generation_prompt = True, 
                        images: List = None, videos: List = None, tools: List = None, enable_thinking = None,
                        thinking_effort = None, tool_choice = None,
                        chat_template_kwargs = None,
                        tool_call_constraint: Optional[Dict[str, Any]] = None,
                        clover_options: Optional[Dict[str, Any]] = None,
                        session_key: Optional[str] = None, _prepared_input_ids = None):
        session_bytes = (session_key or "").encode("utf-8")
        if len(session_bytes) > 512 or b"\0" in session_bytes:
            raise ValueError("session key must contain at most 512 UTF-8 bytes without NUL")
        def launch_text(name, *args):
            extended = getattr(fastllm_lib, name + "_with_session", None)
            if session_bytes and extended is not None:
                return extended(*args, session_bytes)
            return getattr(fastllm_lib, name)(*args)
        is_clover = self._is_clover()
        sampling_defaults = (self.default_generation_config if is_clover else
                             dict(do_sample=True, top_p=0.8, top_k=1, temperature=1.0, repetition_penalty=1.0))
        if do_sample is None:
            do_sample = sampling_defaults.get("do_sample", False)
        if top_p is None:
            top_p = sampling_defaults["top_p"]
        if top_k is None:
            top_k = sampling_defaults["top_k"]
        if temperature is None:
            temperature = sampling_defaults["temperature"]
        if repeat_penalty is None:
            repeat_penalty = sampling_defaults["repetition_penalty"]
        if is_clover and (images or videos or tool_call_constraint):
            raise ValueError("Clover currently supports text generation without constrained sampling")
        if enable_thinking is None:
            enable_thinking = self.enable_thinking
        pending_text_input_token_cache = getattr(
            self.thread_local_obj, "pending_text_input_token_cache", None)
        self.thread_local_obj.pending_text_input_token_cache = None
        self._apply_tool_call_constraint_to_native(tool_call_constraint)
        conversation = None
        if _prepared_input_ids is None:
            if isinstance(query, list):
                conversation = self.trans_conversation(query)
            elif (isinstance(query, str) and not self.direct_query and
                  self._get_architecture() == "Ernie5_5_MoeForCausalLM"):
                conversation = self.trans_conversation(self._build_messages(query, history or []))

        #print("query", query)
        #print("conversation", conversation)
        #print("tools", tools)

        multimodal_images = list(images or [])
        multimodal_videos = list(videos or [])
        if (len(multimodal_images) > 0 or len(multimodal_videos) > 0):
            self.validate_multimodal_request(has_video=bool(multimodal_videos))
            architecture = self._get_architecture()
            if architecture == "Inkling2LoopForConditionalGeneration":
                if conversation is None:
                    conversation = self._build_messages(query, history)
                ids, offsets = self._inkling_image_prompt(conversation, multimodal_images, multimodal_videos,
                    add_generation_prompt, enable_thinking, tools, thinking_effort, tool_choice, chat_template_kwargs)
                config, payload = image_payload(multimodal_images, offsets)
                stops, stop_ids = self.stop_token_ctypes(stop_token_ids)
                return fastllm_lib.launch_response_llm_model_multimodal(
                    self.model, len(ids), ids,
                    json.dumps(config).encode(), payload,
                    max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty,
                    False, stops, stop_ids)
            if (architecture == "CogVLMForCausalLM"):
                if (len(multimodal_videos) > 0):
                    raise ValueError("CogVLM does not support video input.")
                image_channels = int(self.config["vision_config"]["in_channels"])
                image_size = int(self.config["vision_config"]["image_size"])
                configs = {
                    "image_channels": image_channels,  
                    "image_height": image_size,
                    "image_width": image_size
                }
                des = json.dumps(configs)
                from torchvision import transforms
                transform = transforms.Compose(
                    [
                        transforms.Resize(
                            (image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC
                        ),
                        transforms.ToTensor(),
                        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
                    ]
                )
                image = transform(multimodal_images[0]).reshape([-1]).tolist()
                tokenizer = self.hf_tokenizer
                prompt = ""
                if (conversation != None and len(conversation) != 0):
                    prompt = apply_hf_chat_template(tokenizer, self.trans_conversation(conversation),
                                                    add_generation_prompt = add_generation_prompt,
                                                    tokenize = False,
                                                    enable_thinking = enable_thinking)
                else:
                    prompt = query if self.direct_query else self.get_prompt(query, history)
                input = encode_hf_prompt(tokenizer, prompt)
                stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
                handle = fastllm_lib.launch_response_llm_model_multimodal(self.model, len(input), (ctypes.c_int * len(input))(*input),
                                                            des.encode(), (ctypes.c_float * len(image))(*image),
                                                            max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty,
                                                            False, stop_token_len, stop_token_list)
                return handle
            elif self._is_deepseek_v41():
                if (len(multimodal_videos) > 0):
                    raise ValueError("DeepSeek-V4.1 does not support video input.")
                if (conversation is None or len(conversation) == 0):
                    prompt_text = query if self.direct_query else self.get_prompt(query, history)
                    conversation = [{"role": "user", "content": prompt_text}]
                native_inputs = self._prepare_deepseek_v41_multimodal(
                    conversation, multimodal_images, tools, enable_thinking, thinking_effort)
                payload_config, payload = build_deepseek_v41_multimodal_payload(native_inputs)
                payload_json = json.dumps(payload_config)
                payload_buffer = ctypes.create_string_buffer(payload) if payload else None
                input = native_inputs["input_ids"]
                stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
                handle = fastllm_lib.launch_response_llm_model_multimodal(
                    self.model, len(input), (ctypes.c_int * len(input))(*input),
                    payload_json.encode(), payload_buffer,
                    max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty,
                    False, stop_token_len, stop_token_list
                )
                return handle
            elif (architecture == "Gemma4ForConditionalGeneration"):
                if multimodal_videos:
                    raise ValueError("Gemma4 does not support video input.")
                tokenizer = self.hf_tokenizer
                if tokenizer is None:
                    raise ValueError("Gemma4 multimodal input requires a Hugging Face tokenizer.")

                gemma_conversation = None
                if (conversation != None and len(conversation) != 0):
                    gemma_conversation = normalize_gemma4_conversation(copy.deepcopy(conversation), len(multimodal_images))
                else:
                    prompt_text = query if self.direct_query else self.get_prompt(query, history)
                    gemma_conversation = normalize_gemma4_conversation(
                        [{"role": "user", "content": prompt_text}],
                        len(multimodal_images),
                    )

                native_inputs = prepare_gemma4_multimodal_inputs(
                    tokenizer = tokenizer,
                    model_dir = self.model_path if self.model_path else tokenizer.name_or_path,
                    model_config = self.config,
                    conversation = gemma_conversation,
                    images = multimodal_images,
                    add_generation_prompt = add_generation_prompt,
                    enable_thinking = enable_thinking,
                )
                payload_config, payload = build_gemma4_multimodal_payload(native_inputs, tokenizer)
                payload_json = json.dumps(payload_config)
                input = native_inputs["input_ids"]
                stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
                handle = fastllm_lib.launch_response_llm_model_multimodal(
                    self.model, len(input), (ctypes.c_int * len(input))(*input),
                    payload_json.encode(), (ctypes.c_float * len(payload))(*payload.tolist()),
                    max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty,
                    False, stop_token_len, stop_token_list
                )
                return handle
            elif self._uses_qwen35_vision():
                tokenizer = self.hf_tokenizer
                qwen_conversation = None
                if (conversation != None and len(conversation) != 0):
                    qwen_conversation = normalize_qwen35_conversation(
                        copy.deepcopy(conversation),
                        len(multimodal_images),
                        len(multimodal_videos),
                    )
                else:
                    prompt_text = query if self.direct_query else self.get_prompt(query, history)
                    qwen_conversation = normalize_qwen35_conversation(
                        [{"role": "user", "content": prompt_text}],
                        len(multimodal_images),
                        len(multimodal_videos),
                    )

                model_dir = self.model_path if self.model_path else (tokenizer.name_or_path if tokenizer is not None else "")
                native_inputs = prepare_qwen35_multimodal_inputs(
                    tokenizer = tokenizer,
                    model_dir = model_dir,
                    model_config = self.config,
                    conversation = qwen_conversation,
                    images = multimodal_images,
                    videos = multimodal_videos,
                    add_generation_prompt = add_generation_prompt,
                    enable_thinking = enable_thinking,
                    encode_fn = self.encode,
                    tools = tools,
                    tool_choice = tool_choice,
                    chat_template_kwargs = chat_template_kwargs,
                )
                payload_config, payload = build_qwen35_multimodal_payload(
                    native_inputs, tokenizer, model_config = self.config
                )
                payload_json = json.dumps(payload_config)
                payload_buffer = ctypes.create_string_buffer(payload) if payload else None
                input = native_inputs["input_ids"]
                stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
                handle = fastllm_lib.launch_response_llm_model_multimodal(
                    self.model, len(input), (ctypes.c_int * len(input))(*input),
                    payload_json.encode(), payload_buffer,
                    max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty,
                    False, stop_token_len, stop_token_list
                )
                return handle
            elif (architecture == "Step3p7ForConditionalGeneration"):
                tokenizer = self.hf_tokenizer
                if (conversation != None and len(conversation) != 0):
                    step_conversation = normalize_step3p7_conversation(
                        copy.deepcopy(conversation),
                        len(multimodal_images),
                        len(multimodal_videos),
                    )
                else:
                    prompt_text = query if self.direct_query else self.get_prompt(query, history)
                    step_conversation = normalize_step3p7_conversation(
                        [{"role": "user", "content": prompt_text}],
                        len(multimodal_images),
                        len(multimodal_videos),
                    )

                model_dir = self.model_path if self.model_path else (tokenizer.name_or_path if tokenizer is not None else "")
                native_inputs = prepare_step3p7_multimodal_inputs(
                    tokenizer = tokenizer,
                    model_dir = model_dir,
                    model_config = self.config,
                    conversation = step_conversation,
                    images = multimodal_images,
                    videos = multimodal_videos,
                    add_generation_prompt = add_generation_prompt,
                    enable_thinking = enable_thinking,
                    encode_fn = self.encode,
                )
                payload_config, payload = build_step3p7_multimodal_payload(native_inputs)
                payload_json = json.dumps(payload_config)
                payload_buffer = ctypes.create_string_buffer(payload) if payload else None
                input = native_inputs["input_ids"]
                stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
                handle = fastllm_lib.launch_response_llm_model_multimodal(
                    self.model, len(input), (ctypes.c_int * len(input))(*input),
                    payload_json.encode(), payload_buffer,
                    max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty,
                    False, stop_token_len, stop_token_list
                )
                return handle
            else:
                raise ValueError(f"{architecture or 'This model'} does not support image or video input.")

        if (self._can_apply_hf_chat_template() or
                self._uses_hf_deepseek_v4_tokenizer()):
            tokenizer = self.hf_tokenizer
            type = None
            if (hasattr(tokenizer, "name") 
                and tokenizer.name == "GLMTokenizer" 
                and hasattr(tokenizer, "build_chat_input")):
                type = "ChatGLM3"
            if (not(history)):
                history = [];
            can_reuse_token_count = False
            if _prepared_input_ids is not None:
                input = _prepared_input_ids
                can_reuse_token_count = True
            elif (type == "ChatGLM3"):
                input = tokenizer.build_chat_input(query, history=history)["input_ids"].reshape(-1).tolist()
            else:
                prompt = ""
                direct_template_tokens = None
                can_reuse_token_count = (
                    conversation is not None and len(conversation) != 0 and
                    pending_text_input_token_cache is not None and
                    _same_template_input(pending_text_input_token_cache.get("conversation"), conversation) and
                    pending_text_input_token_cache.get("add_generation_prompt") == add_generation_prompt and
                    pending_text_input_token_cache.get("enable_thinking") == enable_thinking and
                    _same_template_input(pending_text_input_token_cache.get("tools"), tools) and
                    pending_text_input_token_cache.get("thinking_effort") == thinking_effort and
                    _same_template_input(pending_text_input_token_cache.get("tool_choice"), tool_choice) and
                    _same_template_input(pending_text_input_token_cache.get("chat_template_kwargs"), chat_template_kwargs))
                if can_reuse_token_count:
                    input = pending_text_input_token_cache["input_ids"]
                elif (conversation != None and len(conversation) != 0):
                    if self._uses_hf_deepseek_v4_tokenizer():
                        encode_messages = self._deepseek_encode_messages(
                            thinking_effort)
                        thinking_mode = (
                            "thinking" if enable_thinking else "chat")
                        rendered_conversation = self._inject_deepseek_v4_tools(
                            copy.deepcopy(conversation), tools)
                        prompt = encode_messages(
                            rendered_conversation,
                            thinking_mode=thinking_mode)
                    elif self._uses_python_chat_renderer():
                        direct_template_tokens = apply_hf_chat_template(
                            tokenizer,
                            self.trans_conversation(conversation),
                            add_generation_prompt = add_generation_prompt,
                            tokenize = True,
                            enable_thinking = enable_thinking,
                            tools = tools,
                            thinking_alias = True,
                            thinking_effort = thinking_effort,
                            tool_choice = tool_choice,
                            chat_template_kwargs = chat_template_kwargs)
                    else:
                        prompt = apply_hf_chat_template(
                            tokenizer,
                            self.trans_conversation(conversation),
                            add_generation_prompt = add_generation_prompt,
                            tokenize = False,
                            enable_thinking = enable_thinking,
                            tools = tools,
                            thinking_alias = True,
                            thinking_effort = thinking_effort,
                            tool_choice = tool_choice,
                            chat_template_kwargs = chat_template_kwargs)
                else:
                    prompt = query if self.direct_query else self.get_prompt(query, history)
                if not can_reuse_token_count:
                    if direct_template_tokens is not None:
                        input = direct_template_tokens
                    elif (self.save_history):
                        input = self.tokenizer_cache.tokenize_with_cache(tokenizer, prompt)
                    else:
                        input = encode_hf_prompt(tokenizer, prompt)
                #print("prompt", prompt[:100])
                #print("input", input[:100])

            stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
            if is_clover:
                handle = self._launch_clover(input, max_length, min_length, do_sample, top_p,
                    top_k, temperature, repeat_penalty, stop_token_ids, clover_options)
            else:
                native_type = ctypes.c_int * len(input)
                native_ids = (native_type.from_buffer(input) if isinstance(input, array) and input.typecode == 'i'
                              else native_type(*input))
                handle = launch_text("launch_response_llm_model", self.model, len(input), native_ids,
                                                            max_length, min_length, do_sample, top_p, top_k, temperature, repeat_penalty,
                                                            False, stop_token_len, stop_token_list)
            if (self.save_history):
                if can_reuse_token_count:
                    # Native KV history is independent of this Python text
                    # cache. Reused IDs have no rendered prompt snapshot; an
                    # empty snapshot would match unrelated future requests.
                    self.current_tokenizer_cache.pop(handle, None)
                else:
                    self.current_tokenizer_cache[handle] = [[prompt], [input]]
            return handle
        else:
            prompt = ""
            if (conversation != None and len(conversation) != 0):
                if self._is_qwen35():
                    prompt = self._render_qwen35_text_prompt(
                        conversation, add_generation_prompt, enable_thinking)
                elif self._is_deepseek_v4() and not self.force_chat_template:
                    encode_messages = self._deepseek_encode_messages(
                        thinking_effort)
                    thinking_mode = "thinking" if enable_thinking else "chat"
                    conversation = self._inject_deepseek_v4_tools(conversation, tools)
                    prompt = encode_messages(conversation, thinking_mode=thinking_mode)
                else:
                    prompt = self.apply_chat_template(conversation)
            else:
                prompt = query if self.direct_query else self.get_prompt(query, history)
            stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
            if is_clover:
                input = self.tokenizer_encode_string(prompt)
                return self._launch_clover(input, max_length, min_length, do_sample, top_p,
                    top_k, temperature, repeat_penalty, stop_token_ids, clover_options)
            if (self.save_history):
                input = self.tokenizer_cache.tokenize_with_cache(self, prompt)
                handle = launch_text("launch_response_llm_model", self.model, len(input), (ctypes.c_int * len(input))(*input),
                                                            ctypes.c_int(max_length), ctypes.c_int(min_length), ctypes.c_bool(do_sample), ctypes.c_float(top_p), ctypes.c_int(top_k),
                                                            ctypes.c_float(temperature), ctypes.c_float(repeat_penalty), ctypes.c_bool(False),
                                                            stop_token_len, stop_token_list)
                self.current_tokenizer_cache[handle] = [[prompt], [input]]
            else:
                handle = launch_text("launch_response_str_llm_model", self.model, prompt.encode(),
                                                                ctypes.c_int(max_length), ctypes.c_int(min_length), ctypes.c_bool(do_sample), ctypes.c_float(top_p), ctypes.c_int(top_k),
                                                                ctypes.c_float(temperature), ctypes.c_float(repeat_penalty), ctypes.c_bool(False),
                                                                stop_token_len, stop_token_list)
            return handle
    
    def abort_handle(self, handle):
        # print("into force abort")
        if (self.save_history):
            try:
                cur = self.current_tokenizer_cache.pop(handle)
                self.tokenizer_cache.add(cur[0], cur[1])
            except:
                pass
        fastllm_lib.abort_response_llm_model(self.model, handle)

    def get_response_statistics(self, handle):
        cached_input_tokens = ctypes.c_int(0)
        missed_input_tokens = ctypes.c_int(0)
        output_tokens = ctypes.c_int(0)
        found = fastllm_lib.get_response_statistics_llm_model(
            self.model, handle,
            ctypes.byref(cached_input_tokens),
            ctypes.byref(missed_input_tokens),
            ctypes.byref(output_tokens))
        if not found:
            return None
        result = {
            "cached_input_tokens": cached_input_tokens.value,
            "missed_input_tokens": missed_input_tokens.value,
            "output_tokens": output_tokens.value,
        }
        observation = self.get_response_observation(handle)
        if observation is not None:
            result.update(observation)
        return result

    def get_response_observation(self, handle):
        if _get_response_observation is None:
            return None
        cached = ctypes.c_int(0)
        missed = ctypes.c_int(0)
        output = ctypes.c_int(0)
        native_handle = ctypes.c_ulonglong(0)
        segment_buffer = ctypes.create_string_buffer(16384)
        found = _get_response_observation(
            self.model, handle, ctypes.byref(cached), ctypes.byref(missed),
            ctypes.byref(output), ctypes.byref(native_handle),
            segment_buffer, ctypes.sizeof(segment_buffer))
        if not found:
            return None
        segments = []
        encoded = segment_buffer.value.decode("utf-8", errors="replace")
        for row in filter(None, encoded.split(";")):
            values = {}
            for item in row.split(","):
                key, separator, value = item.partition("=")
                if not separator:
                    continue
                if key in {"source_tokens", "effective_reused_tokens"}:
                    try:
                        values[key] = int(value)
                    except ValueError:
                        continue
                elif key in {"lookup_ms", "restore_ms", "read_mib_s", "restore_tokens_s"}:
                    try:
                        values[key] = float(value)
                    except ValueError:
                        continue
                else:
                    values[key] = value
            if values:
                segments.append(values)
        return {
            "native_handle": int(native_handle.value),
            "effective_reused_tokens": sum(
                max(0, int(row.get("effective_reused_tokens", 0))) for row in segments),
            "cache_segments": segments,
            "cached_input_tokens": cached.value,
            "missed_input_tokens": missed.value,
            "output_tokens": output.value,
        }

    def get_request_status(self, handle, public_request_id):
        if _get_request_status is None or handle is None:
            return None
        buffer = ctypes.create_string_buffer(16384)
        if not _get_request_status(self.model, handle, str(public_request_id).encode("utf-8"),
                                   buffer, ctypes.sizeof(buffer)):
            return None
        return dict(item.split("=", 1) for item in buffer.value.decode("ascii").split()
                    if "=" in item)

    def get_request_diagnostics(self, handle, public_request_id):
        # Independent native registry only: no normal status/capacity/model locks.
        if _get_request_diagnostics is None or handle is None:
            return None
        buffer = ctypes.create_string_buffer(65536)
        if not _get_request_diagnostics(self.model, handle,
                str(public_request_id).encode("utf-8"), buffer, ctypes.sizeof(buffer)):
            return None
        return dict(item.split("=", 1) for item in buffer.value.decode("ascii").split()
                    if "=" in item)

    def register_request_observation(self, handle, public_request_id):
        if _register_request_observation is not None:
            _register_request_observation(
                self.model, handle, str(public_request_id).encode("utf-8"))

    def unregister_request_observation_by_id(self, handle, public_request_id):
        if _unregister_request_observation_by_id is not None:
            _unregister_request_observation_by_id(
                self.model, handle, str(public_request_id).encode("utf-8"))

    def unregister_request_observation(self, handle, public_request_id=None):
        if public_request_id is not None:
            self.unregister_request_observation_by_id(handle, public_request_id)
            return
    def unregister_request_observation_scoped(self, handle, public_request_id):
        if _unregister_request_observation_checked is not None:
            _unregister_request_observation_checked(
                self.model, handle, str(public_request_id).encode("utf-8"))
        # Do not erase an unverified reused handle when paired with an older ABI.

    def unregister_request_observation(self, handle):
        if _unregister_request_observation is not None:
            _unregister_request_observation(self.model, handle)

    @staticmethod
    def next_observation_sequence():
        if _next_observation_seq is None:
            return None
        return int(_next_observation_seq())
    
    def _raise_prompt_too_long(self, handle):
        if self.save_history:
            self.current_tokenizer_cache.pop(handle, None)
        raise PromptTooLongError()

    def _raise_capacity_unavailable(self, handle):
        if self.save_history:
            self.current_tokenizer_cache.pop(handle, None)
        raise CapacityUnavailableError()

    def _raise_native_forward_failed(self, handle):
        if self.save_history:
            self.current_tokenizer_cache.pop(handle, None)
        raise RuntimeError("native packed multimodal forward failed; see the matching native request error")

    def stream_response_handle(self, handle):
        if (self._can_apply_hf_chat_template() or
                self._uses_hf_deepseek_v4_tokenizer()):
            tokenizer = self.hf_tokenizer
            tokens = []
            while True:
                if not(fastllm_lib.can_fetch_response_llm_model(self.model, handle)):
                    continue
                cur = fastllm_lib.fetch_response_llm_model(self.model, handle)
                if (cur <= -1):
                    if (cur == -2):
                        self._raise_prompt_too_long(handle)
                    if (cur == -3):
                        self._raise_capacity_unavailable(handle)
                    if (cur == -4):
                        self._raise_native_forward_failed(handle)
                    if (cur == -5):
                        raise RuntimeError("Native model generation failed; see server log for details")
                    break
                tokens.append(cur)
                ret = tokenizer.decode(tokens)
                if (ret.encode().find(b'\xef\xbf\xbd') == -1):
                    tokens.clear()
                    yield ret
                else:
                    yield ""
            if len(tokens) > 0:
                yield tokenizer.decode(tokens)
        else:
            res = ""
            ret = b''
            pending_tokens = []
            fail_cnt = 0
            while True:
                if not(fastllm_lib.can_fetch_response_llm_model(self.model, handle)):
                    continue
                token = fastllm_lib.fetch_response_llm_model(self.model, handle)
                if token == -2:
                    self._raise_prompt_too_long(handle)
                if token == -3:
                    self._raise_capacity_unavailable(handle)
                if token == -4:
                    self._raise_native_forward_failed(handle)
                if token == -5:
                    raise RuntimeError("Native model generation failed; see server log for details")
                if (self.save_history and handle in self.current_tokenizer_cache):
                    if (token <= -1):
                        try:
                            cur_cache = self.current_tokenizer_cache.pop(handle)
                            self.tokenizer_cache.add(cur_cache[0], cur_cache[1])
                        except:
                            pass
                        break
                    ret += self._decode_fastllm_token(token)
                    pending_tokens.append(token)
                else:
                    if token <= -1:
                        break
                    ret += self._decode_fastllm_token(token)
                cur = ""
                try:
                    cur = ret.decode()
                    ret = b''
                except:
                    fail_cnt += 1
                    if (fail_cnt == 20):
                        break
                    else:
                        continue
                fail_cnt = 0
                if (cur == "<flmeos>"):
                    break
                if (self.save_history and handle in self.current_tokenizer_cache):
                    self.current_tokenizer_cache[handle][0].append(cur)
                    self.current_tokenizer_cache[handle][1].append([] + pending_tokens)
                    pending_tokens.clear()
                yield cur

    async def stream_response_handle_async(self, handle, response_statistics = None,
                                           on_native_context_released = None):
        try:
            from .async_output import open_output_stream
        except ImportError:
            from async_output import open_output_stream
        source = open_output_stream(fastllm_lib, self.model, handle)
        try:
            async for text in self._stream_response_handle_async(
                    handle, response_statistics, source,
                    on_native_context_released = on_native_context_released):
                yield text
        finally:
            if source is not None:
                source.close()

    async def _stream_response_handle_async(self, handle, response_statistics, source,
                                            on_native_context_released = None):
        import time
        is_prefill = True
        start_time = time.time()

        # DSpark commits at most a small speculative block per scheduler turn,
        # but more than one block may be ready when the HTTP consumer is slow.
        # Drain a generous bounded batch through one C call and one scheduler
        # mutex acquisition.
        fetch_batch_capacity = 64
        fetch_batch_buffer = (ctypes.c_int * fetch_batch_capacity)() if source is None else None
        fetch_statistics = (ctypes.c_int * 3)()

        def fetch_ready_tokens():
            count = fastllm_lib.fetch_response_tokens_batch_with_statistics_llm_model(
                self.model, handle, fetch_batch_buffer,
                fetch_batch_capacity, fetch_statistics)
            if count <= 0:
                return count, []
            return count, [fetch_batch_buffer[i] for i in range(count)]

        async def fetch_tokens():
            if source is None:
                return await asyncio.to_thread(fetch_ready_tokens)
            count, tokens, statistics = await source.read()
            for i, value in enumerate(statistics):
                fetch_statistics[i] = value
            return count, tokens

        def capture_response_statistics():
            # The terminal fetch releases the handle. Only use the snapshot
            # returned by that same call; a lookup could read a new request.
            if response_statistics is not None and fetch_statistics[0] >= 0:
                response_statistics.update(zip(
                    ("cached_input_tokens", "missed_input_tokens", "output_tokens"),
                    fetch_statistics))

        if (self._can_apply_hf_chat_template() or
                self._uses_hf_deepseek_v4_tokenizer()):
            tokenizer = self.hf_tokenizer
            tokens = []
            finished = False
            while not finished:
                count, ready_tokens = await fetch_tokens()
                if count == 0:
                    if (is_prefill and time.time() - start_time > 5):
                        start_time = time.time()
                        yield ""
                    continue
                is_prefill = False
                if count <= -1:
                    # The native fetch has already deleted this context. Retire
                    # its API ownership before any buffered tail is yielded.
                    # Never sample a bare handle again after native release.
                    if on_native_context_released is not None:
                        on_native_context_released()
                    if count == -2:
                        self._raise_prompt_too_long(handle)
                    if count == -3:
                        self._raise_capacity_unavailable(handle)
                    if count == -4:
                        self._raise_native_forward_failed(handle)
                    if count == -5:
                        raise RuntimeError("Native model generation failed; see server log for details")
                    if (self.save_history):
                        try:
                            cur = self.current_tokenizer_cache.pop(handle)
                            self.tokenizer_cache.add(cur[0], cur[1])
                        except:
                            pass
                    break

                capture_response_statistics()
                # Decode at the original token boundaries and only coalesce
                # the yielded text. This keeps byte-fallback handling and exact
                # output text identical to the one-token streaming path.
                ready_text = ""
                for token in ready_tokens:
                    tokens.append(token)
                    ret = tokenizer.decode(tokens)
                    if ret.encode().find(b'\xef\xbf\xbd') == -1:
                        if (self.save_history and
                                handle in self.current_tokenizer_cache):
                            self.current_tokenizer_cache[handle][0].append(ret)
                            self.current_tokenizer_cache[handle][1].append(
                                [] + tokens)
                        tokens.clear()
                        ready_text += ret
                yield ready_text
            if len(tokens) > 0:
                if (self.save_history and handle in self.current_tokenizer_cache):
                    self.current_tokenizer_cache[handle][0].append(tokenizer.decode(tokens))
                    self.current_tokenizer_cache[handle][1].append([] + tokens)
                yield tokenizer.decode(tokens)
        else:
            res = ""
            ret = b''
            pending_tokens = []
            fail_cnt = 0
            while True:
                count, ready_tokens = await fetch_tokens()
                if count == 0:
                    continue
                if count <= -1:
                    # The native fetch has already deleted this context. Retire
                    # its API ownership before any buffered tail is yielded.
                    # Never sample a bare handle again after native release.
                    if on_native_context_released is not None:
                        on_native_context_released()
                    if count == -2:
                        self._raise_prompt_too_long(handle)
                    if count == -3:
                        self._raise_capacity_unavailable(handle)
                    if count == -4:
                        self._raise_native_forward_failed(handle)
                    if count == -5:
                        raise RuntimeError("Native model generation failed; see server log for details")
                    if (self.save_history and
                            handle in self.current_tokenizer_cache):
                        try:
                            cur = self.current_tokenizer_cache.pop(handle)
                            self.tokenizer_cache.add(cur[0], cur[1])
                        except:
                            pass
                    break
                capture_response_statistics()
                for token in ready_tokens:
                    ret += self._decode_fastllm_token(token)
                    if (self.save_history and
                            handle in self.current_tokenizer_cache):
                        pending_tokens.append(token)
                cur = ""
                try:
                    cur = ret.decode()
                    ret = b''
                except:
                    fail_cnt += 1
                    if (fail_cnt == 20):
                        break
                    else:
                        continue
                fail_cnt = 0
                if (cur == "<flmeos>"):
                    break
                if (self.save_history and handle in self.current_tokenizer_cache):
                    self.current_tokenizer_cache[handle][0].append(cur)
                    self.current_tokenizer_cache[handle][1].append([] + pending_tokens)
                    pending_tokens.clear()
                yield cur
                    
    async def stream_response_async(self,
                        query: Union[str, List[Dict[str, str]]],
                        history: List[Tuple[str, str]] = None,
                        max_length: int = 8192, do_sample = True, top_p = 0.8, top_k = 1, temperature = 1.0, repeat_penalty = 1.0,
                        one_by_one = True, stop_token_ids: List[int] = None, add_generation_prompt = True):
        handle = self.launch_stream_response(query, history, max_length, 0, do_sample, top_p, top_k, temperature, 
                                             repeat_penalty, one_by_one, stop_token_ids, add_generation_prompt)
        async for ret in self.stream_response_handle_async(handle):
            yield ret

    def stream_response_raw(self,
                            input_tokens: List[int],
                            max_length: int = 8192, do_sample = True, top_p = 0.8, top_k = 1, temperature = 1.0, repeat_penalty = 1.0,
                            one_by_one = True,
                            stop_token_ids: List[int] = None
                            ):
        stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
        handle = fastllm_lib.launch_response_llm_model(self.model, len(input_tokens),
                                                       (ctypes.c_int * len(input_tokens))(*input_tokens),
                                                       ctypes.c_int(max_length), ctypes.c_int(0), ctypes.c_bool(do_sample), ctypes.c_float(top_p), ctypes.c_int(top_k),
                                                       ctypes.c_float(temperature), ctypes.c_float(repeat_penalty), ctypes.c_bool(False),
                                                       stop_token_len, stop_token_list)

        # 可能遇到长尾char需要多个token才能够生成，所以只返回bytes，string.decode策略交给外部
        # 方便统计输出token数量，和控制不完整utf8时候解码的逻辑

        total_bytes = b''
        while True:
            cur_token = fastllm_lib.fetch_response_llm_model(self.model, handle)
            if cur_token <= -1:
                break

            cur_bytes = self.tokenizer_decode_token(cur_token)

            if one_by_one:
                yield cur_bytes
            else:
                total_bytes += cur_bytes
                yield total_bytes

    def chat(self, tokenizer, query: str, history: List[Tuple[str, str]] = None, max_length: int = 8192,
             do_sample = True, top_p = 0.8, top_k = 1, temperature = 1.0, repeat_penalty = 1.0, stop_token_ids: List[int] = None, **kwargs):
        if (not(history)):
            history = [];
        prompt = query if self.direct_query else self.get_prompt(query, history);
        input = encode_hf_prompt(tokenizer, prompt);
        stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
        handle = fastllm_lib.launch_response_llm_model(self.model, len(input), (ctypes.c_int * len(input))(*input),
                                                       max_length, 0, do_sample, top_p, top_k, temperature, repeat_penalty,
                                                       False, stop_token_len, stop_token_list);

        result = [];
        while True:
            cur = fastllm_lib.fetch_response_llm_model(self.model, handle);
            if (cur <= -1):
                break;
            result.append(cur);
        response = tokenizer.decode(result);
        history = history + [(query, response)];
        return response, history
    
    def stream_chat(self, tokenizer, query: str, history: List[Tuple[str, str]] = None, past_key_values = None,
                    max_length: int = 8192, do_sample = True, top_p = 0.8, top_k = 1, temperature = 1.0, repeat_penalty = 1.0,
                    return_past_key_values = False, stop_token_ids: List[int] = None, **kwargs) -> str:
        type = None
        if (hasattr(tokenizer, "name") 
            and tokenizer.name == "GLMTokenizer" 
            and hasattr(tokenizer, "build_chat_input")):
            type = "ChatGLM3"

        if (not(history)):
            history = [];
        
        if (type == "ChatGLM3"):
            input = tokenizer.build_chat_input(query, history=history)["input_ids"].reshape(-1).tolist()
        else:
            prompt = query if self.direct_query else self.get_prompt(query, history);
            input = encode_hf_prompt(tokenizer, prompt);

        stop_token_len, stop_token_list = self.stop_token_ctypes(stop_token_ids)
        handle = fastllm_lib.launch_response_llm_model(self.model, len(input), (ctypes.c_int * len(input))(*input),
                                                       max_length, 0, do_sample, top_p, top_k, temperature, repeat_penalty,
                                                       False, stop_token_len, stop_token_list);
        tokens = [];
        while True:
            cur = fastllm_lib.fetch_response_llm_model(self.model, handle);
            if (cur <= -1):
                break;
            tokens.append(cur);
            response = tokenizer.decode(tokens);
            new_history = history + [(query, response)];
            if (type == "ChatGLM3"):
                new_history = history
                new_history.append({"role": "user", "content": query})
                new_history.append({"role": "assistant", "metadata": "", "content": response})
            if return_past_key_values:
                yield response, new_history, None;
            else:
                yield response, new_history;

    def set_adapter(self, name: str):
        fastllm_lib.set_adapter(self.model, str(name).encode())
    
    def disable_adapter(self):
        fastllm_lib.disable_adapter(self.model)
    
    def release_memory(self):
        try:
            from .async_output import close_output_reader
        except ImportError:
            from async_output import close_output_reader
        close_output_reader(fastllm_lib, self.model)
        fastllm_lib.release_memory(self.model)
    
    def configure_host_prefix_cache(self, size_bytes: int = 0, *, kv_bytes=None, swa_bytes=None):
        if __package__:
            from .util import prefix_cache_budget
        else:
            from util import prefix_cache_budget
        prefix_cache_budget(size_bytes, kv_bytes, swa_bytes)
        args = [self.model, size_bytes]
        if kv_bytes is None and swa_bytes is None:
            configure = fastllm_lib.configure_host_prefix_cache
            configure.argtypes = [ctypes.c_int, ctypes.c_uint64]
        else:
            configure = fastllm_lib.configure_host_prefix_cache_budgets
            configure.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_int64, ctypes.c_int64]
            args.extend(-1 if n is None else n for n in (kv_bytes, swa_bytes))
        configure.restype = ctypes.c_bool
        if not configure(*args):
            raise ValueError("Local FastKV L2 needs a warmed Naive paged GPU model with history enabled")

    def set_save_history(self, save: bool):
        if (getattr(self, "kvmem_enabled", False) and save and
                not fastllm_lib.supports_kvmem_prefix_cache_llm_model(self.model)):
            raise ValueError("This model's KVMem backend does not support history caching")
        if hasattr(fastllm_lib, "try_set_save_history"):
            setter = fastllm_lib.try_set_save_history
            setter.argtypes = [ctypes.c_int, ctypes.c_bool]
            setter.restype = ctypes.c_bool
            if not setter(self.model, save):
                raise ValueError("Enable history before warmup to reserve GPU window slots")
        else:
            fastllm_lib.set_save_history(self.model, save)
        self.save_history = bool(save)

    def set_atype(self, atype: str):
        if self._is_clover() and atype not in ("bf16", "bfloat16", "fp16", "float16"):
            raise ValueError("Clover activations must be BF16 or FP16")
        if getattr(self, "kvmem_enabled", False):
            raise ValueError("Set compute dtype before configuring KVMem")
        fastllm_lib.set_model_atype(self.model, str(atype).encode())

    def set_moe_atype(self, moe_atype: str):
        fastllm_lib.set_model_moe_atype(self.model, str(moe_atype).encode())

    def set_kv_cache_dtype(self, kv_cache_dtype: str):
        if self._is_clover() and kv_cache_dtype not in ("bf16", "bfloat16", "fp16", "float16"):
            raise ValueError("Clover attention KV must be BF16 or FP16")
        if getattr(self, "kvmem_enabled", False):
            raise ValueError("Set KV dtype before configuring KVMem")
        fastllm_lib.set_model_kv_cache_dtype(self.model, str(kv_cache_dtype).encode())

    def configure_dspark_parallel(self, size: int, *, replicas: bool):
        configure = fastllm_lib.configure_dspark_parallel_llm_model
        configure.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_bool]
        configure.restype = ctypes.c_char_p
        error = configure(self.model, size, replicas)
        if error:
            raise ValueError(error.decode("utf-8", errors="replace"))

    def configure_attention_parallel(self, size: int):
        setter = getattr(fastllm_lib, "configure_attention_parallel_llm_model", None)
        if setter is None:
            if size != 1:
                raise RuntimeError("Native library does not support attention DP; rebuild it first")
            return
        error = setter(self.model, size)
        if error:
            raise ValueError(error.decode("utf-8", errors="replace"))
        self._attention_dp_size = size

    def validate_multimodal_request(self, *, has_video=False):
        if has_video and getattr(self, "no_video", False):
            raise ValueError("Video input is disabled by --no_video.")
        if getattr(self, "_attention_dp_size", 1) > 1:
            query = getattr(fastllm_lib, "get_multimodal_request_error", None)
            reason = query(self.model) if query else None
            if reason:
                raise ValueError(reason.decode("utf-8", errors="replace"))
        if getattr(self, "kvmem_enabled", False):
            raise ValueError("KVMem currently supports text-only requests")

    def warmup(self, pd_prefill=False):
        if isinstance(pd_prefill, dict):
            plan = fastllm_lib.plan_pd_prefill_llm_model
            plan.argtypes = [ctypes.c_int, ctypes.c_char_p]
            plan.restype = ctypes.c_bool
            if not plan(self.model, json.dumps(pd_prefill, allow_nan=False).encode()):
                fastllm_lib.get_pd_error.restype = ctypes.c_char_p
                raise ValueError(fastllm_lib.get_pd_error().decode())
        warmup = fastllm_lib.warmup_llm_model
        if pd_prefill:
            warmup = getattr(fastllm_lib, "warmup_pd_prefill_llm_model", warmup)
        error = warmup(self.model)
        if error:
            raise RuntimeError(error.decode("utf-8", errors="replace"))
        self._refresh_context_config()

    def persistent_prefix_cache_statistics(self):
        get_stats = getattr(fastllm_lib, "get_persistent_prefix_cache_statistics", None)
        if get_stats is None:
            raise RuntimeError("Loaded native library lacks persistent-cache statistics")
        get_stats.argtypes = [ctypes.c_int]
        get_stats.restype = ctypes.c_char_p
        return json.loads(get_stats(self.model).decode("utf-8"))

    def set_moe_experts(self, experts: int):
        fastllm_lib.set_moe_experts(self.model, experts)

    def close_persistent_prefix_admission(self):
        # §13 第 2 条：关闭新准入（在排空之前调用），在途作业不受影响。
        close = getattr(fastllm_lib, "close_persistent_prefix_admission", None)
        if close is not None:
            close.argtypes = [ctypes.c_int]
            close.restype = None
            close(self.model)

    def wait_persistent_prefix_cache(self, timeout = 30.0):
        # §13 第 3/4/6 条：排空后台提交；native 侧已包含 GPU lease 与 host 信用
        # 归零判定，超时会显式失败并打印原因（这里只如实返回结果）。
        wait = getattr(fastllm_lib, "wait_persistent_prefix_cache", None)
        if wait is None:
            return True
        wait.argtypes = [ctypes.c_int, ctypes.c_int]
        wait.restype = ctypes.c_bool
        return bool(wait(self.model, int(timeout * 1000)))
    
    def set_cuda_shared_expert(self, cuda_shared_expert: bool):
        fastllm_lib.set_cuda_shared_expert(cuda_shared_expert)

    def set_kvmem(self, *, enabled=True, max_tokens=32768, resident_tokens=8192,
                  sink_tokens=128, recent_tokens=2048, retrieval_tokens=4096,
                  prefill_tokens=512, host_mib=8192, retrieval_interval=64, sliding_host_tokens=0):
        """Opt into host-backed KV before warmup.

        Inkling keeps full global KV and bounded sliding KV in mapped host memory and caches
        resident_tokens per request and layer on CUDA, sharded under TP. Target
        KV can be FP16/BF16/FP32/FP8, draft KV is FP16. host_mib budgets all
        requests and ranks. Target global layers retrieve scored history pages,
        keeping their original positions. Local attention keeps its window.
        sliding_host_tokens sets the requested retained history for sliding layers (0 uses their native window).
        Draft attention follows its native rules.
        Qwen3/3.5 use sparse retrieval on one GPU, changing attention once the
        resident budget is exceeded. FP16/BF16 activations support matching KV or FP8 E4M3 KV.
        Qwen3.5 also supports DFlash/MTP.
        Qwen4/QSA in Hybrid execution mode keeps the original selection and stores
        FP16, FP8 E4M3 or block-scaled FP4 E2M1 KV in pinned host memory, caching at most resident_tokens per layer
        on its CUDA device. Prefill temporarily stages one full attention layer
        on each device, reusing that workspace between layers. This also supports
        PP/TP and CUDA Graph; sink/recent/retrieval policy parameters do not apply
        to native QSA. Pure GPU and CPU execution modes do not enable Qwen4 KVMem.
        Qwen4 resident_tokens is per request and must be divisible by 4. Set
        max_batch before KVMem to serve concurrent requests. max_tokens bounds
        each request and --tokens bounds their combined KV reservation (default:
        max_batch * max_tokens). host_mib must cover the pool and per-slot
        padding. Allow extra host memory for the uncompressed QSA index mirror.
        Cross-request prefix reuse is disabled. MiMo/Naive N0.5 supports CUDA TP with an explicit
        max_batch set before KVMem, BF16/FP8 KV and CUDA Graph. Its Indexer stays
        on GPU and preserves exact TopK; prefill stages one layer at a time.
        MiMo KVMem supports DSpark, shared paged prefixes and GPU SWA/draft checkpoints.
        Draft KV remains on GPU; target verification unions sparse queries per request,
        splitting them into bounded batches when resident_tokens is small.
        Its global physical pool can be set with set_max_tokens / --tokens before
        configuring KVMem, independently of the per-request max_tokens limit.
        host_mib covers all requests, ranks and KV layers (including graph padding).
        For Qwen3/3.5, token budgets except max_tokens must align to the KV page.
        retrieval_interval controls their speculative score reuse in committed
        tokens; it need not be page aligned. Use 1 to refresh every verify round.
        """
        values = (max_tokens, resident_tokens, sink_tokens, recent_tokens,
                  retrieval_tokens, prefill_tokens)
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be bool")
        if any(type(value) is not int or not 0 <= value <= 2147483647 for value in (*values, sliding_host_tokens)):
            raise ValueError("KVMem token budgets must be nonnegative 32-bit integers")
        if type(host_mib) is not int or not 0 < host_mib < (1 << 44):
            raise ValueError("host_mib must be a positive integer below 2**44")
        if type(retrieval_interval) is not int or not 1 <= retrieval_interval <= 2147483647:
            raise ValueError("retrieval_interval must be a positive 32-bit integer")
        params = (self.model, enabled, *values, host_mib << 20, retrieval_interval)
        if hasattr(fastllm_lib, "set_kvmem_llm_model_v2"):
            error = fastllm_lib.set_kvmem_llm_model_v2(*params, sliding_host_tokens)
        else:
            if self.get_type() == "inkling2_loop":
                if enabled and sliding_host_tokens < max_tokens:
                    raise ValueError("Bounded Inkling host KV requires an updated FastLLM library")
            elif sliding_host_tokens:
                raise ValueError("sliding_host_tokens is supported for Inkling KVMem")
            error = fastllm_lib.set_kvmem_llm_model(*params)
        if error:
            raise ValueError(error.decode("utf-8", errors="replace"))
        archive = getattr(self, "_weight_archive", None)
        if enabled and archive and self.get_type() == "qwen4_exp" and sys.platform.startswith("linux"):
            from .hybrid_auto import make_room_for_pinned_kv
            make_room_for_pinned_kv(archive, host_mib << 20)
        self.kvmem_enabled = enabled
        if enabled and not fastllm_lib.supports_kvmem_prefix_cache_llm_model(self.model):
            self.save_history = False

    def set_kv_cache_limit(self, limit: str):
        limit_bytes = 0
        try:
            if (limit.endswith('k') or limit.endswith('K')):
                limit_bytes = float(limit[:-1]) * 1e3
            elif (limit.endswith('m') or limit.endswith('M')):
                limit_bytes = float(limit[:-1]) * 1e6
            elif (limit.endswith('g') or limit.endswith('G')):
                limit_bytes = float(limit[:-1]) * 1e9
            else:
                limit_bytes = float(limit[:-1])
        except:
            print('set_kv_cache_limit error, param should be like "10k" or "10m" or "1g"')
            exit(0)
        limit_bytes = int(limit_bytes)
        fastllm_lib.set_kv_cache_limit_llm_model(self.model, ctypes.c_int64(limit_bytes))
    
    def set_max_batch(self, batch: int):
        if getattr(self, "kvmem_enabled", False) and batch != self.get_max_batch():
            raise ValueError("Set max_batch before configuring KVMem")
        fastllm_lib.set_max_batch_llm_model(self.model, batch)

    def get_max_batch(self):
        """Return the effective runtime batch limit after warmup."""
        return fastllm_lib.get_max_batch_llm_model(self.model)

    def set_max_context_length(self, length: int):
        """限制单会话输入与输出合计的最大 token 数。"""
        effective = fastllm_lib.set_max_context_length_llm_model(self.model, length)
        self._refresh_context_config()
        return effective

    def get_kv_cache_token_limit(self):
        """返回所有并发会话共享的 KV Cache token 总容量。"""
        return fastllm_lib.get_kv_cache_token_limit_llm_model(self.model)

    def get_chunked_prefill_size(self):
        """Return the effective native chunk size, including KVMem's budget."""
        getter = getattr(fastllm_lib, "get_chunked_prefill_size_llm_model", None)
        if getter is None:
            raise RuntimeError("Native library does not expose the prefill chunk size; rebuild it first")
        return getter(self.model)

    def set_chunked_prefill_size(self, size: int):
        """设置分块 prefill 的切片大小（首块与后续块使用相同 token 数）。"""
        fastllm_lib.set_chunked_prefill_size_llm_model(self.model, size)

    def set_prefill_batching(self, tokens: int, max_wait_ms: int = 0, *,
                            target_requests: int = 0, max_requests: int = 0,
                            min_decode_requests: int = 0):
        """Configure bounded prefill coalescing before serving; zero tokens disables it.

        Token and request targets independently release a batch. Capacity, idle
        decode and continuing chunks also release it without waiting. Request
        limits are per prefill batch, not the model's overall concurrency.
        """
        values = (tokens, max_wait_ms, target_requests, max_requests, min_decode_requests)
        if (not all(isinstance(v, int) and 0 <= v <= 2147483647 for v in values)
                or (tokens == 0 and any(values[1:]))
                or (max_requests > 0 and target_requests > max_requests)):
            raise ValueError("prefill coalescing requires non-negative int32 values, a positive token target, and target_requests <= max_requests when capped")
        if any(values[2:]):
            if not hasattr(fastllm_lib, "set_prefill_coalescing_llm_model"):
                raise RuntimeError("This FastLLM library does not support the requested prefill coalescing options")
            ok = fastllm_lib.set_prefill_coalescing_llm_model(self.model, *values)
        else:
            ok = fastllm_lib.set_prefill_batching_llm_model(self.model, tokens, max_wait_ms)
        if not ok:
            raise ValueError("prefill batching must be configured before serving and currently requires ordinary Naive TP GPU inference")
        self.prefill_batching = dict(tokens=tokens, max_wait_ms=max_wait_ms,
                                    target_requests=target_requests, max_requests=max_requests,
                                    min_decode_requests=min_decode_requests)

    def set_kv_admission_reserve(self, tokens):
        if type(tokens) is not int or not 0 <= tokens <= 2147483647:
            raise ValueError("KV admission reserve must be a non-negative int32")
        if not hasattr(fastllm_lib, "set_kv_admission_reserve_llm_model"):
            if tokens == 0:  # Older native libraries always reserve the full output.
                return
            raise RuntimeError("This FastLLM library does not support KV admission reserve")
        if not fastllm_lib.set_kv_admission_reserve_llm_model(self.model, tokens):
            raise ValueError("Configure KV admission before serving")

    def set_prefill_scheduling(self, *, balance_dp=False, adaptive_requests=0,
                              chunked=False, chunk_max_wait_ms=0, fairness_ms=0):
        """Opt in to DP coalescing and yielding text chunks before serving.

        Targets/reference concurrency use whole-replica units. DP targets are
        divided between owners and must both be met on every available owner.
        Fairness reserves a decode time slice after a prefill slice of the same
        duration; individual forwards are not preempted.
        """
        values = (adaptive_requests, chunk_max_wait_ms, fairness_ms)
        if (not isinstance(balance_dp, bool) or not isinstance(chunked, bool)
                or not all(type(v) is int and 0 <= v <= 2147483647 for v in values)
                or (not chunked and any(values[1:]))):
            raise ValueError("Invalid prefill scheduling options; chunk timing requires chunked=True")
        if not hasattr(fastllm_lib, "set_prefill_scheduling_llm_model"):
            raise RuntimeError("This FastLLM library does not support prefill scheduling")
        if not fastllm_lib.set_prefill_scheduling_llm_model(self.model, balance_dp,
                adaptive_requests, chunked, chunk_max_wait_ms, fairness_ms):
            raise ValueError("Configure prefill batching before scheduling; yielding chunks require a supported model and configuration before serving")
        self.prefill_scheduling = dict(balance_dp=balance_dp, adaptive_requests=adaptive_requests,
            chunked=chunked, chunk_max_wait_ms=chunk_max_wait_ms, fairness_ms=fairness_ms)

    def set_verbose(self, verbose: int):
        fastllm_lib.set_verbose_llm_model(self.model, verbose)
    
    def get_max_input_len(self):
        return fastllm_lib.get_max_input_len_llm_model(self.model)

    def get_struct(self):
        return fastllm_lib.get_struct_llm_model(self.model).decode()
    
    def get_type(self):
        return fastllm_lib.get_type_llm_model(self.model).decode()

    def embedding_sentence(self, input: str, normalize = True):
        embedding_len = ctypes.c_int(0)
        if (self.hf_tokenizer != None):
            input_ids = self.hf_tokenizer(input,  padding = True, truncation = True)['input_ids']
            embedding_c_float = fastllm_lib.embedding_tokens(self.model, len(input_ids), (ctypes.c_int * len(input_ids))(*input_ids), normalize, embedding_len)
        else:
            embedding_c_float = fastllm_lib.embedding_sentence(self.model, input.encode(), normalize, embedding_len)
        embedding = []
        for i in range(embedding_len.value):
            embedding.append(embedding_c_float[i])
            #print("{:.7f}".format(embedding[i]), end=" ")
        return embedding
    
    def reranker_compute_score(self, pairs: List):
        batch = len(pairs)
        seq_lens = []
        tokens = []
        for i in range(batch):
            input_ids = self.hf_tokenizer(pairs[i : i + 1], padding = True, truncation = True)['input_ids'][0]
            seq_lens.append(len(input_ids))
            tokens += input_ids
        ret_c = fastllm_lib.reranker_compute_score(self.model, batch, (ctypes.c_int * len(seq_lens))(*seq_lens), (ctypes.c_int * len(tokens))(*tokens))
        ret = []
        for i in range(batch):
            ret.append(ret_c[i])
        return ret

def GraphNode(name: str,
              type: str = "data",
              value = None):
    dict = {"name": name, "type": type}
    if value:
        dict["value"] = value
    return dict

class GraphWeight:
    def __init__ (self, pre = ""):
        self.pre = pre

    def __getitem__ (self, index):
        return GraphWeight(self.pre + str(index))

    def to_json(self):
        return GraphNode(self.pre, type = "weight")
    
class GraphData:
    def __init__ (self, pre = ""):
        self.pre = pre

    def __getitem__ (self, index):
        return GraphData(self.pre + str(index))

    def to_json(self):
        return GraphNode(self.pre)

def FloatGraphNode(v):
    if (isinstance(v, int) or isinstance(v, str)):
        v = float(v)
    if (isinstance(v, float)):
        return GraphNode("", "constant.float", v)
    if (isinstance(v, Dict)):
        v["type"] = "config.float"
    return v
    
def IntGraphNode(v):
    if (isinstance(v, float)):
        v = int(v)
    if (isinstance(v, int)):
        return GraphNode("", "constant.int", v)
    if (isinstance(v, Dict)):
        v["type"] = "config.int"
    return v

class ComputeGraph:
    def __init__ (self):
        self.weight = GraphWeight()
        self.data = GraphData()
        self.graph = []
    
    def __str__(self):
        output = {"graph": self.graph}
        if (hasattr(self, "config")):
            output["config"] = self.config
        if (hasattr(self, "tokenizer_config")):
            output["tokenizer_config"] = self.tokenizer_config
        if (hasattr(self, "generation_config")):
            output["generation_config"] = self.generation_config
        return json.dumps(output, indent = 4, default = lambda x: x.to_json())
    
    def Print(self, input):
        self.graph.append({"type": "Print", 
                           "nodes": {"input": input}})
    
    def Exit(self):
        self.graph.append({"type": "Exit"})
    
    def AddTo(self, input0, input1, alpha = 1.0):
        self.graph.append({"type": "AddTo", 
                           "nodes": {"input0": input0, "input1": input1, "alpha": FloatGraphNode(alpha)}})
    
    def DataTypeAs(self, input, input1):
        self.graph.append({"type": "DataTypeAs", 
                           "nodes": {"input": input, "input1": input1}})
        
    def Embedding(self, input, weight, output):
        self.graph.append({"type": "Embedding", 
                           "nodes": {"input": input, "weight": weight, "output": output}})
    
    def ExpandHead(self, input, headDim):
        self.graph.append({"type": "ExpandHeads", 
                           "nodes": {"input": input, "headDim": IntGraphNode(headDim)}})
    
    def FusedAttention(self, q, k, v, curk, curv, original, mask, output, seqLens, 
                       scale, maskType = 0, unitLen = 128):
        self.graph.append({"type": "FusedAttention", 
                           "nodes": {"q": q, "k": k, "v": v, "curk": curk, "curv": curv, 
                                    "original": original, "mask": mask, "output": output, "seqLens": seqLens, 
                                     "scale": FloatGraphNode(scale), 
                                     "maskType": IntGraphNode(maskType), "unitLen": IntGraphNode(unitLen)}})
        
    def Linear(self, input, weight, bias, output):
        self.graph.append({"type": "Linear", 
                           "nodes": {"input": input, "weight": weight, "bias": bias, "output": output}})
    
    def LlamaRotatePosition2D(self, input, positionIds, sin, cos, rotaryDim):
        self.graph.append({"type": "LlamaRotatePosition2D", 
                           "nodes": {"input": input, "positionIds": positionIds, "sin": sin, "cos": cos, "rotaryDim": IntGraphNode(rotaryDim)}})
    
    def MulTo(self, input0, input1):
        self.graph.append({"type": "MulTo", 
                           "nodes": {"input0": input0, "input1": input1}})
        
    def RMSNorm(self, input, weight, eps, output):
        self.graph.append({"type": "RMSNorm", 
                           "nodes": {"input": input, "weight": weight, "eps": FloatGraphNode(eps), "output": output}})
    
    def Silu(self, input, output):
        self.graph.append({"type": "Silu", 
                           "nodes": {"input": input, "output": output}})
    
    def SplitLastTokenStates(self, input, seqLens, output):
        self.graph.append({"type": "SplitLastTokenStates", 
                           "nodes": {"input": input, "output": output, "seqLens": seqLens}})
