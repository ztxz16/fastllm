"""Deterministic single-GPU Muse FP8 timing and Nsight capture, with generated token IDs."""
import argparse
import ctypes
import json
import random
import statistics
import time
from pathlib import Path

from ftllm import llm


def measure(model, batch, length, steps, seed, profiler=None):
    rng = random.Random(seed)
    prompts = [[200000] + [rng.randrange(500, 32000) for _ in range(length - 1)] for _ in range(batch)]
    stop = model.stop_token_ctypes(None)
    lib = llm.fastllm_lib
    if profiler and profiler.cudaProfilerStart():
        raise RuntimeError("cudaProfilerStart failed")
    times = [time.perf_counter()]
    # Fixed minimum length avoids early EOS shrinking the batch. Drain each step in lockstep.
    handles = [lib.launch_response_llm_model(model.model, length, (ctypes.c_int * length)(*prompt),
                                            steps, steps, False, 1., 1, 1., 1., False, *stop)
               for prompt in prompts]
    tokens = []
    for _ in range(steps):
        ids = [lib.fetch_response_llm_model(model.model, handle) for handle in handles]
        times.append(time.perf_counter())
        if min(ids) < 0:
            raise RuntimeError(f"Unexpected early termination after {len(tokens)} steps")
        tokens.append(ids)
    if profiler and profiler.cudaProfilerStop():
        raise RuntimeError("cudaProfilerStop failed")
    for handle in handles:
        if lib.fetch_response_llm_model(model.model, handle) >= 0:
            raise RuntimeError("Unexpected extra token")
    # Exclude TTFT and three transition steps from sustained batch throughput.
    ms = (times[-1] - times[4]) * 1000 / (steps - 4)
    elapsed_ms = (times[-1] - times[0]) * 1000
    return dict(batch=batch, length=length, steps=steps, seed=seed, ttft_ms=(times[1] - times[0]) * 1000,
                step_ms=ms, tokens_per_second=batch * 1000 / ms,
                elapsed_ms=elapsed_ms, e2e_tps=batch * steps * 1000 / elapsed_ms, ids=tokens,
                times=[t - times[0] for t in times[1:]])


def run_key(row):
    return row["batch"], row["length"], row["steps"], row["seed"]


def read_reference(path):
    reference = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            key = run_key(row)
            if key in reference:
                raise ValueError(f"Duplicate reference for {key}")
            reference[key] = row["ids"]
    return reference


def check_tokens(run, reference):
    key = run_key(run)
    if key not in reference:
        raise ValueError(f"No reference for batch, length, steps, seed = {key}")
    expected = reference[key]
    if len(expected) != run["steps"] or any(len(step) != run["batch"] for step in expected):
        raise ValueError(f"Incorrect reference dimensions for {key}")
    for step, (actual, target) in enumerate(zip(run["ids"], expected), 1):
        for request, (token, wanted) in enumerate(zip(actual, target), 1):
            if token != wanted:
                raise ValueError(f"Token mismatch for {key} at step {step}, request {request}: "
                                 f"expected {wanted}, got {token}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--profile", action="store_true", help="Capture one seven-step CUDA profiler range")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Check generated token IDs against a previous FastLLM JSONL")
    args = parser.parse_args()
    if min(args.batches) < 1 or args.steps < 5 or args.length < 1 or args.repeat < 1:
        parser.error("Use positive lengths, batches and repeat count, with at least five steps")
    if args.profile and len(args.batches) != 1:
        parser.error("Use one batch size per profiler capture")
    if args.reference and args.output.exists() and args.output.samefile(args.reference):
        parser.error("Reference and output must be different files")
    reference = read_reference(args.reference) if args.reference else None
    profiler = ctypes.CDLL("libcudart.so") if args.profile else None
    llm.set_device_map("cuda")
    llm.set_cuda_graph(True)
    llm.set_cuda_embedding(True)
    llm.set_max_tokens(max(32768, (args.length + args.steps + 128) * max(args.batches)))
    llm.set_cpu_threads(8)
    model = llm.model(args.model, dtype="fp8_e4m3", kv_cache_dtype="bfloat16")
    model.set_atype("bfloat16")
    model.set_max_batch(max(args.batches))
    model.set_chunked_prefill_size(4096)
    model.warmup()
    with args.output.open("w", encoding="utf-8") as output:
        for batch in args.batches:
            # Reusing a seed makes smaller batches prefixes of larger ones.
            # Give each batch size its own prompts to avoid KV cache hits.
            seed_base = (batch - 1) * 10000
            measure(model, batch, 128, 10, seed_base)
            if profiler:
                runs = [measure(model, batch, args.length, 7, 19, profiler)]
            else:
                runs = [measure(model, batch, args.length, args.steps, seed_base + 3 + i)
                        for i in range(args.repeat)]
            for run in runs:
                print(json.dumps(run), file=output, flush=True)
                if reference is not None:
                    check_tokens(run, reference)
            if not profiler:
                for key in ("ttft_ms", "step_ms", "tokens_per_second", "e2e_tps"):
                    print(f"batch={batch} {key}={statistics.median(row[key] for row in runs):.3f}")


if __name__ == "__main__":
    main()
