"""Exercise warm-pool reuse and position updates on a Qwen4 NVFP4 checkpoint.

Run with TARGET, with FASTLLM_CUDA_GRAPH set to either 0 or 1. To audit pool
misses, also set FASTLLM_CUDA_MEM_CHECK=1 before starting Python.
"""
import argparse
import ctypes
import os
import random


def run(model, lib, size, batch):
    rng = random.Random(1768)
    ids = (ctypes.c_int * size)(*(rng.randrange(1000, 30500) for _ in range(size)))
    handles = []
    for _ in range(batch):
        handle = lib.launch_response_llm_model(
            model.model, size, ids, 8, 8, False, 1., 1, 1., 1., False, 0, None)
        assert handle >= 0 and handle not in handles
        handles.append(handle)

    results = []
    for handle in handles:
        tokens = []
        while True:
            token = lib.fetch_response_llm_model(model.model, handle)
            if token < 0:
                break
            tokens.append(token)
        assert token == -1 and len(tokens) == 8, (size, handle, token, tokens)
        results.append(tokens)
    assert all(row == results[0] for row in results), (size, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("--experts", choices=("cpu", "numa", "cuda"), default="cpu")
    parser.add_argument("--mtp", type=int, default=3)
    args = parser.parse_args()

    os.environ["FASTLLM_CUDA_SERVING_WARMUP"] = "1"
    from ftllm import llm, util

    options = [
        args.target, "--device", "cuda", "--ngram_device", "cpu", "--threads", "12",
        "--chunked_prefill_size", "2048", "--max_batch", "2", "--gpu_mem_ratio", "0.95",
        "--prefix_cache", "false", "--cache_history", "false", "--mtp", str(args.mtp),
    ]
    options += ["--moe_device", args.experts]
    if args.experts != "cuda":
        options += ["--moe_device_layers", "1", "--moe_cuda_cache", "0"]
    model = util.make_normal_llm_model(util.make_normal_parser(__doc__).parse_args(options))
    try:
        llm.disable_cuda_malloc()
        # A single-row decode must not migrate the scheduler's reusable CPU
        # position view. Subsequent batches change both position and width.
        for size, batch in ((16384, 1), (8259, 2), (8259, 1), (256, 2), (2048, 2), (16384, 2)):
            run(model, llm.fastllm_lib, size, batch)
            print(f"PASS {size} tokens x {batch}", flush=True)
    finally:
        model.release_memory()


if __name__ == "__main__":
    main()
