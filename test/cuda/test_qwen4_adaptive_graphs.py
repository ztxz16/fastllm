"""Check Qwen4 verify graph preparation on a real GPU checkpoint.

Run with TARGET [--draft DFLASH_DIR] [--tp 2] [--width 7] [--fixed].
The checkpoint must support short and indexed QSA with a 2048-token budget.
"""
import argparse
from collections import Counter
import ctypes
import os
import re
import subprocess
import sys


def worker(args):
    from ftllm import llm, util

    options = [
        args.target, "--device", "cuda", "--moe_device", "cuda", "--ngram_device", "cuda",
        "--cuda_embedding", "--atype", "float16", "--kv_cache_dtype", "float16",
        "--projection_type", "fp8", "--max_batch", "2", "--max_context_length", "4096",
        "--tokens", "8192", "--chunked_prefill_size", "4096",
        "--cache_history", "false", "--prefix_cache", "false",
        "--draft_min_p", "0" if args.fixed else "auto",
    ]
    if args.draft:
        options += ["--speculative_algorithm", "dflash", "--draft", args.draft,
                    "--draft_tokens", str(args.width)]
    else:
        options += ["--speculative_algorithm", "mtp", "--mtp", str(args.width)]
    if args.tp > 1:
        options += ["--tp", str(args.tp)]
    model = util.make_normal_llm_model(util.make_normal_parser(__doc__).parse_args(options))
    lib = llm.fastllm_lib

    def used_mib():
        ranks = (llm.get_cuda_memory_info(i) for i in range(args.tp))
        return [(info["total"] - info["free"]) // 2**20 for info in ranks]

    try:
        ready = used_mib()
        print("BEGIN REQUESTS", flush=True)
        # Cross the index budget during decode, then start directly on each layout.
        for lengths in ((2016, 97), (2260, 2176), (128, 96)):
            handles = []
            for lane, n in enumerate(lengths):
                ids = (ctypes.c_int * n)(*(128 + (i + lane) % 97 for i in range(n)))
                h = lib.launch_response_llm_model(
                    model.model, n, ids, 96, 96, True, .95, 20, .7, 1., False, 0, None)
                assert h >= 0 and h not in handles
                handles.append(h)
            for h in handles:
                count = 0
                while True:
                    token = lib.fetch_response_llm_model(model.model, h)
                    if token < 0:
                        break
                    count += 1
                assert token == -1 and count == 96, (token, count)
        # Compare with --fixed in a separate process on the same idle GPUs.
        print(f"GPU MiB by rank, ready {ready}, after requests {used_mib()}", flush=True)
    finally:
        model.release_memory()
    print("REQUESTS COMPLETE", flush=True)


def check(args, log):
    startup, marker, live = log.partition("BEGIN REQUESTS")
    if not marker or "REQUESTS COMPLETE" not in live:
        raise RuntimeError(log[-3000:])
    # Maximum-width warmup can print duplicate graph messages. Also check
    # that both batch sizes completed the paged and indexed capture passes.
    algorithm = "DFlash2" if args.draft else "MTP"
    if (not re.search(rf"pre-captured {algorithm} verify(?:\+draft)? graphs: 2/2 ", startup)
            or "pre-captured indexed QSA variants: 2/2." not in startup):
        raise RuntimeError(startup[-2000:])
    pattern = r"verify full graph ready: requests=(\d+) rows=(\d+) cuda:(\d+)"
    captured = Counter(tuple(map(int, match)) for match in re.findall(pattern, startup))
    widths = [args.width] if args.fixed else range(1, args.width + 1)
    expected = {(batch, batch * (width + 1), rank)
                for batch in (1, 2) for width in widths for rank in range(args.tp)}
    # Each additional width needs two batch sizes and two QSA layouts.
    variants = 4 * (len(widths) - 1)
    if variants and f"adaptive verify variants: {variants}/{variants}." not in startup:
        raise RuntimeError(startup[-2000:])
    missing = {key for key in expected if captured[key] < 2}
    extra = set(captured) - expected
    if missing or extra or re.search(pattern, live):
        raise RuntimeError(f"Missing {missing}, unexpected {extra}, late captures {re.findall(pattern, live)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("--draft")
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--width", type=int, choices=range(1, 8), default=7)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        result = subprocess.run([sys.executable, __file__, "--worker", *sys.argv[1:]],
                                env=dict(os.environ, FASTLLM_CUDA_GRAPH="1"),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, timeout=300)
        if result.returncode:
            raise SystemExit(result.stdout[-3000:])
        check(args, result.stdout)
        for line in result.stdout.splitlines():
            if line.startswith("GPU MiB by rank"):
                print(line)
        print("Qwen4 startup graph coverage passed")
