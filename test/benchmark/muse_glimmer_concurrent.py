"""Exercise Muse with several live requests through the native scheduler."""
import argparse
import ctypes
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import time

from ftllm import llm
from ftllm.muse_glimmer import MuseTokenizer

if __package__:
    from .muse_glimmer import add_model_args, create_model
else:
    from muse_glimmer import add_model_args, create_model


SAMPLING = {"sample": (0.9, 64, 0.7), "high_temp": (1.0, 128, 2.0)}


def run(model, prompts, counts, *, stagger=False, sampling=None, scores=None, stagger_ms=0):
    top_p, top_k, temperature = sampling or (1.0, 1, 1.0)
    lib = llm.fastllm_lib
    stop = model.stop_token_ctypes(None)
    tokens = [[] for _ in prompts]
    active, first = {}, {}
    buf = (ctypes.c_float * 202048)() if scores is not None else None
    start = time.perf_counter()

    def submit(i):
        prompt = prompts[i]
        handle = lib.launch_response_llm_model(
            model.model, len(prompt), (ctypes.c_int * len(prompt))(*prompt),
            counts[i], counts[i], sampling is not None, top_p, top_k, temperature,
            1.0, scores is not None, *stop)
        if handle < 0 or handle in active.values():
            raise RuntimeError(f"invalid response handle {handle}")
        active[i] = handle

    # Submit before blocking. Replace a request mid-generation in the churn test.
    initial = len(prompts) - int(stagger)
    for i in range(initial):
        submit(i)
        if i == 0 and initial > 1 and stagger_ms:
            time.sleep(stagger_ms / 1000)
    cancelled = None
    while active:
        for i, handle in list(active.items()):
            if scores is None:
                tok = lib.fetch_response_llm_model(model.model, handle)
            else:
                tok = lib.fetch_response_logits_llm_model(model.model, handle, buf)
                scores[i].append(bytes(buf))
            if not 0 <= tok < 202048:
                raise AssertionError((i, len(tokens[i]), tok))
            first.setdefault(i, time.perf_counter() - start)
            tokens[i].append(tok)
            if len(tokens[i]) == counts[i]:
                if lib.fetch_response_llm_model(model.model, handle) >= 0:
                    raise AssertionError(f"request {i} exceeded output limit")
                del active[i]
        if stagger and cancelled is None and len(tokens[0]) >= 3:
            cancelled = initial - 1
            lib.abort_response_llm_model(model.model, active.pop(cancelled))
            submit(initial)
    elapsed = time.perf_counter() - start
    return dict(batch=initial, lengths=list(map(len, prompts)), requested=counts,
                cancelled=cancelled, sampled=sampling is not None, first_ms=[round(first[i] * 1e3, 2) for i in range(len(prompts))],
                elapsed=elapsed, e2e_tps=sum(map(len, tokens)) / elapsed, ids=tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--draft-tokens", type=int, default=3)
    parser.add_argument("--adaptive", action="store_true", help="enable adaptive DFlash2 width")
    parser.add_argument("--kvmem", type=int)
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--repeat", type=int, default=1, help="repeat each case in the same model process")
    parser.add_argument("--cases", nargs="+", default=["text", "ragged", "churn", "window", "sample"],
                        choices=["text", "ragged", "churn", "window", *SAMPLING, "long", "short", "roll", "tail", "prose"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--logits", type=Path, help="save full target logits for fixed greedy runs")
    parser.add_argument("--stagger-ms", type=float, default=0,
                        help="delay remaining submissions after the first to reproduce prefill grouping")
    parser.add_argument("--no-graph", action="store_true")
    args = parser.parse_args()
    if args.tp > 1 and (args.kvmem or args.draft):
        parser.error("Muse DFlash2 and KVMem require single-device CUDA")
    if args.repeat < 1:
        parser.error("repeat must be positive")
    if args.steps < 8 or args.batch < 1 or ("churn" in args.cases and args.batch < 2):
        parser.error("use at least 8 steps and at least two requests for churn")
    if args.logits and (args.draft or {"churn", *SAMPLING}.intersection(args.cases)):
        parser.error("--logits needs ordinary deterministic runs without cancellation or speculation")
    if args.logits:
        args.logits.mkdir(exist_ok=True, parents=True)
    if args.adaptive and not args.draft:
        parser.error("--adaptive requires --draft")
    if args.draft:
        os.environ["FASTLLM_DFLASH_ADAPTIVE"] = "1" if args.adaptive else "0"
        if not 1 <= args.draft_tokens <= 15:
            parser.error("draft width must be in [1,15]")
        os.environ["FASTLLM_DFLASH_MODEL_PATH"] = str(args.draft.resolve())
        os.environ["FASTLLM_DFLASH_BLOCK_SIZE"] = str(args.draft_tokens + 1)
    else:
        os.environ.pop("FASTLLM_DFLASH_MODEL_PATH", None)
        os.environ.pop("FASTLLM_DFLASH_BLOCK_SIZE", None)
    model = create_model(args, batch=args.batch, tokens=args.tokens, chunk=args.chunk, graph=not args.no_graph)
    if args.kvmem:
        model.set_kvmem(max_tokens=min(args.tokens, 131072), resident_tokens=args.kvmem,
                        prefill_tokens=args.chunk, host_mib="auto")
    model.set_verbose(True)
    model.warmup()
    tokenizer = MuseTokenizer(args.model)
    texts = [
        "Write a Python function for the nth Fibonacci number.\n\ndef fib(n):\n",
        "Explain why a lunar eclipse occurs in one paragraph.\n",
        "List all positive integers from 1 to 100, separated by commas.\n1, 2, 3,",
        "Write a C++ function to compute the sum of an array.\n",
    ]
    refs = {}
    if args.reference:
        refs = {(row["case"], row.get("rep", 0)): row
                for row in map(json.loads, args.reference.read_text().splitlines())}
    with args.output.open("w", encoding="utf8") as out:
        for case, rep in itertools.product(args.cases, range(args.repeat)):
            n = args.batch + (case == "churn")
            sizes = {"short": [32], "ragged": [127, 128, 129, 257], "window": [2047, 2048, 2049, 4097],
                     "long": [8193, 12289], "churn": [131, 333, 257, 64, 127],
                     "roll": [2047, 2175, 8191, 32769]}
            prompts = []
            for i in range(n):
                if case in sizes:
                    lengths = sizes[case]
                    # Distinct prefixes prevent the ordinary target from reusing KV from earlier cases.
                    rng = random.Random(107 + i + 1000 * list(sizes).index(case))
                    prompt = [200000] + [rng.randrange(500, 32000) for _ in range(lengths[i % len(lengths)] - 1)]
                else:
                    prompt = tokenizer.encode(texts[(i + int(case == "prose")) % len(texts)])
                    if len(prompt) < 2:
                        raise AssertionError('empty text prompt')
                prompts.append(prompt)
            limits = [args.steps - (i % 4 if case in {"churn", "ragged", "window"} else 0) for i in range(n)]
            if case == "tail":
                # One row has only the anchor left when its peers can still speculate.
                limits = [(2, 3, 8, args.steps)[i % 4] for i in range(n)]
            scores = [[] for _ in prompts] if args.logits else None
            row = run(model, prompts, limits, stagger=case == "churn", sampling=SAMPLING.get(case),
                      scores=scores, stagger_ms=args.stagger_ms)
            if scores is not None:
                stem = case if args.repeat == 1 else f"{case}.{rep}"
                for i, frames in enumerate(scores):
                    with (args.logits / f"{stem}.{i}.f32").open("wb") as frozen:
                        frozen.writelines(frames)
            row["case"] = case
            row["tp"] = args.tp
            row["rep"] = rep
            row["adaptive"] = args.adaptive
            if row["cancelled"] is None and len(set(limits)) == 1:
                elapsed = row["elapsed"] - max(row["first_ms"]) / 1000
                if elapsed > 0:
                    row["decode_tps"] = n * (limits[0] - 1) / elapsed
            row["torch_installed"] = importlib.util.find_spec("torch") is not None
            print(json.dumps(row), file=out, flush=True)
            print("MUSE_RUN", json.dumps({k: v for k, v in row.items() if k != "ids"}), flush=True)
            if args.reference and case not in SAMPLING:
                expected = refs[case, rep]
                assert expected["lengths"] == row["lengths"] and expected["requested"] == limits
                for i, seq in enumerate(row["ids"]):
                    if seq != expected["ids"][i]:
                        diff = next((j for j, (a, b) in enumerate(zip(seq, expected["ids"][i])) if a != b),
                                    min(len(seq), len(expected["ids"][i])))
                        raise AssertionError(f"{case} request {i} diverged at token {diff}")


if __name__ == "__main__":
    main()
