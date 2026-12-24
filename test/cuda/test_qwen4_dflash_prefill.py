"""Compare greedy DFlash2 continuations across builds, including chunk boundaries.

Run with the same model arguments in each process. First pass --record FILE
on a reference build, then --check FILE on the candidate. Use separate files
with and without --prefix_cache true.
"""

import ctypes
import json
from pathlib import Path


def examples():
    unit = [760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 198]
    repeated = unit * 800
    varied = [96 + (i * 503 + i // 19) % 32000 for i in range(8704)]
    # Cross a chunk boundary with history reset at EOS, and once without it.
    reset = repeated[:8191] + [248044] + repeated[:33]
    yield "before", [repeated[:8191]]
    yield "at", [repeated[:8192]]
    yield "after", [repeated[:8193]]
    yield "reset", [reset]
    yield "mixed", [varied[:8192], repeated[:8192], varied[97:8289], reset[:8192]]
    yield "short", [varied[:37], repeated[:127], varied[50:514]]
    yield "reuse", [repeated[:8193], reset]
    # Prepared half-precision hyper projections start at two rows on SM80+.
    # Keep both ranks on CUDA below the eight-row prefill GEMM threshold.
    tiny = [[4199, 635, 12570, 7515, 944, 30], [727, 1698, 2200, 64792, 82, 7008, 1590],
            [39113, 264, 3255, 883, 264, 21128, 13]]
    yield "tiny", tiny
    yield "tiny_reuse", tiny


def generate(lib, model, prompts):
    tokens = [(ctypes.c_int * len(p))(*p) for p in prompts]
    handles = [
        lib.launch_response_llm_model(model.model, len(p), p, 33, 0, False,
                                      1.0, 1, 1.0, 1.0, False, 0, None)
        for p in tokens
    ]
    assert min(handles) >= 0 and len(set(handles)) == len(handles)
    sequences = []
    for handle in handles:
        ids = []
        while True:
            token = lib.fetch_response_llm_model(model.model, handle)
            if token < 0:
                assert token == -1
                break
            ids.append(token)
        assert ids and len(ids) <= 33
        sequences.append(ids)
    return sequences


def main():
    from ftllm import llm, util

    parser = util.make_normal_parser(__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", type=Path)
    group.add_argument("--check", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.check.read_text()) if args.check else None
    model = util.make_normal_llm_model(args)
    results = {}
    try:
        assert model.get_type() == "qwen4_exp"
        assert model.get_chunked_prefill_size() == 8192 and model.get_max_batch() == 4
        for name, prompts in examples():
            sequences = generate(llm.fastllm_lib, model, prompts)
            print(name, [len(ids) for ids in sequences], flush=True)
            if name == "at":
                unit = prompts[0][:11]
                assert sequences[0] == [unit[i % 11] for i in range(8192, 8192 + 33)]
            results[name] = sequences
            if reference is not None:
                assert sequences == reference[name], (name, sequences, reference[name])
        if args.record:
            with args.record.open("x") as stream:
                json.dump(results, stream)
        else:
            assert results.keys() == reference.keys()
    finally:
        model.release_memory()


if __name__ == "__main__":
    main()
