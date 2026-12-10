"""Real-checkpoint TP2 regression for load-time quantized projections and DFlash.

Run with two visible GPUs:
    python test_qwen4_tp_dflash_projection.py TARGET DRAFT
The default is FP8. Pass --projection_type fp4 after DRAFT to cover FP4
and the draft residual overflow, or --dtype_config FILE for a head override.
"""
import ctypes
import os
import subprocess
import sys


def run(target, draft, extra):
    from ftllm import llm, util

    args = util.make_normal_parser(__doc__).parse_args([
        target, "--tp", "2", "--projection_type", "fp8", "--atype", "float16",
        "--speculative_algorithm", "dflash", "--speculative_draft_model_path", draft,
        "--draft_tokens", "7", "--ngram_device", "cpu", "--cuda_embedding", "--w4a4",
        "--tokens", "8192", "--max_context_length", "2048", "--max_batch", "4",
        "--chunked_prefill_size", "256", "--cache_history", "false", "--prefix_cache", "false",
        *extra,
    ])
    model = util.make_normal_llm_model(args)
    vocab = model.get_vocab_size()
    lib = llm.fastllm_lib

    def launch(ids):
        assert ids and all(0 <= token < vocab for token in ids)
        buf = (ctypes.c_int * len(ids))(*ids)
        handle = lib.launch_response_llm_model(
            model.model, len(ids), buf, 16, 16, True, .95, 20, .7, 1., False, 0, None)
        assert handle >= 0
        return handle

    def drain(handle):
        count = 0
        while True:
            token = lib.fetch_response_llm_model(model.model, handle)
            if token < 0:
                break
            assert token < vocab
            count += 1
        assert count == 16, count

    try:
        # An even 256-token chunk enters sequence-parallel HC on two ranks.
        # Raw IDs also work with checkpoints that supply only an external tokenizer.
        drain(launch([128 + i % 97 for i in range(305)]))
        handles = [launch([256 + request, 315, 1112, 42]) for request in range(4)]
        for handle in handles:
            drain(handle)
    finally:
        model.release_memory()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run(sys.argv[2], sys.argv[3], sys.argv[4:])
        print("TP2 DFlash projection passed", flush=True)
    else:
        result = subprocess.run([sys.executable, __file__, "--worker", *sys.argv[1:]],
                                env={**os.environ, "FASTLLM_CUDA_GRAPH": "1"},
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        # Some native errors exit the process during warmup with status zero.
        if result.returncode or "TP2 DFlash projection passed" not in result.stdout.splitlines():
            raise SystemExit(result.stdout[-4000:] or f"worker exited {result.returncode}")
        if "pre-captured DFlash2 verify+draft graphs: 4/4" not in result.stdout:
            raise SystemExit("DFlash2 did not capture both graphs for all four batch sizes")
        print("TP2 DFlash projection passed")
