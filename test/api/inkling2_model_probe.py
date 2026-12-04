"""Exercise the original Inkling 2 Mini checkpoint through the FastLLM request scheduler."""

import argparse
import ctypes

import numpy as np
from ftllm import llm
from tokenizers import Tokenizer


def generate(model, prompts, steps, vocab, sample=False, hits=None):
    lib = llm.fastllm_lib
    handles = []
    for ids in prompts:
        tokens = (ctypes.c_int * len(ids))(*ids)
        handles.append(lib.launch_response_llm_model(
            model.model, len(ids), tokens, steps, 0, sample, 0.95 if sample else 1,
            40 if sample else 1, 1, 1, True, 0, None))
    results = []
    for handle in handles:
        ids, scores = [], []
        buffer = (ctypes.c_float * vocab)()
        while True:
            token = lib.fetch_response_logits_llm_model(model.model, handle, buffer)
            if token == -1:
                break
            if not ids and hits is not None:
                hits.append(model.get_response_statistics(handle)["cached_input_tokens"])
            assert token >= 0, token
            logits = np.ctypeslib.as_array(buffer).copy()
            assert 0 <= token < vocab and np.isfinite(logits).all()
            assert np.count_nonzero(logits > logits[token]) < (40 if sample else 1)
            ids.append(token)
            scores.append(logits)
        assert len(ids) == steps
        results.append((ids, scores))
    return results


def check_page_aligned_forks(model, vocab, tokens, batched):
    # 2,176 ends one page after the regular 2,048-token checkpoint. A longer
    # cold prompt does not execute the 128-row GEMM used by the shorter prompt.
    model.set_chunked_prefill_size(8192)
    tokens = (tokens * (3200 // len(tokens) + 1))[:3200]
    lengths = (2176, 2700, 3200) + ((2177, 2208) if batched else ())
    reference = {}
    for length in lengths:
        model.set_save_history(False)
        model.set_save_history(True)
        reference[length] = generate(model, [tokens[:length]], 1, vocab)[0][1][0]
    model.set_save_history(False)
    model.set_save_history(True)
    hits = []
    for length in (2176, 2700, 2176, 3200, 2700):
        actual = generate(model, [tokens[:length]], 1, vocab, hits=hits)[0][1][0]
        np.testing.assert_array_equal(actual, reference[length])
    assert hits[0] == 0 and max(hits[1:]) > 0, hits
    if batched:
        # Resume partial pages after changing the batch shape. One token also
        # exercises the singleton decode kernel used to finish a prompt.
        for length in (2177, 2208):
            primary = tokens[:length]
            peers = [[(primary[0] + i) % vocab] + primary[1:] for i in (1, 2)]
            model.set_save_history(False)
            model.set_save_history(True)
            cold = generate(model, [peers[0], primary, peers[1]], 1, vocab)
            np.testing.assert_array_equal(cold[1][1][0], reference[length])
            hits = []
            restored = generate(model, [primary], 1, vocab, hits=hits)[0][1][0]
            assert hits == [2176], hits
            np.testing.assert_array_equal(restored, reference[length])


def check_interleaved_prefixes(model, vocab, seed):
    # All conversations start with the same system prompt. Publishing a fresh
    # copy of those global KV pages must preserve other branches' window state.
    rng = np.random.default_rng(913)
    shared = (seed * (1536 // len(seed) + 1))[:1536]
    prompts = [shared + rng.integers(1000, 12000, 720 + 13 * i).tolist() for i in range(3)]
    extended = [prompt + seed * 3 for prompt in prompts]
    model.set_chunked_prefill_size(4096)
    reference = []
    for prompt in extended:
        model.set_save_history(False)
        model.set_save_history(True)
        reference.append(generate(model, [prompt], 1, vocab)[0])
    model.set_save_history(False)
    model.set_save_history(True)
    for prompt in prompts:
        generate(model, [prompt], 1, vocab)
    for prompt, (expected, logits) in zip(extended, reference):
        hits = []
        ids, hot = generate(model, [prompt], 1, vocab, hits=hits)[0]
        assert hits[0] >= 2048 and ids == expected, (hits, ids, expected)
        np.testing.assert_array_equal(hot[0], logits[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--experts", choices=["cuda:0", "cpu", "numa"], required=True)
    parser.add_argument("--atype", choices=["auto", "float32", "bfloat16"])
    parser.add_argument("--kv-cache-dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32", "fp8_e4m3"])
    parser.add_argument("--window", action="store_true", help="Also exercise the 1024-token KV wrap")
    parser.add_argument("--graph", action="store_true", help="Enable CUDA graphs for device-resident stages")
    parser.add_argument("--expert-cache-mib", type=int, default=0, help="CUDA expert-cache budget for CPU/NUMA placement")
    parser.add_argument("--sample", action="store_true", help="Use top-k/top-p sampling and verify the sampled prefix")
    parser.add_argument("--prefix-cache", action="store_true", help="Check shared-prefix forks and cached logits")
    args = parser.parse_args()
    if args.expert_cache_mib < 0:
        parser.error("--expert-cache-mib must be nonnegative")
    llm.set_moe_cuda_cache(args.expert_cache_mib << 20)
    llm.set_cuda_graph(args.graph)
    llm.set_device_map({"cuda:0": 1})
    llm.set_device_map({args.experts: 1}, is_moe=True)
    batched_prefix = (args.prefix_cache and args.experts == "cuda:0" and
                      args.kv_cache_dtype in ("auto", "float16") and args.atype != "float32")
    llm.set_max_tokens(8192 if batched_prefix else 4096)
    model = llm.model(args.model, dtype="bfloat16", tokenizer_type="fastllm", kv_cache_dtype=args.kv_cache_dtype)
    if args.atype is not None:
        model.set_atype(args.atype)
    model.set_max_batch(4 if batched_prefix else 2)
    tokenizer = Tokenizer.from_file(args.model + "/tokenizer.json")
    vocab = model.config["text_config"]["unpadded_vocab_size"]
    texts = ["The capital of France is", "1 + 1 ="]
    prompts = [tokenizer.encode(text, add_special_tokens=False).ids for text in texts]
    # Reference greedy continuations from transformers add-inkling2-mini, 6173a2f.
    expected = [[152717, 13, 68014, 32], [220, 18, 68014, 371]]
    # Serial requests exercise graph reuse across independent caches.
    batch = ([generate(model, [p], 4, vocab, args.sample)[0] for p in prompts] if args.graph
             else generate(model, prompts, 4, vocab, args.sample))
    for prompt, (tokens, scores), reference in zip(prompts, batch, expected):
        # The reference continuation uses an unquantized cache. Check FP8 against
        # a fresh prefill of its own continuation below.
        if not args.sample and args.kv_cache_dtype != "fp8_e4m3":
            assert tokens == reference, (tokens, reference)
        replay = generate(model, [prompt + tokens[:2]], 1, vocab, args.sample)[0]
        if not args.sample:
            assert replay[0][0] == tokens[2]
        cosine = np.dot(replay[1][0], scores[2]) / (np.linalg.norm(replay[1][0]) * np.linalg.norm(scores[2]))
        assert cosine > 0.98, cosine
    if args.window:
        length = model.config["text_config"]["sliding_window_size"] + 1
        prompt = (prompts[0] * ((length + len(prompts[0]) - 1) // len(prompts[0])))[:length]
        tokens, decoded = generate(model, [prompt], 2, vocab, args.sample)[0]
        _, prefetched = generate(model, [prompt + tokens[:1]], 1, vocab, args.sample)[0]
        cosine = np.dot(decoded[1], prefetched[0]) / (np.linalg.norm(decoded[1]) * np.linalg.norm(prefetched[0]))
        assert cosine > 0.98, cosine
        print("window boundary cosine", cosine)
    if args.prefix_cache:
        # Different suffixes cross the sliding window; each fork needs private
        # writable window pages and convolution state even when its global KV is shared.
        length = model.config["text_config"]["sliding_window_size"] + 137
        prefix = (prompts[0] * (length // len(prompts[0]) + 1))[:length]
        forks = [prefix + p for p in prompts]
        # Compare identical submission patterns. Single-row graph and batched
        # eager decode have distinct arithmetic even with a cold cache.
        for requests in ([forks[0]], forks):
            model.set_save_history(False)
            model.set_save_history(True)
            cold_hits, hits = [], []
            cold = generate(model, requests, 2, vocab, hits=cold_hits)
            hot = generate(model, requests, 2, vocab, hits=hits)
            assert 0 in cold_hits, cold_hits
            for cached, (ids, a), (ref, b) in zip(hits, hot, cold):
                assert 0 < cached <= length and ids == ref, (cached, ids, ref)
                for actual, expected in zip(a, b):
                    relative_l2 = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                    print("cached fork", cached, "relative L2", float(relative_l2))
                    assert relative_l2 < 0.01, relative_l2
        if args.experts == "cuda:0":
            check_page_aligned_forks(model, vocab, prompts[0] + prompts[1], batched_prefix)
            if batched_prefix:
                check_interleaved_prefixes(model, vocab, prompts[0] + prompts[1])
        model.set_save_history(False)
        hits = []
        generate(model, [forks[0]], 1, vocab, hits=hits)
        assert hits == [0], hits
        print("prefix cache fork logits matched")
    print(args.experts, "PASS")


if __name__ == "__main__":
    main()
