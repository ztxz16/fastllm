"""Opt-in tests against the consolidated Nano preview checkpoint."""

import argparse
import ctypes as ct
import unittest
from unittest.mock import patch

import numpy as np


class NanoConfigTest(unittest.TestCase):
    """Run without a checkpoint via unittest discovery with build/tools on PYTHONPATH."""

    def parse(self, *flags):
        from ftllm.mistral5 import NanoModel, from_args
        from ftllm.util import make_normal_parser

        args = make_normal_parser("test").parse_args(["nano", "--max_batch", "4", *flags])
        args.path = "nano"
        with patch.object(NanoModel, "load", lambda self: self):
            return from_args(args)

    def test_shared_limits(self):
        model = self.parse("--device", "cuda:0,1", "--kvmem", "1024", "--tokens", "32768",
                           "--chunked_prefill_size", "auto")
        self.assertEqual(model.get_max_input_len(), 8192)
        self.assertEqual(model.options["host_bytes"], (8192 - 1024) * 8192 * 4)
        self.assertEqual(model.options["prefix_bytes"], 512 << 20)
        self.assertEqual(model.options["prefill_tokens"], 4096)
        with self.assertRaisesRegex(ValueError, "host budget"):
            model.set_kvmem(resident_tokens=1024, host_mib=223)
        model.set_kvmem(resident_tokens=1024, host_mib=224)
        model.set_kvmem(enabled=False)
        self.assertFalse(model.kvmem_enabled)
        self.assertNotIn("kv_resident", model.options)

    def test_prefill_limits(self):
        model = self.parse("--kvmem", "1024", "--chunked_prefill_size", "64")
        self.assertEqual(model.options["prefill_tokens"], 64)
        for invalid in (0, 129, 4160, 128.0):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "prefill_tokens"):
                model.set_kvmem(prefill_tokens=invalid)
        self.assertEqual(model.options["prefill_tokens"], 64)

    def test_tensor_and_adaptive_mtp(self):
        model = self.parse("--tp", "0,1", "--tp-backend", "nccl", "--mtp", "3", "--draft_min_p", "auto")
        self.assertEqual(model.options["tp_backend"], "nccl")
        self.assertEqual(model.devices, [0])
        self.assertEqual(model.options["tensor_device"], 1)
        self.assertEqual(model.options["mtp"], 3)
        self.assertEqual(model.options["draft_min_p"], "auto")
        for flags in (("--tp", "3"), ("--tp", "0,0"), ("--tp-backend", "nccl"),
                      ("--device", "cudapp=0,1", "--tp", "0,1")):
            with self.assertRaises(ValueError):
                self.parse(*flags)

    def test_penalties_before_float_conversion(self):
        from ftllm.mistral5 import NanoModel, from_args, validate_penalties

        validate_penalties(repeat_penalty=1, repetition_penalty=1., frequency_penalty=0, presence_penalty=None)
        model = NanoModel("nano", [0], 128, 1)
        for key, value in (("frequency_penalty", 1e-50), ("presence_penalty", -1e-50),
                           ("repetition_penalty", 1.000000001), ("repeat_penalty", .999999999)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "penalty"):
                next(model.stream_response("Hello", **{key: value}))
        with self.assertRaisesRegex(ValueError, "penalty"):
            from_args(argparse.Namespace(repeat_penalty=1.000000001))

    def test_sampling_lanes(self):
        from ftllm.mistral5 import _batch

        def batch(lanes, params):
            return _batch(lanes, params, 1, 4)

        ids, order, cfg = batch([3, 0, 2], [(1., 8, .8), (0., 0, 1.), (.5, 4, .9)])
        self.assertEqual(list(ids), [0, 2, 3])
        self.assertEqual(order, [1, 2, 0])
        self.assertEqual([x.top_k for x in cfg], [0, 4, 8])
        self.assertEqual([x.temperature for x in cfg], [0., .5, 1.])
        self.assertIsNone(batch([2], [(0, 0, 1)])[2])
        for values in ([], [(1, -1, 1)], [(float("nan"), 0, 1)], [(1, 0, 0)]):
            with self.assertRaises(ValueError):
                batch([1], values)
        for lanes in ([], [-1], [4], [1, 1], [0, 1, 2, 3, 4]):
            with self.assertRaises(ValueError):
                batch(lanes, None)

    def test_switch_from_draft_override(self):
        import json
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from ftllm import util
        from ftllm.mistral5 import NanoModel

        key = "FASTLLM_QWEN4_MTP_MIN_P"
        with TemporaryDirectory() as directory:
            config = dict(dim=3072, n_layers=72, moe=dict(num_experts=512), gdp=dict(num_householder=3))
            Path(directory, "params.json").write_text(json.dumps(config))
            Path(directory, "tekken.json").touch()
            args = util.make_normal_parser("test").parse_args([directory, "--mtp", "3", "--draft_min_p", "auto"])
            with patch.dict(os.environ, {key: "0.7"}), \
                    patch.object(util, "_draft_probability_overrides", {key: ("0.4", "0.7")}), \
                    patch.object(NanoModel, "load", lambda self: self):
                model = util.make_normal_llm_model(args)
                self.assertEqual(os.environ[key], "0.4")
                self.assertEqual(model.options["draft_min_p"], "auto")

    def test_pipeline_and_cache(self):
        model = self.parse("--device", "cudapp=0,1", "--prefix_cache_l2_bytes", "0",
                           "--kvmem", '{"enabled":false}')
        self.assertEqual(model.devices, [0])
        self.assertEqual(model.options["pipeline_device"], 1)
        self.assertEqual(model.options["prefix_bytes"], 0)
        self.assertEqual(model.get_max_input_len(), 8192)
        self.assertFalse(model.kvmem_enabled)
        with self.assertRaises(ValueError):
            self.parse("--kvmem", "1024", "--tokens", "4095")
        with self.assertRaises(ValueError):
            self.parse("--device", "cudapp=0,0")


def check_model(directory, device, check_chat, hybrid, elastic, runtime=False, peer=None):
    from ftllm.mistral5 import Nano

    test = unittest.TestCase()
    for invalid in (dict(expert_slots=9), dict(expert_slots=513),
                    dict(kv_resident=2114), dict(gpu_budget_mib=-1), dict(tensor_device=device),
                    dict(prefill_tokens=4160), dict(draft_min_p="auto"),
                    dict(tp_backend="nccl"), dict(tensor_device=device+1, tp_backend="unknown"),
                    dict(mtp=3, draft_min_p=1.1), dict(mtp=2, pipeline_device=device+1)):
        with test.assertRaises(ValueError):
            Nano(directory, device, max_context=2113, **invalid)

    def evaluate(model, tokens, fresh, trace=False):
        logits = (ct.c_float * 262144)()
        states = (ct.c_ushort * (40 * 3 * 3072))() if trace else None
        token = model._step(tokens, fresh, logits, states)
        array = np.ctypeslib.as_array(logits)
        test.assertTrue(np.isfinite(array).all())
        test.assertEqual(token, array.argmax())
        if trace:
            residuals = (np.ctypeslib.as_array(states).astype("uint32") << 16).view("float32")
            test.assertTrue(np.isfinite(residuals).all())
        return array

    lengths = (1, 65, 66, 512, 513, 514, 1026, 2048, 2113)
    rng = np.random.default_rng(42)
    ids = [1] + rng.integers(1000, 12000, size=2112).tolist()
    prompts = [ids[:n] for n in (65, 29, 2048, 1)]
    with Nano(directory, device, max_context=2113) as model:

        with test.assertRaises(RuntimeError):
            model._step([1], False)
        for invalid in ([], [-1], [262144], [1] * 2114):
            with test.assertRaises(ValueError):
                model.generate(invalid, 1)
        with test.assertRaises(ValueError):
            model.generate([1] * 2113, 2)
        with test.assertRaises(ValueError):
            model._step([1], True, (ct.c_float * 1)())

        original = model.generate(ids[:65], 8, eos_id=None)
        # Keep the prefill partition identical between graph and uncaptured runs.
        # Decode 2048 -> 2049 with an explicit token, across the graph boundary.
        for n in lengths:
            graph = evaluate(model, ids[:n], True)
            if n == 2048:
                extra = evaluate(model, ids[n:n + 1], False)
            if n == 2113:
                with test.assertRaises(RuntimeError):
                    model._step(None, False)
            direct = evaluate(model, ids[:n], True, trace=True)
            np.testing.assert_array_equal(graph, direct)
            if n == 2048:
                np.testing.assert_array_equal(extra, evaluate(model, ids[n:n + 1], False, trace=True))
        test.assertEqual(original, model.generate(ids[:65], 8, eos_id=None))
        if check_chat:
            reply = model.chat("What is 23 + 19? Reply with just the number.", 256, "low")
            test.assertEqual(reply.split("[/THINK]")[-1].strip(), "42")
    with test.assertRaises(RuntimeError):
        model.generate([1], 1)
    print("PASS Mistral 5 Nano graph, chunk boundaries, sequence reset and input checks")

    if runtime:
        outputs = {}
        with Nano(directory, device, max_context=4226) as model:
            # Whole prompts use a combined head. Longer prompts also exercise
            # capture and replay with the parallel expert stream.
            for n in (2, 65, 2049, 4096, 4161):
                prompt = (ids * 2)[:n]
                outputs[n] = model.generate(prompt, 8, None)
                for _ in range(2):
                    test.assertEqual(model.generate(prompt, 8, None), outputs[n])
        with Nano(directory, device, max_context=4226, mtp=3) as model:
            for n, tokens in outputs.items():
                test.assertEqual(model.generate((ids * 2)[:n], 8, None), tokens)
        print("PASS Prefill, sparse attention boundary and parallel expert graph replay")

    # Compare deployments using identical GEMM shapes and snapshot boundaries.
    # Reproduce the same request order so TP restores the same prefixes.
    def baseline(chunk, sizes):
        reference = {}
        with Nano(directory, device, 2113, prefix_cache=True, prefill_tokens=chunk) as model:
            expected = [model.generate(prompt, 65, None) for prompt in prompts]
            if chunk > 64:
                model.generate(prompts[0], 1, None)
                test.assertEqual(model.generate(prompts[2], 65, None), expected[2])
                test.assertEqual(model.stats["reused_tokens"], 64)
            for n in sizes:
                reference[n] = evaluate(model, ids[:n], True)
                if n == 2048 and chunk == 64:
                    reference[2049] = evaluate(model, ids[n:n + 1], False)
        return expected, reference

    tp_lengths = (1, 65, 514, 2048)
    if runtime or peer is not None:
        expected, reference = baseline(4096, tp_lengths if peer is not None else ())

    def verify_sampling(model):
        # Run the stochastic verifier with a point-mass target. A sampled
        # correction must become the next anchor, including at the last step.
        cfg = [(1., 1, 1.), (.85, 16, .9), (.7, 0, .95), (0., 0, 1.)]
        model.draft_min_p = "auto"
        generated = [[model._step(prompt, True, lane=j, sampling=cfg[j])] for j, prompt in enumerate(prompts)]
        before = model.drafted
        for lanes in ([2, 0, 3, 1], [3, 1, 0], [2], [1, 2], [0, 1, 2, 3]):
            for _ in range(4):
                groups = model.speculate_batch(lanes, sampling=[cfg[j] for j in lanes])
                for j, tokens in zip(lanes, groups):
                    generated[j].extend(tokens)
        test.assertGreater(model.drafted, before)
        for j in (0, 3):
            test.assertEqual(generated[j], expected[j][:len(generated[j])])
        # Teacher-force the stochastic outputs one token at a time and
        # independently reconstruct the permitted nucleus at every step.
        for j in (1, 2):
            temp, k, p = cfg[j]
            logits = (ct.c_float * 262144)()
            model._step(prompts[j], True, logits, lane=j)
            for token in generated[j]:
                x = np.ctypeslib.as_array(logits).astype("float64")
                order = np.argsort(-x, kind="stable")[:k or None]
                weights = np.exp((x[order] - x.max()) / temp)
                stop = np.searchsorted(weights.cumsum(), p * weights.sum())
                test.assertGreaterEqual(x[token], x[order[stop]])
                model._step([token], False, logits, lane=j)
        test.assertEqual(model.generate(prompts[1], 33, None, temperature=.8, top_k=1),
                         expected[1][:33])

    def verify_batch(model):
        for i, prompt in enumerate(prompts):
            test.assertEqual(model._step(prompt, True, lane=i), expected[i][0])
        with test.assertRaises(ValueError):
            model.speculate_batch([1, 1])
        positions = [1] * 4
        for lanes in ([3, 1, 0, 2], [1, 2, 0], [3, 1], [1, 0, 2, 3], [2]):
            for _ in range(4):
                result = model.speculate_batch(lanes)
                for lane, tokens in zip(lanes, result):
                    start = positions[lane]
                    positions[lane] += len(tokens)
                    test.assertEqual(tokens, expected[lane][start:positions[lane]])
        test.assertTrue(any(n == 4 and w > 0 for n, w in model.mtp_batches))
        if model.draft_min_p == "auto":
            test.assertIn((4, 0), model.mtp_batches)
            test.assertIn((1, 0), model.mtp_batches)
        model.draft_min_p = 1.0
        for lane, tokens in zip([0, 1], model.speculate_batch([0, 1], limit=1)):
            test.assertEqual(tokens, expected[lane][positions[lane]:positions[lane]+len(tokens)])
        test.assertIn((2, 1), model.mtp_batches)
        model.release_lane(2)
        with test.assertRaises(RuntimeError):
            model.speculate_batch([2])
        if model.elastic:
            test.assertEqual(model.stats["expert_slots"], 512)
        test.assertEqual(model._step(None, False, lane=3), expected[3][positions[3]])
        test.assertEqual(model._step(prompts[2], True, lane=2), expected[2][0])
        test.assertEqual(model.stats["reused_tokens"], 1984)

    if runtime:
        with test.assertRaisesRegex(RuntimeError, "host budget"):
            Nano(directory, device, 2113, kv_resident=64, host_bytes=1)
        options = dict(max_batch=4, kv_resident=33, prefix_cache=True, prefix_records=3)
        with Nano(directory, device, 2113, **options) as model:
            for i, prompt in enumerate(prompts):
                test.assertEqual(model._step(prompt, True, lane=i), expected[i][0])
            positions = [1] * 4
            for lanes in ([3, 1, 2, 0], [2, 1, 0], [3, 1], [0, 2, 3], [0, 1, 2, 3]):
                for _ in range(12):
                    for lane, token in zip(lanes, model.decode_batch(lanes)):
                        test.assertEqual(token, expected[lane][positions[lane]])
                        positions[lane] += 1
            test.assertEqual(model._step(prompts[2], True, lane=1), expected[2][0])
            test.assertEqual(model.stats["reused_tokens"], 1984)
            with test.assertRaises(ValueError):
                model.decode_batch([1, 1])
        print("PASS mixed-length 2-4 request decode, lane reuse and host prefix restore")
        with Nano(directory, device, 2113, mtp=2, **options) as model:
            for i in (2, 1, 0, 2):
                test.assertEqual(model.generate(prompts[i], 65, None), expected[i])
            test.assertEqual(model.stats["reused_tokens"], 1984)
            test.assertGreater(model.rounds, 0)
            test.assertLess(model.accepted, model.drafted)
            changed = prompts[0].copy()
            changed[-1] += 1
            model.generate(changed, 1)
            test.assertEqual(model.stats["reused_tokens"], 0)
            verify_batch(model)
            verify_sampling(model)
        print("PASS native MTP verification, batched rollback and shifted draft cache invalidation")
    if peer is not None:
        with Nano(directory, device, 2113, pipeline_device=peer, kv_resident=33,
                  max_batch=2, prefix_cache=True, prefix_records=2) as model:
            for i in (2, 0, 2):
                test.assertEqual(model.generate(prompts[i], 65, None), expected[i])
            test.assertEqual(model.stats["reused_tokens"], 1984)
            test.assertEqual(model._step(prompts[2], True, lane=1), expected[2][0])
            test.assertEqual(model.stats["reused_tokens"], 1984)
            test.assertEqual(model._step(prompts[0], True, lane=0), expected[0][0])
            for step in range(1, 9):
                cfg = [(.85, 1, 1.), (0., 0, 1.)] if step % 2 else None
                test.assertEqual(model.decode_batch([1, 0], cfg), [expected[2][step], expected[0][step]])
            test.assertEqual(model._step(None, False, lane=1), expected[2][9])
            test.assertEqual(model._step(None, False, lane=0), expected[0][9])
            test.assertEqual(model.generate(prompts[0], 8, None, temperature=.8, top_k=1), expected[0][:8])
        print("PASS two-GPU split checkpoint, cold KV and cross-request prefix reuse")
        with Nano(directory, device, 2113, tensor_device=peer, mtp=3, draft_min_p="auto",
                  kv_resident=33, max_batch=4, prefix_cache=True, prefix_records=3) as model:
            for n in tp_lengths:
                np.testing.assert_array_equal(evaluate(model, ids[:n], True), reference[n])
            verify_batch(model)
            verify_sampling(model)
        print("PASS tensor-parallel Prefill, adaptive MTP, sampling and batch resize")
    if hybrid or elastic:
        expected, reference = baseline(64, lengths)
    if hybrid:
        # An explicit memory budget no longer implies a 64-row tile. Match
        # baseline(64) for bitwise checks of host KV/evictions, then exercise
        # the automatically sized tile with its own graph/direct comparison.
        with Nano(directory, device, max_context=2113, prefix_cache=True,
                  kv_resident=33, gpu_budget_mib=32768, prefill_tokens=64) as model:
            stats = model.stats
            test.assertLess(stats["expert_slots"], 512)
            test.assertLess(stats["gpu_bytes"], 32768 << 20)
            test.assertGreater(stats["host_bytes"], 0)
            # Cover both single-row tails and a prefix between group boundaries.
            for n, skip in ((65, 0), (65, 64), (66, 64), (512, 64), (513, 448),
                            (514, 512), (1026, 512), (2113, 1024), (2113, 2112), (2048, 0)):
                np.testing.assert_array_equal(evaluate(model, ids[:n], True), reference[n])
                test.assertEqual(model.stats["reused_tokens"], skip)
            np.testing.assert_array_equal(reference[2049], evaluate(model, ids[2048:2049], False))
            other = ids[:65]
            other[1] += 1
            evaluate(model, other, True)
            test.assertEqual(expected[0][:8], model.generate(ids[:65], 8, eos_id=None))
            test.assertEqual(model.stats["reused_tokens"], 0)
            test.assertGreater(model.stats["hits"], 0)
            test.assertGreater(model.stats["misses"], 0)
        with Nano(directory, device, max_context=2113, kv_resident=33,
                  gpu_budget_mib=32768) as model:
            for n in (65, 513, 2113):
                graph = evaluate(model, ids[:n], True)
                direct = evaluate(model, ids[:n], True, trace=True)
                np.testing.assert_array_equal(graph, direct)
                test.assertEqual(graph.argmax(), reference[n].argmax())
        print("PASS hybrid GPU expert cache, staged KV, prefix reuse and invalidation")
    if elastic:
        # One expert per MoE layer occupies exactly 11424 positions of GPU KV.
        # Limit the budget to one slot below full residency at maximum length.
        with Nano(directory, device, max_context=13312, prefix_cache=True,
                  gpu_budget_mib=56442, prefill_tokens=64) as model:
            test.assertEqual(model.stats["base_slots"], 511)
            for n, active in ((65, 512), (2113, 511), (65, 512), (2113, 511)):
                np.testing.assert_array_equal(evaluate(model, ids[:n], True), reference[n])
                test.assertEqual(model.stats["expert_slots"], active)
            test.assertGreater(model.stats["misses"], 0)
        print("PASS elastic full-resident and hybrid graph transitions")
        with Nano(directory, device, 13312, max_batch=4, mtp=3, draft_min_p="auto",
                  gpu_budget_mib=59000, prefill_tokens=64, prefix_cache=True, prefix_records=3) as model:
            test.assertTrue(model.elastic)
            test.assertEqual(model.stats["base_slots"], 508)
            verify_batch(model)
            test.assertEqual(model.stats["expert_slots"], 511)
        print("PASS multi-lane elastic MTP, release and restoration of a retired prefix")
        if peer is not None:
            # The TP owner's expert rows cost half as much. Eight borrowed
            # slots across four lanes still leave 1,888 hot positions per lane.
            with Nano(directory, device, 13312, tensor_device=peer, tp_backend="nccl", mtp=3,
                      draft_min_p="auto", max_batch=4, gpu_budget_mib=35420, prefill_tokens=64, prefix_cache=True,
                      prefix_records=3) as model:
                test.assertEqual(model.tp_backend, "nccl")
                test.assertEqual(model.stats["base_slots"], 504)
                verify_batch(model)
                test.assertEqual(model.stats["expert_slots"], 511)
                verify_sampling(model)
            print("PASS NCCL TP with four-lane rejection sampling, adaptive MTP and elastic experts")


def check_wide(directory, device, width):
    """Check caller order, lane recycling and selective verification statistics."""
    from ftllm.mistral5 import Nano

    test = unittest.TestCase()
    lanes = list(reversed(range(width)))
    prompts = [[1, 1027, 3000+i, 1532] + [6536+13*i]*28 for i in range(width)]
    with Nano(directory, device, max_context=256, prefill_tokens=256, max_batch=width,
              mtp=2, draft_min_p="auto") as model:
        test.assertGreaterEqual(model.decode_width, width)
        first = [model._step(ids, True, lane=i) for i, ids in zip(lanes, prompts)]
        for i in lanes:
            model.release_lane(i)
        test.assertEqual(model.prefill_batch(lanes, prompts), first)
        ordinary = model.decode_batch(lanes)
        for i in lanes:
            model.release_lane(i)
        test.assertEqual(model.prefill_batch(lanes, prompts), first)
        test.assertEqual(model.decode_batch(lanes[::-1])[::-1], ordinary)
        accepted = 0
        for n in (width, width - 1, 5, 4, 2, width):
            for _ in range(3):
                groups = model.speculate_batch(lanes[:n])
                test.assertEqual(len(groups), n)
                for group in groups:
                    test.assertTrue(1 <= len(group) <= (2 if n > 4 else 3))
                    test.assertTrue(all(0 <= t < 262144 for t in group))
                    accepted += len(group) - 1
                test.assertEqual(model.accepted, accepted)
                test.assertGreaterEqual(model.drafted, model.accepted)
        test.assertGreater(model.drafted, 0)
    print(f"PASS {width}-lane Prefill, decode, adaptive MTP and changing batch sizes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--chat", action="store_true", help="Also test the Tekken chat template")
    parser.add_argument("--hybrid", action="store_true", help="Also test mapped host KV and expert cache")
    parser.add_argument("--elastic", action="store_true", help="Also test borrowing and returning KV storage")
    parser.add_argument("--runtime", action="store_true", help="Also test batched decode, MTP and prefix reuse")
    parser.add_argument("--peer", type=int, help="Second visible CUDA device for the split checkpoint test")
    parser.add_argument("--wide", type=int, choices=(8, 16, 32, 64), help="Also test wide SM120 decode")
    args = parser.parse_args()
    check_model(args.model, args.device, args.chat, args.hybrid, args.elastic, args.runtime, args.peer)
    if args.wide:
        check_wide(args.model, args.device, args.wide)
