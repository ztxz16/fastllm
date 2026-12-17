"""Capacity invariants and metadata-only planning; no CUDA is required."""
import copy
import io
import types
from contextlib import redirect_stdout
import json
import os
import re
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from fastllm_pytools import hybrid_auto as auto
from fastllm_pytools.util import make_normal_parser, make_normal_llm_model

GiB, MiB = auto.GiB, auto.MiB


def args(**changes):
    a = make_normal_parser("test").parse_args([])
    a.device, a.moe_device, a.tokens, a.max_batch = "cuda:0", "numa", 4096, 1
    a.chunked_prefill_size = 512
    a.moe_cuda_cache = "auto"
    vars(a).update(changes)
    return a


def fixture():
    geometry = auto.Geometry("fixture", 4, 65536, 128, 8, 2, 64,
                             [1024] * 4, [MiB] * 4, 4, 1024, 1024)
    costs = ([GiB] * 4, [MiB] * 4, MiB, MiB, GiB, False)
    gpu = {0: {"total": 8 * GiB, "free": 8 * GiB},
           1: {"total": 8 * GiB, "free": 8 * GiB}}
    ram = {"total": 32 * GiB, "available": 32 * GiB}
    return geometry, costs, gpu, ram


def write_gguf(path, metadata, tensors):
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        header += string(k) + struct.pack("<I", 8 if isinstance(v, str) else 4)
        header += string(v) if isinstance(v, str) else struct.pack("<I", v)
    offset = 0
    for name, shape, size in tensors:
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *shape) + struct.pack("<IQ", 1, offset)
        offset += size
    header += b"\0" * (-len(header) % 32)
    path.write_bytes(header + b"\0" * offset)


class QwenDenseQ8BudgetTest(unittest.TestCase):
    def fixture(self):
        g, *_ = fixture()
        g.family = "qwen4"
        tensors = [auto.Tensor("model.language_model.layers.0.mlp.experts.0.up_proj.weight", (64, 64), 4096, "F8_E4M3"),
                   auto.Tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", (64, 64), 8192, "BF16"),
                   auto.Tensor("lm_head.weight", (128, 64), 16384, "BF16"),
                   auto.Tensor("model.language_model.embed_tokens.weight", (128, 64), 16384, "BF16")]
        return g, tensors

    def config(self, *names):
        return json.dumps([dict(key="^" + re.escape(n) + "$", dtype="ggml_q8_0") for n in names])

    def test_qwen4_tp_counts_only_sharded_dense_projections(self):
        g, tensors = self.fixture()
        tensors.append(auto.Tensor("model.language_model.layers.0.self_attn.k_proj.weight",
                                   (64, 64), 8192, "BF16"))
        for mtp, dflash in ((0, None), (3, None), (0, auto.DFlashBudget(1024, 8, 8, 2, 2, 16, 128, 128))):
            g.dflash = dflash
            auto.weight_costs(tensors, g, args(mtp=mtp))
            self.assertEqual(g.tp_dense_shard_bytes, tensors[1].bytes)
            auto.weight_costs(tensors[2:] + tensors[:1], g, args(mtp=mtp))
            self.assertEqual(g.tp_dense_shard_bytes, 0)

    def test_resident_qwen4_uses_only_supported_native_savings(self):
        g, _, gpu, ram = fixture()
        g.family = "qwen4"
        prefix = "model.language_model.layers.0."
        expert = prefix + "mlp.experts.0.gate_proj.weight"
        weights = [
            auto.Tensor(expert, (128, 1024), 128 * 1024, "U8"),
            auto.Tensor(expert + "_scale", (128, 128), 128 * 128, "F8_E4M3"),
            auto.Tensor(prefix + "self_attn.q_proj.weight", (257, 128), 257 * 256, "BF16"),
            auto.Tensor(prefix + "mlp.gate.weight", (128, 128), 32768, "BF16"),
            auto.Tensor(prefix + "other.weight", (128, 128), 32768, "BF16"),
            auto.Tensor("model.language_model.embed_tokens.weight", (128, 128), 32768, "BF16")]
        a = args(projection_type="fp8", moe_device_layers=0)
        def estimate():
            costs = auto.weight_costs(weights, g, a)
            return auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram, allow_full_gpu=True)["gpu_estimated_bytes"][0]
        original = estimate()
        gpu[0]["capability"] = 120
        projected = estimate()
        self.assertEqual(original - projected, 257 * 128 - 3 * 4)
        gpu[0]["compact_nvfp4_moe"] = True
        compact = estimate()
        self.assertEqual(projected - compact, 128 * (128 * 3 - 4))
        a.auto_gpu_memory_limit = compact
        self.assertEqual(estimate(), compact)
        gpu[0]["compact_nvfp4_moe"] = False
        with self.assertRaisesRegex(ValueError, "memory budget"):
            estimate()

    def test_qwen4_ple_native_fp8_requires_its_scale(self):
        g, weights = self.fixture()
        name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        weights.append(auto.Tensor(name + ".shard_0.weight", (4096, 128), 524288, "F8_E4M3"))
        a = args(ngram_device="cpu")
        unscaled = auto.weight_costs(weights, g, a)[3]
        weights.append(auto.Tensor(name + ".weight_scale", (), 4, "F32"))
        self.assertEqual(auto.weight_costs(weights, g, a)[3], unscaled - 524288 + 4)
        a.ngram_device = "disk"
        self.assertEqual(auto.weight_costs(weights, g, a)[3], unscaled - 2 * 524288)

    def test_plain_resident_tp_budgets_rank_local_projections_and_state(self):
        g, costs, gpu, ram = fixture()
        g.family = 'qwen4'
        a = args(moe_device_layers=0)
        def plan():
            return auto.plan(a, g, costs, 'tp', {0: 1, 1: 1}, gpu, ram,
                             allow_full_gpu=True)['gpu_estimated_bytes']
        before = plan()
        g.tp_dense_shard_bytes = 2 * MiB
        g.state[0] += 8 * MiB
        after = plan()
        for d in gpu:
            self.assertEqual(after[d] - before[d], 3 * MiB)

    def test_payload_savings_never_include_experts_or_embedding(self):
        g, tensors = self.fixture()
        baseline = auto.weight_costs(tensors, g, args())
        a = args(dtype_config=self.config(tensors[1].name, tensors[2].name))
        auto.validate_options(a)
        result = auto.weight_costs(tensors, g, a)
        self.assertEqual(result[0], baseline[0])
        self.assertEqual(result[1][0], 64 * 64 // 32 * 34)
        self.assertEqual(baseline[2] - result[2], 128 * 64 * 2 - 128 * 64 // 32 * 34)
        self.assertEqual(result[3], baseline[3])
        self.assertEqual(a.dtype_config, self.config(tensors[1].name, tensors[2].name))

    def test_file_and_inline_have_identical_accounting(self):
        g, tensors = self.fixture()
        config = self.config(tensors[1].name)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q8.json"
            path.write_text(config)
            self.assertEqual(auto.weight_costs(tensors, g, args(dtype_config=str(path))),
                             auto.weight_costs(tensors, g, args(dtype_config=config)))

    def test_general_rules_and_sensitive_weights_stay_rejected(self):
        for config in ('[]', '{}', '[{"key":".*","dtype":"ggml_q8_0"}]',
                       json.dumps([dict(key="^" + re.escape("lm_head.weight") + "$", dtype="int8")]),
                       self.config("model.language_model.layers.0.mlp.experts.0.up_proj.weight"),
                       self.config("model.language_model.layers.0.mlp.gate.weight"),
                       self.config("model.language_model.embed_tokens.weight"),
                       self.config("model.visual.blocks.0.attn.qkv.weight"),
                       self.config("lm_head.weight", "lm_head.weight")):
            with self.subTest(config=config), self.assertRaises(ValueError):
                auto.validate_options(args(dtype_config=config))

    def test_missing_and_incompatible_tensors_cannot_reduce_budget(self):
        g, tensors = self.fixture()
        a = args(dtype_config=self.config("lm_head.weight"))
        for replacement in (None, auto.Tensor("lm_head.weight", (128, 63), 16128, "BF16"),
                            auto.Tensor("lm_head.weight", (128, 64), 8704, "gguf:8")):
            altered = [t for t in tensors if t.name != "lm_head.weight"]
            if replacement: altered.append(replacement)
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                auto.weight_costs(altered, g, a)
        g.family = "deepseek_v41"
        with self.assertRaises(ValueError): auto.weight_costs(tensors, g, a)


class PrefillDequantBudgetTest(unittest.TestCase):
    def test_persistent_arena_remains_reserved_for_decode_and_verify(self):
        g, *_ = fixture()
        g.family = "qwen4"
        a = args()
        for rows in (1, 4, 127, 128, 4096):
            for prefill in (False, True):
                with patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_DEQUANT":"0"}, clear=True):
                    baseline = auto._workspace_bytes(a, g, rows, 4096, "pp", 0, prefill=prefill)
                with patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_DEQUANT":"1", "FASTLLM_QWEN38_PREFILL_ARENA":"1"}, clear=True):
                    arena = auto._workspace_bytes(a, g, rows, 4096, "pp", 0, prefill=prefill)
                self.assertEqual(arena - baseline, 96 * MiB)

    def test_dense_scratch_cannot_be_spent_on_expert_cache(self):
        geometry, costs, gpu, ram = fixture()
        geometry.family, geometry.experts = "qwen4", 256
        costs = ([4 * GiB] * 4, *costs[1:])
        a = args(moe_device_layers=-1)
        with patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_DEQUANT": "0"}):
            off = auto.plan(a, geometry, costs, "pp", {0: 1}, gpu, ram)
            decode = auto._workspace_bytes(a, geometry, 4, 4096, "pp", 0, prefill=False)
        with patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_DEQUANT": "1"}):
            on = auto.plan(a, geometry, costs, "pp", {0: 1}, gpu, ram)
            self.assertEqual(auto._workspace_bytes(a, geometry, 4, 4096, "pp", 0, prefill=False), decode)
        self.assertEqual(on["workspace_bytes_per_device"]-off["workspace_bytes_per_device"], 96 * MiB)
        self.assertGreaterEqual(off["moe_cuda_cache"]-on["moe_cuda_cache"], 96 * MiB)
        self.assertLessEqual(on["gpu_estimated_bytes"][0], on["gpu_budget_bytes"][0])


    def test_other_models_ignore_qwen_prefill_environment(self):
        g, *_ = fixture()
        a = args()
        for family in ("deepseek_v41", "glm5", "qwen35", "qwen3"):
            g.family = family
            with patch.dict(os.environ, {}, clear=True):
                baseline = auto._workspace_bytes(a, g, 512, 4096, "pp", 0)
            with patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_DEQUANT": "1",
                    "FASTLLM_QWEN38_PREFILL_ARENA": "1", "FASTLLM_QWEN38_PREFILL_REUSE": "1"}, clear=True):
                self.assertEqual(auto._workspace_bytes(a, g, 512, 4096, "pp", 0), baseline)


class QwenPhasePrefillBudgetTest(unittest.TestCase):
    def test_qwen_phase_peak_requires_complete_workspace_release(self):
        g, costs, gpu, ram = fixture()
        g.family, g.activation_width, g.prefill_retained_width = "qwen4", 8192, 2048
        a = args(moe_device_layers=-1)
        switches = {"FASTLLM_QWEN38_PREFILL_REUSE": "1"}
        with patch.dict(os.environ, {}, clear=True):
            old = auto._workspace_bytes(a, g, 512, 4096, "pp", 0)
            decode = auto._workspace_bytes(a, g, 4, 4096, "pp", 0, prefill=False)
        with patch.dict(os.environ, switches, clear=True):
            phased = auto._workspace_bytes(a, g, 512, 4096, "pp", 0)
            self.assertLess(phased, old)
            self.assertGreaterEqual(phased, auto._score_workspace(g, 512, 4096) + 512 * g.activation_width * 4)
            self.assertEqual(auto._workspace_bytes(a, g, 4, 4096, "pp", 0, prefill=False), decode)
            for mode, resident in (("tp", 0), ("pp", 1)):
                self.assertEqual(auto._workspace_bytes(a, g, 512, 4096, mode, resident), old)
            a.device = "cudapp=2"
            self.assertEqual(auto._workspace_bytes(a, g, 512, 4096, "pp", 0), old)
        for key in switches:
            with patch.dict(os.environ, {**switches, key: "0"}, clear=True):
                self.assertEqual(auto._workspace_bytes(a, g, 512, 4096, "pp", 0), old)



class PrefillCacheWorkspaceTest(unittest.TestCase):
    def fixture(self):
        g, costs, gpu, ram = fixture()
        g.family, g.activation_width, g.prefill_retained_width = "qwen4", 8192, 2048
        g.experts = 256
        costs = ([4 * GiB] * 4, *costs[1:])
        return g, costs, gpu, ram

    @patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_REUSE": "1", "FASTLLM_QWEN38_HYBRID_GRAPH": "1"}, clear=True)
    def test_discount_moves_only_retained_workspace_into_cache(self):
        g, costs, gpu, ram = self.fixture()
        a = args(moe_device_layers=-1)
        with patch.object(auto, "_prefill_cache_workspace", return_value=(0, 0)):
            before = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
        after = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
        credit = 512 * g.prefill_retained_width * 4
        self.assertEqual(after["prefill_workspace_shared_bytes"], credit)
        self.assertEqual(before["workspace_bytes_per_device"] - after["workspace_bytes_per_device"], credit)
        self.assertEqual(after["moe_cuda_cache"] - before["moe_cuda_cache"], credit)
        self.assertEqual(after["gpu_estimated_bytes"], before["gpu_estimated_bytes"])
        self.assertEqual(after["runtime_bytes_per_device"], before["runtime_bytes_per_device"])
        self.assertEqual(after["host_estimated_bytes"], before["host_estimated_bytes"])
        self.assertGreater(after["prefill_workspace_loan_bytes"], credit)

    @patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_REUSE": "1"}, clear=True)
    def test_small_cache_cannot_fund_a_loan(self):
        g, costs, gpu, ram = self.fixture()
        result = auto.plan(args(moe_device_layers=-1, moe_cuda_cache=64 * MiB),
                           g, costs, "pp", {0: 1}, gpu, ram)
        self.assertNotIn("prefill_workspace_shared_bytes", result)
        self.assertEqual(result["workspace_bytes_per_device"],
                         auto._workspace_bytes(args(), g, 512, 4096, "pp", 0))

    @patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_REUSE": "1"}, clear=True)
    def test_fully_resident_cache_cannot_fund_a_loan(self):
        g, costs, gpu, ram = self.fixture()
        costs = ([GiB] * 4, *costs[1:])
        result = auto.plan(args(moe_device_layers=-1), g, costs, "pp", {0: 1}, gpu, ram)
        self.assertNotIn("prefill_workspace_shared_bytes", result)

    @patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_REUSE": "1"}, clear=True)
    def test_unsupported_lifetimes_keep_full_reservation(self):
        g, *_ = self.fixture()
        for mode, mapping, resident, changes, rows in (
                ("tp", {0: 1}, 0, {}, 512),
                ("pp", {0: 1, 1: 1}, 0, {}, 512),
                ("pp", {0: 1}, 1, {}, 512),
                ("pp", {0: 1}, 0, {"max_batch": 2}, 512),
                ("pp", {0: 1}, 0, {"moe_device": "cpu"}, 512),
                ("pp", {0: 1}, 0, {}, 128)):
            self.assertEqual(auto._prefill_cache_workspace(args(**changes), g, rows, mode, mapping, resident), (0, 0))
        for family in ("deepseek_v41", "glm5", "qwen35"):
            g.family = family
            self.assertEqual(auto._prefill_cache_workspace(args(), g, 512, "pp", {0: 1}, 0), (0, 0))
        g.family = "qwen4"
        with patch.dict(os.environ, {"FASTLLM_QWEN38_PREFILL_REUSE": "0"}):
            self.assertEqual(auto._prefill_cache_workspace(args(), g, 512, "pp", {0: 1}, 0), (0, 0))


class HostMemoryTest(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "POSIX_FADV_DONTNEED"), "requires POSIX file-cache advice")
    def test_pinned_kv_advises_loaded_archive_under_memory_pressure(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "weights.bin"
            archive.touch()
            ram = {"total": 8 * GiB, "available": 3 * GiB}
            with patch.object(auto, "host_memory", return_value=ram) as memory, \
                    patch.object(os, "posix_fadvise") as advise:
                auto.make_room_for_pinned_kv(archive, 2 * GiB)
                advise.assert_not_called()
                ram["available"] -= 1
                auto.make_room_for_pinned_kv(archive, 2 * GiB)
                memory.assert_called_with(reclaim_file_cache=False)
                advise.assert_called_once()
                self.assertEqual(advise.call_args.args[1:], (0, 0, os.POSIX_FADV_DONTNEED))

    def make_proc(self, directory, fields=None, zoneinfo=None):
        proc = Path(directory) / "proc"
        (proc / "self").mkdir(parents=True)
        info = {"MemTotal": 8 * GiB, "MemAvailable": 8 * GiB, **(fields or {})}
        (proc / "meminfo").write_text("".join(
            "%s: %d kB\n" % (name, value // 1024) for name, value in info.items()))
        (proc / "self/cgroup").write_text("")
        (proc / "self/mountinfo").write_text("")
        if zoneinfo is not None:
            (proc / "zoneinfo").write_text(zoneinfo)
        return proc

    def test_kho_budget_does_not_depend_on_current_cma_occupancy(self):
        # KHO regions can have CmaTotal=0. Account for both occupied and free
        # pages across zones/nodes; nr_free_cma must not be counted again.
        for free in (0, GiB, 3 * GiB):
            for page_size in (4096, 65536):
                with self.subTest(free=free, page_size=page_size), tempfile.TemporaryDirectory() as d:
                    proc = self.make_proc(d, {"CmaTotal": 0, "CmaFree": free},
                        "Node 0, zone DMA32\n        cma %d\n      nr_free_cma %d\n"
                        "Node 1, zone Normal\n        cma %d\n" % (
                            GiB // page_size, free // page_size, 2 * GiB // page_size))
                    with patch.object(auto.os, "sysconf", return_value=page_size):
                        self.assertEqual(auto.host_memory(proc),
                            {"total": 8 * GiB, "available": 5 * GiB, "cma": 3 * GiB})

    def test_meminfo_fallback_and_overlapping_cma_counters(self):
        cases = [({}, None, 0),
                 ({"CmaTotal": 2 * GiB, "CmaFree": GiB}, None, 2 * GiB),
                 ({"CmaTotal": 0, "CmaFree": GiB}, None, GiB),
                 ({"CmaTotal": 2 * GiB, "CmaFree": GiB}, "        cma 524288\n", 2 * GiB),
                 ({"CmaTotal": 9 * GiB}, None, 9 * GiB)]
        for fields, zones, reserved in cases:
            with self.subTest(fields=fields, zones=zones), tempfile.TemporaryDirectory() as d:
                proc = self.make_proc(d, fields, zones)
                with patch.object(auto.os, "sysconf", return_value=4096):
                    ram = auto.host_memory(proc)
                self.assertEqual(ram, {"total": 8 * GiB,
                    "available": max(0, 8 * GiB - reserved), "cma": reserved})

    def test_unreadable_zoneinfo_falls_back_to_meminfo(self):
        with tempfile.TemporaryDirectory() as d:
            proc = self.make_proc(d, {"CmaTotal": 2 * GiB})
            read_text = Path.read_text
            def restricted_read(path, *args, **kwargs):
                if path == proc / "zoneinfo":
                    raise PermissionError("restricted proc mount")
                return read_text(path, *args, **kwargs)
            with patch.object(Path, "read_text", restricted_read):
                self.assertEqual(auto.host_memory(proc)["available"], 6 * GiB)

    def test_cma_budget_rejects_unsafe_host_placement_and_replans(self):
        with tempfile.TemporaryDirectory() as d:
            proc = self.make_proc(d, {"CmaTotal": 3 * GiB})
            ram = auto.host_memory(proc)
            g, costs, gpu, _ = fixture()
            base = auto.plan(args(moe_device_layers=-1), g, costs, "pp", {0: 1}, gpu,
                             {"total": 8 * GiB, "available": 8 * GiB})
            self.assertEqual(base["resident_layers"], 0)
            with self.assertRaises(ValueError):
                auto.plan(args(moe_device_layers=-1), g, costs, "pp", {0: 1}, gpu, ram)
            plan = auto.plan(args(moe_device_layers="auto"), g, costs, "pp", {0: 1}, gpu, ram)
            self.assertGreater(plan["resident_layers"], 0)
            self.assertEqual(plan["host_budget_bytes"], 4 * GiB)
            self.assertEqual(plan["host_cma_bytes"], 3 * GiB)
            self.assertLessEqual(plan["host_estimated_bytes"], plan["host_budget_bytes"])


class HybridAutoTest(unittest.TestCase):
    def test_qwen35_fp8_payload_and_scale_are_budgeted_once(self):
        metadata = dict(model_type='qwen3_5_text', num_hidden_layers=4,
                        hidden_size=1024, num_attention_heads=8,
                        num_key_value_heads=2, head_dim=128,
                        intermediate_size=2048, max_position_embeddings=8192,
                        layer_types=['linear_attention'] * 3 + ['full_attention'],
                        linear_num_key_heads=4, linear_num_value_heads=8,
                        linear_key_head_dim=64, linear_value_head_dim=64,
                        linear_conv_kernel_dim=4, mtp_num_hidden_layers=1)
        model = auto.geometry(metadata, 'float16', 0)
        tensors = [auto.Tensor('model.layers.0.mlp.up_proj.weight', (128, 128), 16384, 'F8_E4M3'),
                   auto.Tensor('model.layers.0.mlp.up_proj.weight_scale_inv', (1, 1), 4, 'F32')]
        costs = auto.weight_costs(tensors, model, args(dtype='fp8_e4m3'))
        self.assertEqual(costs[1][0], 16388)
        self.assertEqual(model.kv, [0, 0, 0, 1024])

    def test_cli_opt_in_and_existing_defaults(self):
        defaults = make_normal_parser("test").parse_args([])
        self.assertFalse(auto.requested(defaults))
        self.assertEqual((defaults.moe_cuda_cache, defaults.moe_cpu_cache,
                          defaults.chunked_prefill_size, defaults.moe_device_layers), (0, 0, -1, -1))
        a = make_normal_parser("test").parse_args(sum((["--" + k, "auto"] for k in auto.AUTO_OPTIONS), []))
        self.assertTrue(auto.requested(a))
        self.assertTrue(all(getattr(a, k) == "auto" for k in auto.AUTO_OPTIONS))

    def test_resolved_parameters_reach_runtime_before_loading(self):
        with tempfile.TemporaryDirectory() as path:
            Path(path, "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
            a = make_normal_parser("test").parse_args([
                path, "--device", "cuda", "--moe_device", "numa", "--threads", "1",
                "--moe_cuda_cache", "auto", "--moe_device_layers", "auto",
                "--chunked_prefill_size", "auto"])
            runtime = MagicMock()
            model = runtime.model.return_value
            model.get_max_input_len.return_value = 16384
            model.get_max_batch.return_value = 1
            def resolve(a, query):
                a.moe_cuda_cache = GiB
                a.moe_device_layers = -1
                a.chunked_prefill_size = 1024
                return {"moe_cuda_cache": GiB}
            def load(*unused, **kw):
                runtime.set_moe_cuda_cache.assert_called_once_with(GiB)
                self.assertEqual(a.chunked_prefill_size, 1024)
                return model
            runtime.model.side_effect = load
            with patch.object(auto, "resolve", side_effect=resolve), \
                    patch.dict(os.environ, {}, clear=True), \
                    patch.dict(sys.modules, {"ftllm": types.SimpleNamespace(llm=runtime)}), \
                    redirect_stdout(io.StringIO()):
                self.assertIs(make_normal_llm_model(a), model)
            model.set_chunked_prefill_size.assert_called_once_with(1024)
            self.assertEqual(model.hybrid_auto_plan, {"moe_cuda_cache": GiB, "cuda_slab": 64})
            runtime.set_cuda_slab.assert_called_once_with(64)

    def test_host_expert_cache_growth_respects_explicit_limits(self):
        g, c, gpu, ram = fixture()
        g.family, g.experts = "qwen4", 256
        gpu[1]["free"] -= 2 * GiB
        a = args(moe_device_layers=-1, gpu_mem_ratio=.875, auto_gpu_memory_limit=6 * GiB)
        key = "moe_cuda_cache_growth_reserve"

        def plan(mode, limit):
            a.moe_cuda_cache = limit
            return auto.plan(a, g, c, mode, {0: 1, 1: 1}, gpu, ram, per_device_cache=True)

        for family, mode in (("qwen4", "pp"), ("qwen4", "tp"), ("qwen3_moe", "pp")):
            with self.subTest(mode=mode, family=family):
                g.family = family
                p = plan(mode, "auto")
                self.assertEqual(p[key], {0: 2 * GiB, 1: GiB})
                self.assertEqual(p["total_tokens"], 4096)
                for limit in (0, GiB):
                    self.assertNotIn(key, plan(mode, limit))

    def test_independent_cache_respects_stage_ownership_and_tiny_budget(self):
        g, c, gpu, ram = fixture()
        g.experts = 256
        a = args(moe_device_layers=-1)
        p = auto.plan(a, g, c, 'pp', {0: 1, 1: 1}, gpu, ram, per_device_cache=True)
        self.assertEqual(p['moe_cuda_cache_per_device'], {0: 2 * GiB, 1: 2 * GiB})
        # No allocation may consume the budget already reserved for workspace.
        overhead = p['gpu_estimated_bytes'][1] - p['moe_cuda_cache_per_device'][1]
        gpu[1]['free'] = overhead + (gpu[1]['total'] - p['gpu_budget_bytes'][1]) + MiB
        p = auto.plan(a, g, c, 'pp', {0: 1, 1: 1}, gpu, ram, per_device_cache=True)
        self.assertEqual(p['moe_cuda_cache_per_device'][1], 0)
        self.assertGreater(p['moe_cuda_cache_per_device'][0], 0)
        self.assertLessEqual(p['gpu_estimated_bytes'][1], p['gpu_budget_bytes'][1])
        gpu[1]['free'] = gpu[1]['total']
        for mode, backend in [('tp', 'numa'), ('pp', 'disk')]:
            q = auto.plan(args(moe_device=backend), g, c, mode, {0: 1, 1: 1}, gpu, ram,
                          per_device_cache=True)
            self.assertNotIn('moe_cuda_cache_per_device', q)

    def test_implicit_embedding_reserves_first_pp_stage_and_full_gpu_mtp(self):
        g, c, gpu, ram = fixture()
        g.experts = 256
        c = ([4 * GiB] * 4, *c[1:])
        a = args(moe_device_layers=-1)
        base = auto.plan(a, g, c, 'pp', {0: 1, 1: 1}, gpu, ram, per_device_cache=True)
        p = auto.plan(a, g, c, 'pp', {0: 1, 1: 1}, gpu, ram, per_device_cache=True,
                      implicit_embedding_bytes=GiB)
        self.assertEqual(base['moe_cuda_cache_per_device'][0] - p['moe_cuda_cache_per_device'][0], GiB)
        self.assertEqual(base['moe_cuda_cache_per_device'][1], p['moe_cuda_cache_per_device'][1])
        q = auto.plan(a, g, c, 'pp', {0: 1, 1: 1}, gpu, ram, per_device_cache=True,
                      implicit_embedding_bytes=GiB, hybrid_cpu_embedding=True)
        self.assertEqual(q['moe_cuda_cache_per_device'], base['moe_cuda_cache_per_device'])
        # A full-GPU candidate cannot use the hybrid CPU-embedding exemption.
        a.moe_device_layers, a.mtp = 0, 3
        gpu = {d: dict(total=32 * GiB, free=32 * GiB) for d in (0, 1)}
        p = auto.plan(a, g, c, 'pp', {0: 1, 1: 1}, gpu, ram, allow_full_gpu=True,
                      implicit_embedding_bytes=GiB, hybrid_cpu_embedding=True)
        q = auto.plan(a, g, c, 'pp', {0: 1, 1: 1}, gpu, ram, allow_full_gpu=True)
        for d in gpu:
            self.assertEqual(p['gpu_estimated_bytes'][d] - q['gpu_estimated_bytes'][d], GiB)

    def test_qwen_gguf_counts_embedded_mtp_once(self):
        meta = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41,
                "qwen4exp.nextn_predict_layers": 1, "qwen4exp.embedding_length": 2048,
                "qwen4exp.context_length": 1048576, "qwen4exp.expert_count": 256,
                "qwen4exp.expert_used_count": 8, "qwen4exp.expert_feed_forward_length": 512,
                "qwen4exp.attention.head_count_kv": 4, "qwen4exp.attention.key_length": 128}
        tensors = [auto.Tensor("blk.%d.ffn_up_exps.weight" % i, (256, 512, 2048), MiB, "gguf:12")
                   for i in (0, 40)]
        for suffix in ([], [4]):
            meta["qwen4exp.attention.compress_ratios"] = [0, 0, 0, 4] * 10 + suffix
            for mtp in (0, 7):
                g = auto.geometry(meta, "float16", mtp)
                self.assertEqual((g.layers, len(g.kv), sum(g.kv)),
                                 (40, 40 + bool(mtp), (10 + bool(mtp)) * 2176))
                experts = auto.weight_costs(tensors, g, args(mtp=mtp))[0]
                self.assertEqual(sum(experts), (1 + bool(mtp)) * MiB)
                self.assertEqual(40 in g.gguf_expert_bytes, bool(mtp))

    def test_qwen_gguf_embedding_budget_matches_packed_cuda_import(self):
        g, _, _, _ = fixture()
        row_bytes = {0: 1024, 1: 512, 30: 512, 2: 144, 3: 160, 6: 176, 8: 272,
                     10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 18: 98, 20: 144, 21: 110, 23: 136}
        for family in ("qwen4", "qwen3"):
            g.family = family
            for kind, size in row_bytes.items():
                tensors = [auto.Tensor("blk.0.ffn_up_exps.weight", (8, 64, 128), MiB, "gguf:11"),
                           auto.Tensor("token_embd.weight", (1024, 256), 1024 * size, "gguf:" + str(kind))]
                expected = 1024 * (size if family == "qwen4" or kind in (0, 1, 30) else 256 * 4)
                for cpu in (False, True):
                    costs = auto.weight_costs(tensors, g, args(cuda_embedding=True, low_gpu_mem=cpu))
                    self.assertEqual(costs[3], expected, (family, kind, cpu))
                    if family == "qwen4":
                        self.assertEqual(costs[2], 0 if cpu else expected)

    def test_cpu_and_gpu_paths_reject_auto_before_hardware_query(self):
        for main, moe, mode in [("cpu", "numa", "auto"), ("cuda:0", "cuda:0", "auto"),
                                ("cuda:0", "numa", "gpu")]:
            a = args(device=main, moe_device=moe)
            before = vars(a).copy()
            with patch.dict(os.environ, {"FASTLLM_EXECUTION_MODE": mode}, clear=True), \
                    self.assertRaises(ValueError):
                auto.resolve(a, lambda _: self.fail("unexpected CUDA access"))
            self.assertEqual(vars(a), before)

    def test_pp_resident_experts_receive_a_parsed_front_device_map(self):
        with tempfile.TemporaryDirectory() as path:
            Path(path, "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
            for backend in ("numa", "disk"):
                with self.subTest(backend=backend):
                    a = make_normal_parser("test").parse_args([
                        path, "--device", "cudapp=0,1", "--tp", "off", "--threads", "1",
                        "--moe_device", backend, "--moe_device_layers", "22"])
                    runtime = MagicMock()
                    runtime.model.return_value.get_max_input_len.return_value = 32768
                    runtime.model.return_value.get_max_batch.return_value = 1
                    with patch.dict(os.environ, {}, clear=True), \
                            patch.dict(sys.modules, {"ftllm": types.SimpleNamespace(llm=runtime)}), \
                            redirect_stdout(io.StringIO()):
                        make_normal_llm_model(a)
                    runtime.set_device_map.assert_any_call({"cuda:0": 1, "cuda:1": 1}, True)
                    runtime.set_layered_moe_device_map.assert_called_once_with(backend)
                    runtime.set_moe_device_layers.assert_any_call(22)

    def test_gguf_all_shards_and_missing_shard(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for i in range(2):
                write_gguf(p / ("tiny-%05d-of-00002.gguf" % (i + 1)),
                           {"general.architecture": "qwen4exp", "split.no": i, "split.count": 2,
                            "split.tensors.count": 2}, [("blk.%d.ffn_gate_exps.weight" % i, (8, 4, 2), 128)])
            _, tensors = auto.inventory(p / "tiny-00002-of-00002.gguf")
            self.assertEqual([t.bytes for t in tensors], [128, 128])
            self.assertEqual(tensors[0].shape, (2, 4, 8))
            (p / "tiny-00001-of-00002.gguf").unlink()
            with self.assertRaises(FileNotFoundError):
                auto.inventory(p / "tiny-00002-of-00002.gguf")

    def test_safetensors_validates_index_and_extents(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text('{}')
            header = json.dumps({"x": {"dtype": "F16", "shape": [8], "data_offsets": [0, 16]}}).encode()
            (p / "model.safetensors").write_bytes(struct.pack('<Q', len(header)) + header + bytes(16))
            _, tensors = auto.inventory(p)
            self.assertEqual(tensors[0].bytes, 16)
            (p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"missing": "model.safetensors"}}))
            with self.assertRaises(ValueError):
                auto.inventory(p)

    def test_fastllm_gguf_nested_and_symlink_shards_keep_quantized_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            shared = p / "shared"
            shared.mkdir()
            (p / "config.json").write_text('{}')
            weight_map = {}
            expected = []
            for i, kind in enumerate((19, 42, 29, 12, 11)):
                key = "layers.%d.ffn.experts.%d.w1.weight" % (i % 4, i)
                name = "experts/%d/model.safetensors" % i
                payload = struct.pack("<iii", 1, 9999, kind) + bytes(256 + i)
                header = json.dumps({key: {"dtype": "fastllm", "shape": [256, 256],
                                         "data_offsets": [0, len(payload)]}}).encode()
                file = p / name
                file.parent.mkdir(parents=True)
                target = Path(shared) / str(i) if i == 0 else file
                target.write_bytes(struct.pack("<Q", len(header)) + header + payload)
                if i == 0:
                    file.symlink_to(target)
                weight_map[key] = name
                expected.append(auto.Tensor(key, (256, 256), len(payload), "gguf:%d" % kind))
            (p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
            _, tensors = auto.inventory(p)
            self.assertEqual(tensors, expected)
            g, _, _, _ = fixture()
            self.assertEqual(sum(auto.weight_costs(tensors, g, args(dtype="float16"))[0]),
                             sum(t.bytes for t in expected))

    def test_safetensors_rejects_index_traversal_and_absolute_paths(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text('{}')
            for name in ("../outside.safetensors", "experts/../../outside.safetensors",
                         str(p / "model.safetensors"), "experts\\outside.safetensors"):
                with self.subTest(name=name):
                    (p / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": name}}))
                    with self.assertRaisesRegex(ValueError, "invalid safetensors shard path"):
                        auto.inventory(p)

    def test_fastllm_gguf_rejects_truncated_or_unsupported_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "config.json").write_text('{}')
            for payload in (bytes(8), struct.pack("<iii", 1, 9999, 19),
                            struct.pack("<iii", 2, 9999, 19) + bytes(32),
                            struct.pack("<iii", 1, 8, 19) + bytes(32),
                            struct.pack("<iii", 1, 9999, -1) + bytes(32)):
                with self.subTest(payload=payload[:12]):
                    header = json.dumps({"x": {"dtype": "fastllm", "shape": [256, 256],
                                              "data_offsets": [0, len(payload)]}}).encode()
                    (p / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + payload)
                    with self.assertRaisesRegex(ValueError, "fastllm"):
                        auto.inventory(p)

    def test_safetensors_subdirectories_and_path_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            parent = Path(d)
            model = parent / 'model'
            (model / 'experts').mkdir(parents=True)
            (model / 'config.json').write_text('{}')
            header = json.dumps({'x': {'dtype': 'F16', 'shape': [8],
                                      'data_offsets': [0, 16]}}).encode()
            payload = struct.pack('<Q', len(header)) + header + bytes(16)
            shard = model / 'experts' / 'rank0.safetensors'
            shard.write_bytes(payload)
            index = model / 'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map': {'x': 'experts/rank0.safetensors'}}))
            _, tensors = auto.inventory(model)
            self.assertEqual(tensors, [auto.Tensor('x', (8,), 16, 'F16')])
            outside = parent / 'outside.safetensors'
            outside.write_bytes(payload)
            (model / 'linked.safetensors').symlink_to(outside)
            (model / 'linked_dir').symlink_to(parent, target_is_directory=True)
            for name in ('../outside.safetensors', 'linked.safetensors',
                         'linked_dir/outside.safetensors', str(shard.resolve())):
                with self.subTest(name=name):
                    index.write_text(json.dumps({'weight_map': {'x': name}}))
                    with self.assertRaisesRegex(ValueError, 'invalid safetensors shard path'):
                        auto.inventory(model)

    def test_ngram_and_inactive_draft_do_not_become_gpu_weights(self):
        g, _, _, _ = fixture()
        a = args(ngram_device="disk")
        tensors = [auto.Tensor("per_layer_token_embd.weight", (8, 8), 64 * GiB, "gguf:1"),
                   auto.Tensor("token_embd.weight", (8, 8), MiB, "gguf:1"),
                   auto.Tensor("blk.0.ffn_down_exps.weight", (8, 8, 8), GiB, "gguf:1"),
                   auto.Tensor("blk.4.ffn_down_exps.weight", (8, 8, 8), GiB, "gguf:1")]
        e, dense, common, host, largest, snapshot = auto.weight_costs(tensors, g, a)
        self.assertEqual((sum(e), sum(dense), common, host, largest), (GiB, 0, 0, MiB, GiB))
        a.ngram_device = "cpu"
        self.assertEqual(auto.weight_costs(tensors, g, a)[3], 64 * GiB + MiB)

    def test_deepseek_native_lookup_tables_stay_off_gpu(self):
        g, _, _, _ = fixture()
        a = args(ngram_device="disk")
        t = [auto.Tensor("layers.1.engram.embed.weight", (1024, 256), 262144, "F8_E4M3"),
             auto.Tensor("layers.1.engram.embed.scale", (1024, 8), 8192, "F8_E8M0"),
             auto.Tensor("embed.weight", (1024, 8), 16384, "BF16"),
             auto.Tensor("layers.0.ffn.experts.0.w1.weight", (8, 8), 64, "F8_E4M3")]
        self.assertTrue(all(auto.is_lookup_table(x.name) for x in t[:2]))
        self.assertFalse(auto.is_lookup_table("layers.1.engram.wkv.weight"))
        e, dense, common, host, largest, _ = auto.weight_costs(t, g, a)
        self.assertEqual((sum(e), sum(dense), common, host, largest), (64, 0, 0, 16384, 16384))

    def test_native_16bit_experts_share_auto_cache(self):
        g, _, gpu, ram = fixture()
        g.experts = 256
        for kind, dtype in (("F16", "float16"), ("BF16", "bfloat16")):
            for stacked in (False, True):
                for device in ("cpu", "numa"):
                    with self.subTest(kind=kind, stacked=stacked, device=device):
                        suffix = "gate_up_proj" if stacked else "0.gateup_proj.weight"
                        shape = (256, 1024, 2048) if stacked else (1024, 2048)
                        t = [auto.Tensor("model.layers.0.mlp.experts." + suffix, shape,
                                         (256 if stacked else 1) * 4 * MiB, kind)]
                        for override in ("", dtype):
                            a = args(moe_device=device, moe_device_layers=-1, moe_dtype=override, _host_moe_shared=True)
                            costs = auto.weight_costs(t, g, a)
                            self.assertEqual(costs[0][0], t[0].bytes)
                            self.assertFalse(costs[-1])
                            if stacked:
                                p = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
                                self.assertGreater(p["moe_cuda_cache"], 0)
                                self.assertIn("moe_cuda_cache_growth_reserve", p)

    def test_native_16bit_cpu_cache_uses_build_capability(self):
        g, _, gpu, ram = fixture()
        g.experts = 256
        t = [auto.Tensor("model.layers.0.mlp.experts.gate_up_proj", (256, 1024, 2048), GiB, "BF16")]
        a = args(moe_device="cpu", moe_device_layers=-1)
        with patch("fastllm_pytools.env.env", types.SimpleNamespace(use_numas=True)), \
                patch.object(auto, "model_inputs", return_value=({}, t, g)), \
                patch.object(auto, "host_memory", return_value=ram), redirect_stdout(io.StringIO()):
            plan = auto.resolve(a, gpu.__getitem__)
        self.assertIn("moe_cuda_cache_growth_reserve", plan)
        self.assertFalse(hasattr(a, "_host_moe_shared"))

    def test_native_16bit_cache_requires_compatible_layout(self):
        g, *_ = fixture()
        for name in ("0.down_proj.weight", "down_proj"):
            t = [auto.Tensor("model.layers.0.mlp.experts." + name, (8, 8), 128, "BF16")]
            for family in ("glm5", "deepseek_v41"):
                g.family = family
                with self.assertRaises(ValueError):
                    auto.weight_costs(t, g, args())
            g.family = "qwen4"
            with self.assertRaises(ValueError):
                auto.weight_costs(t, g, args(moe_dtype="float32"))
            with self.assertRaises(ValueError):
                auto.weight_costs(t, g, args(moe_device="cpu", _host_moe_shared=False))
            self.assertEqual(auto.weight_costs(t, g, args(moe_cuda_cache=0))[0][0], 128)

    def test_native_fp8_experts_support_numa_cuda_cache(self):
        from dataclasses import replace
        g, _, _, _ = fixture()
        for family in ("glm5", "deepseek_v41"):
            for kind in ("F8_E4M3", "F8_E4M3FN"):
                for dtype in ("auto", "fp8_e4m3"):
                    with self.subTest(family=family, kind=kind, dtype=dtype):
                        t = [auto.Tensor("layers.0.ffn.experts.0.up_proj.weight", (8, 8), 64, kind)]
                        e, *_ = auto.weight_costs(t, replace(g, family=family), args(dtype=dtype))
                        self.assertEqual(e[0], 64)
            t = [auto.Tensor("layers.0.ffn.experts.0.up_proj.weight", (8, 8), 64, "F8_E5M2")]
            with self.assertRaises(ValueError):
                auto.weight_costs(t, replace(g, family=family), args())

    def test_deepseek_pp_head_and_idle_vision_are_not_replicated(self):
        g = auto.geometry(self.dspark_metadata(), "float16", 0)
        tensors = [auto.Tensor("layers.0.ffn.experts.0.w1.weight", (8, 8), 64, "gguf:1"),
                   auto.Tensor("head.weight", (16, 8), 256, "BF16"),
                   auto.Tensor("norm.weight", (8,), 32, "F32"),
                   auto.Tensor("vision.blocks.0.attn.wqkv.weight", (8, 8), 128, "F16"),
                   auto.Tensor("aligner.w1.weight", (8, 8), 128, "F16"),
                   auto.Tensor("image_start", (8,), 32, "F32")]
        _, dense, common, host, _, _ = auto.weight_costs(tensors, g, args())
        self.assertEqual(common, 0)
        self.assertEqual(dense, [0, 0, 0, 544])
        self.assertEqual(host, 288)

    def test_hf_weight_conversion_counts_unpacked_values(self):
        g, _, _, _ = fixture()
        a = args(dtype="float16", moe_cuda_cache=0)
        t = [auto.Tensor("model.layers.0.mlp.experts.0.up_proj.weight", (8, 8), 64, "F8_E4M3"),
             auto.Tensor("model.layers.0.mlp.experts.0.down_proj.weight", (8, 4), 32, "U8")]
        self.assertEqual(auto.weight_costs(t, g, a)[0][0], 256)
        a.moe_cuda_cache = "auto"
        with self.assertRaises(ValueError):
            auto.weight_costs(t, g, a)

    def test_qwen_visual_budget_matches_execution_device(self):
        g, _, _, _ = fixture()
        g.family = "qwen4"
        tensors = [auto.Tensor("model.layers.0.mlp.experts.0.up_proj.weight", (8, 8), 64, "F8_E4M3"),
                   auto.Tensor("model.visual.blocks.0.attn.qkv.weight", (24, 8), 384, "F16"),
                   auto.Tensor("model.visual.blocks.0.norm1.weight", (8,), 32, "F32")]
        for environment in ({}, {"FASTLLM_QWEN4_VISION_DEVICE": "cpu"}):
            for device in (None, "auto", "cpu", "cuda", "cuda:1"):
                with self.subTest(environment=environment, device=device), patch.dict(os.environ, environment, clear=True):
                    e, dense, common, host, _, _ = auto.weight_costs(tensors, g, args(vision_device=device))
                    cpu = (device or environment.get("FASTLLM_QWEN4_VISION_DEVICE")) == "cpu"
                    self.assertEqual(common, 0 if cpu else 416)
                    self.assertEqual(g.vision_bytes, common)
                    self.assertEqual(host, 416)
                    self.assertEqual(sum(e), 64)
                    self.assertEqual(sum(dense), 0)
                    tiered = auto.weight_costs(tensors, g, args(vision_device=device, kvmem=4096))
                    self.assertEqual(tiered[2], common)
                    self.assertEqual(g.vision_bytes, tiered[2])
                    self.assertEqual(tiered[3], 416)

    def test_lazy_vision_budget_survives_cache_growth(self):
        g, costs, gpu, ram = fixture()
        g.family, g.experts, g.vision_bytes = "qwen4", 256, 512 * MiB
        costs = (*costs[:2], costs[2] + g.vision_bytes, *costs[3:])
        for device, owner in (("cuda:1", 1), ("auto", 0)):
            a = args(moe_device_layers=-1, moe_cuda_cache="auto", vision_device=device, gpu_mem_ratio=.875)
            p = auto.plan(a, g, costs, "tp", {0: 1, 1: 1}, gpu, ram, per_device_cache=True)
            reserve = p["moe_cuda_cache_growth_reserve"]
            for rank in (0, 1):
                self.assertEqual(reserve[rank], gpu[rank]["free"] // 8 +
                                 (g.vision_bytes if rank == owner else 0))

    def test_dedicated_vision_gpu_has_its_own_budget(self):
        g, costs, gpu, ram = fixture()
        g.family, g.experts, g.vision_bytes = "qwen4", 256, 512 * MiB
        costs = (*costs[:2], costs[2] + g.vision_bytes, *costs[3:])
        a = args(vision_device="cuda:1", multimodal=True, gpu_mem_ratio=.875)
        native = types.SimpleNamespace(qwen4_vision_workspace_bytes=MagicMock(return_value=GiB))
        with patch.dict(sys.modules, {"fastllm_pytools.llm": native}), \
                patch("fastllm_pytools.util.vision_patch_limit", return_value=65536):
            p = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
            self.assertEqual(p["vision_weight_bytes_per_device"], {1: 512 * MiB})
            self.assertEqual(p["vision_workspace_bytes_per_device"], {1: GiB})
            gpu[1]["free"] = GiB
            with self.assertRaisesRegex(ValueError, "Vision device cuda:1 needs"):
                auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
            del gpu[1]
            with self.assertRaisesRegex(ValueError, "cuda:1 is not visible"):
                auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)

    def test_vision_budget_respects_rank_ownership(self):
        g, _, _, _ = fixture()
        g.vision_config = {"num_heads": 16, "intermediate_size": 4304}
        g.vision_bytes, g.vision_shard_bytes = 850 * MiB, 780 * MiB
        mapping = {1: 1, 0: 1}
        a = args(atype="float16", vision_device="auto")
        self.assertEqual(auto._qwen_vision_budget(a, g, mapping, True, 0),
                         ({1: 460 * MiB, 0: 460 * MiB}, {}))
        self.assertEqual(auto._qwen_vision_budget(a, g, mapping, False, 0), ({1: 850 * MiB}, {}))
        a.vision_device = "cuda:0"
        self.assertEqual(auto._qwen_vision_budget(a, g, mapping, True, 0), ({0: 850 * MiB}, {}))

    def test_hf_integer_auxiliary_buffers_are_not_packed_weights(self):
        g, _, _, _ = fixture()
        t = [auto.Tensor("model.layers.0.mlp.experts.0.down_proj.weight", (8, 4), 32, "U8"),
             auto.Tensor("model.layers.1.ple.ple_embedding.layer_multipliers", (3,), 24, "I64")]
        self.assertEqual(auto.weight_costs(t, g, args())[1][1], 24)
        t.append(auto.Tensor("model.layers.0.mlp.experts.0.up_proj.weight", (8, 4), 128, "I32"))
        with self.assertRaises(ValueError):
            auto.weight_costs(t, g, args())

    def test_native_packed_fp4_scales_are_counted_once(self):
        from dataclasses import replace
        g, _, _, _ = fixture()
        prefix = "layers.0.ffn.experts.0.w1"
        for family in ("deepseek_v41", "qwen4", "glm5"):
            for kind in ("I8", "U8"):
                for suffix in (".weight_scale_inv", ".weight_scale", ".scale_inv", ".scale"):
                    for dtype in ("auto", "nvfp4"):
                        with self.subTest(family=family, kind=kind, suffix=suffix, dtype=dtype):
                            # Eight rows of 64 values: 256 packed bytes, 16
                            # block32 scale bytes. The block16 fallback is 288.
                            w = auto.Tensor(prefix + ".weight", (8, 32), 256, kind)
                            scale = auto.Tensor(prefix + suffix, (8, 2), 16, "F8_E8M0")
                            for tensors in ([w, scale], [scale, w]):
                                costs = auto.weight_costs(tensors, replace(g, family=family), args(dtype=dtype))
                                self.assertEqual((costs[0][0], costs[4]), (288, 288))

    def test_packed_fp4_scale_replication_and_raw_mxfp4(self):
        g, _, _, _ = fixture()
        prefix = "model.layers.0.mlp.experts.0.down_proj"
        w = auto.Tensor(prefix + ".weight", (8, 32), 256, "U8")
        # Row-broadcast scales and larger source groups must still reserve
        # one scale per runtime block and output row.
        for shape, size, kind in [((2, 2), 4, "F8_E8M0"), ((8, 1), 8, "F8_E8M0"),
                                  ((8, 4), 32, "F8_E8M0"), ((8, 2), 16, "U8")]:
            with self.subTest(shape=shape, kind=kind):
                scale = auto.Tensor(prefix + ".weight_scale", shape, size, kind)
                self.assertEqual(auto.weight_costs([scale, w], g, args())[0][0], 288)

    def test_e4m3_packed_fp4_covers_compact_alignment_and_float_scales(self):
        from dataclasses import replace
        g, _, _, _ = fixture()
        prefix = "model.layers.0.mlp.experts.0.gate_proj"
        # Compact 16-value rows need 16 bytes including global scale/alignment;
        # 32-value rows need 24. For 64 values the float-scale fallback needs 48.
        for columns, expected in [(16, 48), (32, 72), (64, 144)]:
            w = auto.Tensor(prefix + ".weight", (3, columns // 2), 3 * columns // 2, "U8")
            scale = auto.Tensor(prefix + ".weight_scale", (3, columns // 16), 3 * columns // 16, "F8_E4M3")
            global_scale = auto.Tensor(prefix + ".weight_scale_2", (), 4, "F32")
            for family in ("qwen4", "glm5", "deepseek_v41"):
                for backend in ("numa", "cpu", "disk"):
                    with self.subTest(columns=columns, family=family, backend=backend):
                        costs = auto.weight_costs([scale, global_scale, w], replace(g, family=family),
                                                 args(moe_device=backend, moe_cuda_cache=0))
                        self.assertEqual(costs[0][0], expected + 4)
                        self.assertEqual(costs[4], expected)

    def test_packed_fp4_unrecognized_metadata_keeps_conservative_bound(self):
        g, _, _, _ = fixture()
        prefix = "layers.0.ffn.experts.0.w1"
        w = auto.Tensor(prefix + ".weight", (8, 32), 256, "I8")
        scales = [None, auto.Tensor(prefix + ".scale", (8, 2), 64, "F32"),
                  auto.Tensor(prefix + ".scale", (8, 2), 15, "F8_E8M0"),
                  auto.Tensor(prefix + ".scale", (3, 2), 6, "F8_E8M0"),
                  auto.Tensor(prefix + ".scale", (8, 4), 32, "U8"),
                  auto.Tensor(prefix + ".scale", (8, 2), 16, "F8_E4M3")]
        for scale in scales:
            with self.subTest(scale=scale):
                ts = [w] + ([scale] if scale else [])
                self.assertGreaterEqual(auto.weight_costs(ts, g, args())[0][0], 512)
        # Match loader priority: an invalid first scale cannot be replaced by
        # a convenient lower-priority tensor to shrink the budget.
        ts = [w, auto.Tensor(prefix + ".weight_scale_inv", (8, 2), 64, "F32"),
              auto.Tensor(prefix + ".scale", (8, 2), 16, "F8_E8M0")]
        self.assertGreaterEqual(auto.weight_costs(ts, g, args())[0][0], 512)

    def test_packed_fp4_explicit_conversion_and_expert_override(self):
        g, _, _, _ = fixture()
        prefix = "layers.0.ffn.experts.0.w1"
        ts = [auto.Tensor(prefix + ".weight", (8, 32), 256, "I8"),
              auto.Tensor(prefix + ".scale", (8, 2), 16, "F8_E8M0")]
        for dtype, minimum in [("float16", 1024), ("bfloat16", 1024), ("float32", 2048)]:
            with self.subTest(dtype=dtype):
                costs = auto.weight_costs(ts, g, args(dtype=dtype, moe_cuda_cache=0))
                self.assertGreaterEqual(costs[0][0], minimum)
                costs = auto.weight_costs(ts, g, args(dtype=dtype, moe_dtype="nvfp4"))
                self.assertEqual(costs[0][0], 288)
        costs = auto.weight_costs(ts, g, args(dtype="nvfp4", moe_dtype="float32", moe_cuda_cache=0))
        self.assertGreaterEqual(costs[0][0], 2048)

    def test_packed_fp4_real_geometry_fits_384gib_numa_plan(self):
        g = auto.Geometry("deepseek_v41", 40, 131072, 5120, 384, 6, 2304,
                          [4224] + [0] * 39, [131072] * 40, 1, 360448, 4096)
        tensors = []
        for layer in range(40):
            for projection, shape, scale_shape in [
                    ("gate_up_proj", (384, 4608, 2560), (384, 4608, 160)),
                    ("down_proj", (384, 5120, 1152), (384, 5120, 72))]:
                prefix = "model.layers.%d.mlp.experts.%s" % (layer, projection)
                import math
                tensors.extend([auto.Tensor(prefix + ".weight", shape, math.prod(shape), "I8"),
                                auto.Tensor(prefix + ".scale", scale_shape, math.prod(scale_shape), "F8_E8M0")])
        a = args(tokens=131072, max_context_length=131072, chunked_prefill_size=4096,
                 moe_device_layers=-1, moe_cuda_cache=20 * GiB)
        costs = auto.weight_costs(tensors, g, a)
        # 270 GiB of payload+scales on the block32 backend; keep about 285 GiB
        # for the larger block16 fallback instead of the old 522 GiB estimate.
        self.assertEqual(sum(costs[0]), 305764761600)
        gpu = {0: {"total": 72 * GiB, "free": 71 * GiB}}
        with patch.dict(os.environ, {}, clear=True):
            p = auto.plan(a, g, costs, "pp", {0: 1}, gpu,
                          {"total": 384 * GiB, "available": 352 * GiB})
            self.assertEqual(p["moe_device_layers"], -1)
            self.assertLess(p["host_estimated_bytes"], p["host_budget_bytes"])
            with self.assertRaises(ValueError):
                auto.plan(a, g, costs, "pp", {0: 1}, gpu,
                          {"total": 256 * GiB, "available": 256 * GiB})

    def test_host_reserve_keeps_floor_and_caps_large_machine_budget(self):
        g, c, gpu, _ = fixture()
        a = args(moe_device_layers=-1, moe_cuda_cache=0)
        for total, available, reserve in [(8 * GiB, 8 * GiB, GiB),
                                          (32 * GiB, 28 * GiB, 32 * GiB // 10),
                                          (128 * GiB, 120 * GiB, 4 * GiB)]:
            with self.subTest(total=total), patch.dict(os.environ, {}, clear=True):
                ram = {"total": total, "available": available}
                p = auto.plan(a, g, c, "pp", {0: 1}, gpu, ram)
                self.assertEqual(p["host_budget_bytes"], available - reserve)
                # The reserve remains unavailable even when total RAM is large.
                ram["available"] = p["host_estimated_bytes"] + reserve - 1
                with self.assertRaises(ValueError):
                    auto.plan(a, g, c, "pp", {0: 1}, gpu, ram)

    def test_explicit_host_budget_bypasses_detection_but_still_checks_capacity(self):
        g, costs, gpu, ram = fixture()
        a = args(moe_device_layers=-1, moe_cuda_cache=0)
        normal = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
        required = normal["host_estimated_bytes"]
        # Simulate CMA/cgroup accounting leaving less than the required RAM.
        detected = {"total": 2 * GiB, "available": 0, "cma": GiB}
        with self.assertRaises(ValueError):
            auto.plan(a, g, costs, "pp", {0: 1}, gpu, detected)
        a.force_ddr_limit = required
        forced = auto.plan(a, g, costs, "pp", {0: 1}, gpu, detected)
        self.assertEqual(forced["host_budget_bytes"], required)
        self.assertEqual(forced["force_ddr_limit"], required)
        self.assertEqual(forced["gpu_budget_bytes"], normal["gpu_budget_bytes"])
        self.assertEqual(detected, {"total": 2 * GiB, "available": 0, "cma": GiB})
        # An explicit budget remains a capacity constraint, even below detection.
        a.force_ddr_limit = required - 1
        with self.assertRaises(ValueError):
            auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)

    def test_pageable_weights_keep_cache_plan_without_full_snapshot(self):
        g, c, gpu, ram = fixture()
        plans = []
        for pinned in ("1", "0"):
            with patch.dict(os.environ, {"FT_PINNED_WEIGHT": pinned}):
                plans.append(auto.plan(args(moe_device_layers=-1), g, c, "pp", {0: 1}, gpu, ram))
        self.assertEqual(plans[0]["host_estimated_bytes"], plans[1]["host_estimated_bytes"])
        self.assertEqual(plans[0]["moe_cuda_cache"], plans[1]["moe_cuda_cache"])
        self.assertGreater(plans[1]["moe_cuda_cache"], 0)

    def test_snapshot_fallback_counts_a_second_host_copy(self):
        g, c, gpu, ram = fixture()
        p = auto.plan(args(), g, c, "pp", {0: 1}, gpu, ram)
        c = (*c[:-1], True)
        q = auto.plan(args(), g, c, "pp", {0: 1}, gpu, ram)
        self.assertEqual(q["host_estimated_bytes"] - p["host_estimated_bytes"], 4 * GiB)

    def test_cgroup_parent_and_current_usage(self):
        for v2 in (True, False):
            with self.subTest(v2=v2), tempfile.TemporaryDirectory() as d:
                p = Path(d)
                proc, mount = p / "proc", p / "cgroup"
                (proc / "self").mkdir(parents=True)
                child = mount / "job" / "child"
                child.mkdir(parents=True)
                (proc / "meminfo").write_text("MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n")
                (proc / "self/cgroup").write_text("0::/job/child\n" if v2 else "4:memory:/job/child\n")
                fs = "cgroup2 cgroup rw" if v2 else "cgroup memory rw,memory"
                (proc / "self/mountinfo").write_text("1 0 0:1 / %s rw - %s\n" % (mount, fs))
                limit, current = ("memory.max", "memory.current") if v2 else ("memory.limit_in_bytes", "memory.usage_in_bytes")
                (child / limit).write_text("max" if v2 else str(1 << 63))
                (child / current).write_text(str(GiB))
                (child.parent / limit).write_text(str(8 * GiB))
                (child.parent / current).write_text(str(3 * GiB))
                for cma, available in [(0, 5 * GiB), (8 * GiB, 5 * GiB), (20 * GiB, 4 * GiB)]:
                    # Apply the physical CMA constraint before intersecting it
                    # with the parent cgroup's remaining budget, not afterwards.
                    with self.subTest(cma=cma):
                        (proc / "meminfo").write_text(
                            "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\nCmaTotal: %d kB\n" % (cma // 1024))
                        self.assertEqual(auto.host_memory(proc),
                            {"total": 8 * GiB, "available": available, "cma": cma})

    def test_available_gpu_memory_is_reserved_below_ratio(self):
        g, c, gpu, ram = fixture()
        gpu[0]["free"] = 7 * GiB
        a = args(gpu_mem_ratio=.75)
        p = auto.plan(a, g, c, "pp", {0: 1}, gpu, ram)
        self.assertEqual(p["gpu_budget_bytes"][0], 5 * GiB)  # 7 free - 2 reserve
        self.assertLessEqual(p["gpu_estimated_bytes"][0], 5 * GiB)
        self.assertEqual(p["resident_layers"], 0)
        self.assertEqual((a.tokens, a.chunked_prefill_size), (4096, 512))

    def test_more_kv_or_batch_cannot_increase_auto_cache(self):
        g, c, gpu, ram = fixture()
        base = auto.plan(args(), g, c, "pp", {0: 1}, gpu, ram)
        for changes in ({"tokens": 32768}, {"max_batch": 8}, {"mtp": 4}, {"moe_experts": 8}):
            p = auto.plan(args(**changes), g, c, "pp", {0: 1}, gpu, ram)
            self.assertLessEqual(p["moe_cuda_cache"], base["moe_cuda_cache"])
            self.assertGreater(p["workspace_bytes_per_device"], base["workspace_bytes_per_device"])

    def test_tp_shards_experts_but_does_not_shard_host_allocation(self):
        g, c, gpu, ram = fixture()
        a = args(moe_device_layers=2, moe_cuda_cache=0)
        p = auto.plan(a, g, c, "tp", {0: 1, 1: 1}, gpu, ram)
        self.assertEqual(p["gpu_estimated_bytes"][0], p["gpu_estimated_bytes"][1])
        q = auto.plan(args(moe_cuda_cache=0), g, c, "tp", {0: 1, 1: 1}, gpu, ram)
        self.assertEqual(q["host_estimated_bytes"] - p["host_estimated_bytes"], 2 * GiB)
        self.assertEqual(p["gpu_estimated_bytes"][0] - q["gpu_estimated_bytes"][0], GiB)

    def test_pp_resident_prefix_uses_its_own_device_partition(self):
        g, c, gpu, ram = fixture()
        a = args(moe_device_layers=2, moe_cuda_cache=0)
        p = auto.plan(a, g, c, "pp", {0: 1, 1: 1}, gpu, ram)
        q = auto.plan(args(moe_cuda_cache=0), g, c, "pp", {0: 1, 1: 1}, gpu, ram)
        for d in gpu:
            self.assertEqual(p["gpu_estimated_bytes"][d] - q["gpu_estimated_bytes"][d], GiB)

    def test_joint_plan_fits_host_limit_without_changing_explicit_chunk(self):
        g, c, gpu, ram = fixture()
        # 4 GiB of experts cannot fit alongside the load group + runtime.
        ram = {"total": 6 * GiB, "available": 6 * GiB}
        a = args(moe_device_layers="auto", chunked_prefill_size=512)
        p = auto.plan(a, g, c, "tp", {0: 1, 1: 1}, gpu, ram)
        self.assertGreater(p["resident_layers"], 0)
        self.assertEqual(p["chunked_prefill_size"], 512)
        self.assertLessEqual(p["host_estimated_bytes"], p["host_budget_bytes"])
        for device in gpu:
            self.assertLessEqual(p["gpu_estimated_bytes"][device], p["gpu_budget_bytes"][device])

    def test_explicit_cache_failure_does_not_reduce_context(self):
        g, c, gpu, ram = fixture()
        a = args(moe_cuda_cache=8 * GiB, chunked_prefill_size="auto")
        before = copy.deepcopy(vars(a))
        with self.assertRaises(ValueError):
            auto.plan(a, g, c, "pp", {0: 1}, gpu, ram)
        self.assertEqual(vars(a), before)

    def test_disk_host_cache_respects_effective_ram(self):
        g, c, gpu, _ = fixture()
        ram = {"total": 6 * GiB, "available": 6 * GiB}
        p = auto.plan(args(moe_device="disk", moe_cpu_cache="auto"), g, c, "pp", {0: 1}, gpu, ram)
        self.assertGreater(p["moe_cpu_cache"], 0)
        self.assertLess(p["moe_cpu_cache"], 4 * GiB)
        self.assertLessEqual(p["host_estimated_bytes"], 5 * GiB)

    def test_qwen_gguf_disk_auto_does_not_budget_unsupported_gpu_cache(self):
        g, costs, gpu, ram = fixture()
        g.family = "qwen4"
        a = args(path="unused.gguf", moe_device="disk", moe_cpu_cache="auto")
        with patch.object(auto, "inventory", return_value=({"general.architecture": "qwen4exp"}, [])), \
                patch.object(auto, "geometry", return_value=g), \
                patch.object(auto, "weight_costs", return_value=costs), \
                patch.object(auto, "host_memory", return_value=ram), \
                patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            result = auto.resolve(a, gpu.__getitem__)
        self.assertEqual(a.moe_cuda_cache, 0)
        self.assertGreater(a.moe_cpu_cache, 0)
        self.assertTrue(result["notes"])

    def test_draft_experts_follow_model_placement_and_preserve_mtp(self):
        g, costs, gpu, ram = fixture()
        g.kv.append(1024)
        g.state.append(MiB)
        experts, dense, *rest = costs
        costs = (experts + [GiB], dense + [MiB], *rest)
        a = args(mtp=3, moe_cuda_cache=0)
        before = vars(a).copy()
        g.family = "qwen4"
        qwen = auto.plan(a, g, costs, "tp", {0: 1, 1: 1}, gpu, ram)
        g.family = "glm5"
        glm = auto.plan(a, g, costs, "tp", {0: 1, 1: 1}, gpu, ram)
        self.assertEqual(glm["host_estimated_bytes"] - qwen["host_estimated_bytes"], GiB)
        for d in gpu:
            self.assertEqual(qwen["gpu_estimated_bytes"][d] - glm["gpu_estimated_bytes"][d],
                             GiB // 2 + 2 * g.experts * 2 * MiB)
        self.assertEqual(vars(a), before)
        a.cuda_slab = 64
        g.family = "qwen4"
        packed = auto.plan(a, g, costs, "tp", {0: 1, 1: 1}, gpu, ram)
        for d in gpu:
            self.assertEqual(packed["gpu_estimated_bytes"][d] - glm["gpu_estimated_bytes"][d], GiB // 2)

    def test_auto_kv_precision_follows_explicit_activation_precision(self):
        g, costs, gpu, ram = fixture()
        a = args(atype="float32", kv_cache_dtype="auto")
        with patch.object(auto, "inventory", return_value=({}, [])), \
                patch.object(auto, "geometry", return_value=g) as geometry, \
                patch.object(auto, "weight_costs", return_value=costs), \
                patch.object(auto, "host_memory", return_value=ram), \
                patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            auto.resolve(a, gpu.__getitem__)
        geometry.assert_called_once_with({}, "float32", 0, 0)
        self.assertEqual((a.atype, a.kv_cache_dtype), ("float32", "auto"))

    def test_disk_moe_keeps_cuda_shared_experts_in_dense_budget(self):
        from dataclasses import replace
        g, _, _, _ = fixture()
        g = replace(g, family="deepseek_v41")
        tensors = [auto.Tensor("layers.0.ffn.experts.0.w1.weight", (64, 32), 2048, "F8_E4M3"),
                   auto.Tensor("layers.0.ffn.shared_experts.w1.weight", (64, 32), 2048, "F8_E4M3")]
        a = args(moe_device="disk", cuda_shared_expert="true", dtype="auto")
        experts, dense, _, host, *_ = auto.weight_costs(tensors, g, a)
        self.assertEqual((experts[0], dense[0], host), (2048, 4096, 0))
        a.cuda_shared_expert = "false"
        experts, dense, _, host, *_ = auto.weight_costs(tensors, g, a)
        self.assertEqual((experts[0], dense[0], host), (2048, 0, 4096))

    def test_deepseek_shared_compressed_cache_accounting(self):
        md = {"model_type": "deepseek_v41", "num_hidden_layers": 4,
              "max_position_embeddings": 65536, "hidden_size": 4096,
              "n_routed_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
              "head_dim": 512, "index_head_dim": 128, "num_attention_heads": 64,
              "compress_ratios": [1, 1, 2, 2], "kv_source_layer_ids": [0, 2],
              "index_source_layer_ids": [0, 2], "sliding_window": 128}
        g = auto.geometry(md, "fp8_e4m3", 0)
        self.assertEqual(g.kv, [528 + 132, 0, 264 + 66, 0])
        self.assertEqual(g.state, [128 * 528] * 4)
        self.assertEqual(auto.geometry(md, "fp4", 0).kv, [288 + 68, 0, 144 + 34, 0])
        self.assertEqual(g.streamed_kv, [])

    def dspark_metadata(self):
        return {"model_type": "deepseek_v41", "num_hidden_layers": 4,
                "max_position_embeddings": 1048576, "hidden_size": 4096,
                "n_routed_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
                "head_dim": 512, "index_head_dim": 128, "num_attention_heads": 64,
                "compress_ratios": [1, 1, 2, 2, 0, 0], "kv_source_layer_ids": [0, 2],
                "index_source_layer_ids": [0, 2], "sliding_window": 128,
                "num_nextn_predict_layers": 2, "dspark_block_size": 5,
                "dspark_target_layer_ids": [2, 3], "dspark_noise_token_id": 100,
                "dspark_markov_rank": 32, "dspark_n_routed_experts": 128,
                "dspark_num_experts_per_tok": 3, "vocab_size": 1024}

    def test_v41_runtime_records_use_each_groups_expert_count(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        tensors = [auto.Tensor("layers.0.ffn.experts.0.w1.weight", (8, 8), 256 * MiB, "gguf:8"),
                   auto.Tensor("mtp.0.ffn.experts.0.w1.weight", (8, 8), 256 * MiB, "gguf:8")]
        auto.weight_costs(tensors, g, args(dspark=7))
        self.assertEqual(g.runtime["expert_records"], {0: MiB, 4: 2 * MiB})
        self.assertEqual(g.runtime["gguf_layers"], {0, 4})

    def test_v41_graph_slots_coexist_with_prefill_and_scale_with_draft_lengths(self):
        def reserve(drafts, chunk=4096, graph="1", mapping=None):
            g = auto.geometry(self.dspark_metadata(), "fp4", 0, drafts)
            g.runtime["expert_records"] = {i: 16 * MiB for i in range(g.layers)}
            a = args(auto=True, dspark=drafts, fast_prefill=True, moe_device_layers=-1)
            devices = mapping or {0: 1, 1: 1}
            with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": graph}, clear=True):
                return auto._v41_runtime_bytes(a, g, "pp", devices, 0, 8192, 1, chunk)
        short, long = reserve(3), reserve(7)
        self.assertGreater(long["graphs"][0], short["graphs"][0])
        self.assertGreater(long["graphs"][1], long["graphs"][0])  # draft/head on final PP stage
        self.assertEqual(reserve(7, 8192)["graphs"], long["graphs"])  # prefill is never captured
        self.assertGreater(reserve(7, 8192)["prefill_persistent"][0], long["prefill_persistent"][0])
        self.assertEqual(reserve(7, graph="0")["graphs"], {0: 0, 1: 0})
        self.assertEqual(reserve(7, mapping={3: 1})["prefill_persistent"][3], long["prefill_persistent"][0])

    def test_sm75_small_q5_graph_workspace_tracks_placement_and_shapes(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        tensors = [auto.Tensor("layers.0.ffn.experts.0.w1.weight", (8, 8), MiB, "gguf:8"),
                   auto.Tensor("layers.0.attn.wq_b.weight", (8192, 2048), MiB, "gguf:13"),
                   auto.Tensor("layers.1.attn.wo_a.weight", (1024, 4096), MiB, "gguf:13"),
                   auto.Tensor("layers.0.ffn.shared_experts.w1.weight", (2304, 5120), MiB, "gguf:13"),
                   auto.Tensor("layers.0.ffn.shared_experts.w3.weight", (2304, 5120), MiB, "gguf:13"),
                   auto.Tensor("head.weight", (32768, 4096), MiB, "gguf:13"),
                   auto.Tensor("mtp.0.attn.wq_b.weight", (8192, 2048), MiB, "gguf:13")]
        a = args(auto=True, dspark=7, moe_device_layers=-1)
        auto.weight_costs(tensors, g, a)
        self.assertEqual(set(g.runtime["q5_projections"]), {0, 1, 3, 4})
        native = g.runtime["q5_projections"]
        aliases = {"layers.0.ffn.shared_experts.w1.weight": "blk.0.ffn_gate_shexp.weight",
                   "layers.0.ffn.shared_experts.w3.weight": "blk.0.ffn_up_shexp.weight",
                   "head.weight": "output.weight"}
        auto.weight_costs([auto.Tensor(aliases.get(t.name, t.name), t.shape, t.bytes, t.kind)
                           for t in tensors], g, a)
        self.assertEqual(g.runtime["q5_projections"], native)
        def reserve(capability, graph="1", chunk=512):
            with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": graph}, clear=True):
                return auto._v41_runtime_bytes(a, g, "pp", {0: 1, 1: 1}, 0, 8192, 1, chunk,
                                               {d: {"capability": capability} for d in (0, 1)})
        old, new = reserve(120), reserve(75)
        # Five verifier slots (4..8 rows), plus the seven-row draft on GPU 1.
        self.assertEqual(new["graphs"][0] - old["graphs"][0], 34 * 65536)
        self.assertEqual(new["graphs"][1] - old["graphs"][1], 70 * 65536)
        self.assertEqual(reserve(75, chunk=2048)["graphs"], new["graphs"])
        self.assertEqual(reserve(75, graph="0")["graphs"], {0: 0, 1: 0})
        a.dspark = 0
        g.dspark_block_size = 0
        self.assertEqual(reserve(75)["graphs"], reserve(120)["graphs"])

    def test_v41_disk_and_independent_draft_graph_reservations(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        g.runtime["expert_records"] = {i: 16*MiB for i in range(g.layers)}
        a = args(auto=True, dspark=7, moe_device_layers=-1)
        def reserve(graph, disk=False):
            with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": graph}, clear=True):
                return auto._v41_runtime_bytes(a, g, "pp", {0: 1, 1: 1}, 0, 8192, 1, 4096,
                                               disk_experts=disk)
        eager = reserve("0")
        disk = reserve("1", disk=True)
        self.assertEqual(disk["graphs"][0], 0)
        self.assertGreater(disk["graphs"][1], 0)  # independent draft on the last PP stage
        self.assertGreater(eager["staging"][0], 0)
        self.assertGreater(eager["prefill_persistent"][0], 0)
        self.assertGreater(reserve("1")["graphs"][0], 0)
        a.moe_device = "disk"
        self.assertEqual(reserve("1")["graphs"][0], 0)
        self.assertGreater(reserve("1")["graphs"][1], 0)
        g.disk_prefill["graph_experts"] = True
        disk = reserve("1")
        self.assertTrue(all(n > 0 for n in disk["graphs"].values()))
        self.assertTrue(all(n > 0 for n in disk["host_graphs"].values()))
        self.assertEqual(reserve("0")["host_graphs"], {0: 0, 1: 0})
        a.dspark = 0
        self.assertTrue(all(n > 0 for n in reserve("1")["graphs"].values()))
        g.disk_prefill.clear()
        self.assertEqual(reserve("1")["graphs"], {0: 0, 1: 0})

    def test_v41_native_disk_graph_reserves_ram_and_vram(self):
        metadata = self.dspark_metadata()
        metadata["quantization_config"] = {"quant_method": "fp8", "expert_dtype": "fp4",
                                             "weight_block_size": [32, 32]}
        g = auto.geometry(metadata, "fp4", 0, 5)
        self.assertTrue(g.disk_prefill["graph_experts"])
        self.assertFalse(g.disk_prefill.get("canonical_gguf", False))
        a = args(auto=True, dspark=5, moe_device="disk", moe_device_layers=-1)
        def reserve(graph, mode="pp"):
            with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": graph}, clear=True):
                return auto._v41_runtime_bytes(a, g, mode, {0: 1, 1: 1}, 0, 8192, 1, 1024,
                                               disk_experts=True)
        captured, eager = reserve("1"), reserve("0")
        self.assertTrue(all(n > 0 for n in captured["host_graphs"].values()))
        self.assertTrue(all(captured["graphs"][i] > eager["graphs"][i] for i in (0, 1)))
        self.assertEqual(eager["host_graphs"], {0: 0, 1: 0})
        tp = reserve("1", "tp")
        self.assertTrue(all(n > 0 for n in tp["host_graphs"].values()))
        # Ordinary TP warms one extra decode slot. Routed mailboxes retain
        # one owner per layer; TP does not duplicate the whole host payload.
        self.assertLess(sum(tp["host_graphs"].values()), 2 * sum(captured["host_graphs"].values()))
        self.assertEqual(reserve("0", "tp")["host_graphs"], {0: 0, 1: 0})
        metadata["quantization_config"]["weight_block_size"] = [128, 128]
        self.assertFalse(auto.geometry(metadata, "fp4", 0, 5).disk_prefill.get("graph_experts", False))

    def test_v41_native_moe_staging_is_separate_from_resident_cache(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        g.runtime["expert_records"] = {0: 16 * MiB, 2: 24 * MiB}
        a = args(auto=True, dspark=7, moe_device_layers=-1)
        with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": "1"}, clear=True):
            def reserve(resident):
                return auto._v41_runtime_bytes(a, g, "pp", {0: 1, 1: 1}, resident, 8192, 1, 4096)
            both = reserve(0)
            self.assertEqual(both["staging"][1], both["staging"][0])  # shared group stride
            self.assertEqual(reserve(2)["staging"][0], 0)
            a.moe_cuda_cache = 0
            self.assertEqual(reserve(0)["staging"], {0: 0, 1: 0})
            self.assertGreater(reserve(0)["prefill_persistent"][0], 0)

    def test_v41_gguf_verifier_reserves_both_fixed_capacity_branches(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        a = args(auto=True, dspark=7, moe_device_layers=-1)
        with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": "1"}, clear=True):
            baseline = auto._v41_runtime_bytes(a, g, "pp", {0: 1, 1: 1}, 0, 8192, 1, 1024)
            g.runtime["gguf_layers"] = set(range(g.layers))
            gguf = auto._v41_runtime_bytes(a, g, "pp", {0: 1, 1: 1}, 0, 8192, 1, 1024)
        # Every host layer and every 2..8-row slot owns both 8x16-route
        # workspaces, including the two-row slots which used to undercount.
        minimum_scratch = 128 * (2*g.intermediate + g.hidden) * 2
        for d in [0, 1]:
            self.assertGreaterEqual(gguf['graphs'][d] - baseline['graphs'][d],
                                    2 * 7 * 2 * minimum_scratch)

    def test_v41_draft_upload_ring_is_separate_from_target_group(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        g.runtime['expert_records'] = {0: 8*MiB, 2: 8*MiB, 4: 24*MiB, 5: 24*MiB}
        a = args(auto=True, dspark=7, moe_device_layers=-1)
        with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": "1"}, clear=True):
            b = auto._v41_runtime_bytes(a, g, 'pp', {0:1, 1:1}, 0, 8192, 1, 1024)
        self.assertEqual(b['staging'][1]-b['staging'][0], (16+7*3)*24*MiB + 2*64*1024)

    def test_v41_pure_gpu_verifier_workspace_is_bounded_and_counts_draft(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        g.runtime['expert_records'] = {0: 8*MiB, 2: 8*MiB, 4: 24*MiB, 5: 24*MiB}
        a = args(auto=True, dspark=7, moe_device_layers=-1)
        def reserve(batch):
            return auto._v41_runtime_bytes(a, g, 'pp', {0:1, 1:1}, 0, 8192, batch, 1024)['staging']
        with patch.dict(os.environ, {'FASTLLM_CUDA_GRAPH':'0'}, clear=True):
            hybrid = {b: reserve(b) for b in [1, 4]}
            os.environ['FASTLLM_DSV41_MOE_CACHE_MODE'] = 'gpu'
            extra = {b: {d: reserve(b)[d]-hybrid[b][d] for d in (0,1)} for b in [1,4]}
            self.assertEqual(extra[1], extra[4])
            self.assertGreaterEqual(extra[1][0], 8*g.hidden*2 + 8*g.topk*(g.intermediate*2+g.hidden*4))
            self.assertGreater(extra[1][1], extra[1][0])  # independent draft cache group
            a.moe_cuda_cache = 0
            pure = reserve(1)
            del os.environ['FASTLLM_DSV41_MOE_CACHE_MODE']
            self.assertEqual(pure, reserve(1))

    def test_v41_pp_upload_uses_global_record_and_coexisting_batch_rings(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        g.runtime["expert_records"] = {0: 8*MiB, 2: 24*MiB}
        g.runtime["gguf_layers"] = {0, 2}
        a = args(auto=True, dspark=7, moe_device_layers=-1)
        with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": "1"}, clear=True):
            b = auto._v41_runtime_bytes(a, g, "pp", {0:1, 1:1}, 0, 8192, 1, 1024)
        # Separate one-row, eight-row and full-graph buffers, each with a
        # restore record. Both PP devices use the group's largest record.
        expected = (16 + 8*g.topk + 16 + 3)*24*MiB + 3*64*1024
        self.assertEqual(b["staging"], {0: expected, 1: expected})

    def test_v41_pure_full_graph_has_no_hybrid_upload_ring(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        g.runtime['expert_records'] = {0: 8*MiB, 2: 8*MiB, 4: 24*MiB, 5: 24*MiB}
        a = args(auto=True, dspark=7, moe_device_layers=-1)
        with patch.dict(os.environ, {'FASTLLM_DSV41_MOE_CACHE_MODE':'gpu',
                                     'FASTLLM_CUDA_GRAPH':'0'}, clear=True):
            eager = auto._v41_runtime_bytes(a, g, 'pp', {0:1, 1:1}, 0, 8192, 2, 1024)
            os.environ['FASTLLM_CUDA_GRAPH'] = '1'
            captured = auto._v41_runtime_bytes(a, g, 'pp', {0:1, 1:1}, 0, 8192, 2, 1024)
        # Pure graph replay uses cache records directly. It retains its own
        # arithmetic buffers, but never allocates a CPU-miss upload ring.
        self.assertEqual(captured['staging'], eager['staging'])
        self.assertGreater(captured['graphs'][0], eager['graphs'][0])
        self.assertGreater(captured['graphs'][1], captured['graphs'][0])

    def test_v41_auto_preserves_a_usable_draft_cache_when_shrinking_chunk(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        g.runtime["expert_records"] = {0: 16*MiB, 4: 24*MiB, 5: 24*MiB}
        costs = ([4*GiB]*4 + [GiB]*2, [MiB]*6, 0, 0, MiB, False)
        a = args(auto=True, dspark=7, moe_device_layers=-1, chunked_prefill_size=1024,
                 tokens=8192, max_context_length=8192)
        gpu = {0: dict(total=16*GiB, free=16*GiB)}
        ram = dict(total=128*GiB, available=128*GiB)
        with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": "1"}, clear=True):
            roomy = auto.plan(a, g, costs, "pp", {0:1}, gpu, ram)
            # Leave 128 MiB beyond the fixed runtime costs: old planning
            # rounded this to zero and silently lost the native draft graph.
            gpu[0]["free"] = (roomy["gpu_estimated_bytes"][0] - roomy["moe_cuda_cache"] +
                              128*MiB + gpu[0]["total"] - roomy["gpu_budget_bytes"][0])
            with self.assertRaises(ValueError):
                auto.plan(a, g, costs, "pp", {0:1}, gpu, ram)
            a.chunked_prefill_size = "auto"
            smaller = auto.plan(a, g, costs, "pp", {0:1}, gpu, ram)
        self.assertLess(smaller["chunked_prefill_size"], 1024)
        self.assertGreaterEqual(smaller["moe_cuda_cache"], 16*(24*MiB+256))

    def test_draft_residency_cli_is_opt_in(self):
        parser = make_normal_parser("test")
        self.assertIsNone(parser.parse_args([]).draft_gpu_resident)
        for flag in ("--draft_gpu_resident", "--draft-gpu-resident"):
            for value in (0, 1):
                self.assertEqual(parser.parse_args([flag, str(value)]).draft_gpu_resident, value)

    def draft_residency_fixture(self, **changes):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        g.runtime["expert_records"] = {0:16*MiB, 4:24*MiB, 5:24*MiB}
        a = args(auto=True, dspark=7, moe_device_layers=-1, chunked_prefill_size=1024,
                 tokens=8192, max_context_length=8192, **changes)
        return a, g, ([4*GiB]*4+[GiB]*2, [MiB]*6, 0, 0, MiB, False), \
            {3:dict(total=32*GiB, free=32*GiB), 7:dict(total=32*GiB, free=32*GiB)}, \
            dict(total=128*GiB, available=128*GiB)

    def test_draft_residency_reserves_only_the_final_pp_device(self):
        a, g, costs, gpu, ram = self.draft_residency_fixture(draft_gpu_resident=1)
        plan = auto.plan(a, g, costs, "pp", {3:1, 7:1}, gpu, ram, per_device_cache=True)
        self.assertEqual(plan['draft_gpu_reserved_bytes'], {7:2*GiB+24*MiB})
        for device in gpu:
            self.assertLessEqual(plan['gpu_estimated_bytes'][device], plan['gpu_budget_bytes'][device])
        single = auto.plan(a, g, costs, "pp", {3:1}, gpu, ram)
        self.assertEqual(single['draft_gpu_reserved_bytes'], {3:2*GiB+24*MiB})

    def test_draft_residency_tp_reserves_the_first_rank_without_replication(self):
        a, g, costs, gpu, ram = self.draft_residency_fixture(draft_gpu_resident=1)
        for mapping in ({3:1, 7:1},):
            with self.subTest(mapping=mapping):
                plan = auto.plan(a, g, costs, "tp", mapping, gpu, ram)
                self.assertEqual(plan['draft_gpu_reserved_bytes'], {next(iter(mapping)):2*GiB+24*MiB})
                for device in mapping:
                    self.assertLessEqual(plan['gpu_estimated_bytes'][device], plan['gpu_budget_bytes'][device])
        a.moe_cuda_cache = GiB
        with self.assertRaisesRegex(ValueError, 'draft-gpu-resident 1.*do not fit'):
            auto.plan(a, g, costs, "tp", {3:1, 7:1}, gpu, ram)

    def test_draft_residency_rejects_reverse_tp_without_reordering(self):
        a, g, costs, gpu, ram = self.draft_residency_fixture(draft_gpu_resident=1)
        mapping = {7:1, 3:1}
        with self.assertRaisesRegex(ValueError, 'ascending TP CUDA ordinals'):
            auto.plan(a, g, costs, "tp", mapping, gpu, ram)
        self.assertEqual(list(mapping), [7, 3])
        a.draft_gpu_resident = 0
        self.assertNotIn('draft_gpu_reserved_bytes', auto.plan(a, g, costs, "tp", mapping, gpu, ram))

    def test_draft_residency_reverse_tp_fails_before_weight_loading(self):
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, {}, clear=True):
            Path(path, 'config.json').write_text(json.dumps(self.dspark_metadata()))
            runtime = MagicMock()
            argv = [path, '--dspark', '7', '--device', 'cuda', '--moe_device', 'numa',
                    '--moe_cuda_cache', '8G', '--threads', '1', '--tokens', '8192',
                    '--draft-gpu-resident', '1', '--tp', 'cuda:7,3']
            with patch.dict(sys.modules, {'ftllm':types.SimpleNamespace(llm=runtime)}), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'ascending TP CUDA ordinals'):
                    make_normal_llm_model(make_normal_parser('test').parse_args(argv))
            runtime.model.assert_not_called()

    def test_draft_residency_tp_defaults_keep_the_existing_plan(self):
        a, g, costs, gpu, ram = self.draft_residency_fixture()
        baseline = auto.plan(a, g, costs, "tp", {3:1, 7:1}, gpu, ram)
        a.draft_gpu_resident = 0
        self.assertEqual(auto.plan(a, g, costs, "tp", {3:1, 7:1}, gpu, ram), baseline)

    def test_draft_residency_insufficient_explicit_cache_fails_without_changing_defaults(self):
        a, g, costs, gpu, ram = self.draft_residency_fixture(moe_cuda_cache=GiB)
        baseline = auto.plan(a, g, costs, "pp", {3:1, 7:1}, gpu, ram)
        a.draft_gpu_resident = 0
        self.assertEqual(auto.plan(a, g, costs, "pp", {3:1, 7:1}, gpu, ram), baseline)
        a.draft_gpu_resident = 1
        with self.assertRaisesRegex(ValueError, 'draft-gpu-resident 1.*do not fit'):
            auto.plan(a, g, costs, "pp", {3:1, 7:1}, gpu, ram)
        self.assertEqual(a.moe_cuda_cache, GiB)

    def test_draft_residency_rejects_disk_experts_and_inactive_draft(self):
        a, g, costs, gpu, ram = self.draft_residency_fixture(draft_gpu_resident=1)
        a.moe_device = 'disk'
        with self.assertRaisesRegex(ValueError, 'disk expert caches'):
            auto.plan(a, g, costs, "pp", {3:1, 7:1}, gpu, ram)
        a.moe_device = 'numa'
        g.dspark_block_size = 0
        with self.assertRaisesRegex(ValueError, 'DSpark'):
            auto.plan(a, g, costs, "pp", {3:1, 7:1}, gpu, ram)

    def test_draft_residency_does_not_cache_already_resident_experts_twice(self):
        a, g, costs, gpu, ram = self.draft_residency_fixture(draft_gpu_resident=1, moe_cuda_cache=0)
        a.moe_device_layers = 0
        plan = auto.plan(a, g, costs, "pp", {3:1, 7:1}, gpu, ram, allow_full_gpu=True)
        self.assertEqual(plan['draft_gpu_reserved_bytes'], {})
        self.assertEqual(plan['moe_cuda_cache'], 0)

    def test_draft_residency_runtime_switch_does_not_leak_between_models(self):
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, {}, clear=True):
            Path(path, 'config.json').write_text(json.dumps(self.dspark_metadata()))
            runtime = MagicMock()
            runtime.model.side_effect = RuntimeError('test load boundary')
            for value, tp in ((1, ''), (1, 'cuda:3,7'), (0, ''), (None, '')):
                argv = [path, '--dspark', '7', '--device', 'cuda', '--moe_device', 'numa',
                        '--moe_cuda_cache', '8G', '--threads', '1', '--tokens', '8192']
                if value is not None:
                    argv += ['--draft-gpu-resident', str(value)]
                if tp:
                    argv += ['--tp', tp]
                with patch.dict(sys.modules, {'ftllm':types.SimpleNamespace(llm=runtime)}), redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, 'test load boundary'):
                        make_normal_llm_model(make_normal_parser('test').parse_args(argv))
                self.assertEqual(os.environ.get('FASTLLM_DSPARK_GPU_RESIDENT'),
                                 None if value is None else str(value))

    def test_v41_capture_disabled_keeps_persistent_prefill_reserve(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        g.runtime["expert_records"] = {i: 16 * MiB for i in range(g.layers)}
        a = args(auto=True, dspark=7, moe_device_layers=-1)
        def reserve(env):
            with patch.dict(os.environ, env, clear=True):
                return auto._v41_runtime_bytes(a, g, "pp", {0: 1, 1: 1}, 0, 8192, 1, 4096)
        eager = reserve({"FASTLLM_CUDA_GRAPH": "0"})
        self.assertGreater(eager["prefill_persistent"][0], 0)
        for flag in ("FASTLLM_DSV41_REFERENCE_MATH", "FASTLLM_DSV41_DUMP_DIR"):
            with self.subTest(flag=flag):
                self.assertEqual(reserve({"FASTLLM_CUDA_GRAPH": "1", flag: "1"}), eager)
        self.assertEqual(reserve({"FASTLLM_DSV41_REFERENCE_MATH": "0"}), reserve({}))

    def test_serial_graph_caches_scale_with_batch_not_shape_history(self):
        # Different request counts/draft lengths must not reserve all possible
        # shapes simultaneously. Include odd counts beyond the prior C8 tests.
        for drafts in (1, 3, 5, 7):
            g = auto.geometry(self.dspark_metadata(), "fp4", 0, drafts)
            g.runtime["vocab"] = 129280
            a = args(auto=True, dspark=drafts, moe_device_layers=-1)
            with patch.dict(os.environ, {}, clear=True):
                reserves = {n: auto._v41_runtime_bytes(a, g, "pp", {0:1}, 0, 8192, n, 4096)
                            for n in (1, 3, 8, 9, 32, 64, 65)}
            for small, large in ((1, 3), (8, 9), (8, 64), (32, 65)):
                with self.subTest(drafts=drafts, small=small, large=large):
                    self.assertGreater(reserves[large]["graphs"][0], reserves[small]["graphs"][0])
                    self.assertLess(reserves[large]["graphs"][0],
                                    reserves[small]["graphs"][0] * (large / small + 1))
                    self.assertEqual(reserves[large]["prefill_persistent"],
                                     reserves[small]["prefill_persistent"])
            # Private conditional q survives draft-slot reuse until verification.
            self.assertGreater(reserves[64]["graphs"][0], 64 * g.dspark_block_size * g.runtime["vocab"] * 4)
            with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH":"0"}, clear=True):
                eager = auto._v41_runtime_bytes(a, g, "pp", {0:1}, 0, 8192, 64, 4096)
                self.assertEqual(eager["graphs"][0], 0)

    def test_v41_verifier_storage_survives_capture_disable(self):
        # Persistent rejection plans are also used by eager verification.
        # Turning capture off must free graph reserve, not omit these buffers.
        for drafts in (1, 5, 17):
            g = auto.geometry(self.dspark_metadata(), "fp4", 0, drafts)
            g.runtime["vocab"] = 129280
            a = args(auto=True, dspark=drafts, moe_device_layers=-1)
            for batch in (1, 3, 9):
                with self.subTest(drafts=drafts, batch=batch):
                    reserves = []
                    for graph in ("0", "1"):
                        with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": graph}, clear=True):
                            reserves.append(auto._v41_runtime_bytes(
                                a, g, "pp", {3: 1, 7: 1}, 0, 8192, batch, 4096))
                    eager, captured = reserves
                    self.assertEqual(eager["graphs"], {3: 0, 7: 0})
                    self.assertEqual(eager["sampling"], captured["sampling"])
                    self.assertEqual(eager["sampling"][3], 0)
                    # Bounded regular/drain shape cache, two buffers per working set.
                    self.assertGreaterEqual(eager["sampling"][7],
                                            8 * batch * (drafts + 1) * 129280 * 4)

    def test_v41_new_runtime_reserve_reduces_cache_without_changing_context(self):
        g = auto.geometry(self.dspark_metadata(), "fp4", 0, 7)
        costs = ([4 * GiB] * len(g.kv), [MiB] * len(g.kv), 0, 0, MiB, False)
        gpu = {0: dict(total=16 * GiB, free=16 * GiB, capability=120)}
        ram = dict(total=128 * GiB, available=128 * GiB)
        a = args(auto=True, dspark=7, moe_device_layers=-1, chunked_prefill_size=4096,
                 tokens=8192, max_context_length=8192)
        with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": "0"}, clear=True):
            eager = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
        with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": "1"}, clear=True):
            graph = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
        self.assertLess(graph["moe_cuda_cache"], eager["moe_cuda_cache"])
        self.assertEqual((graph["context_tokens"], graph["chunked_prefill_size"]), (8192, 4096))
        self.assertIsNone(graph["auto_gpu_memory_limit"])
        self.assertLessEqual(graph["gpu_estimated_bytes"][0], graph["gpu_budget_bytes"][0])

    def test_v41_gguf_prefill_transport_does_not_consume_decode_cache_budget(self):
        g = auto.geometry(self.dspark_metadata(), "float16", 0)
        a = args(tokens=4096, max_context_length=4096, moe_device_layers=-1)
        costs = ([4*GiB]*g.layers, [MiB]*g.layers, 0, 0, MiB, False)
        gpu = {0: dict(total=16*GiB, free=16*GiB)}
        ram = dict(total=64*GiB, available=64*GiB)
        native = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
        g.gguf_expert_bytes = {1: 13*MiB+1}
        packed = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
        extra = 96*(13*MiB+256)+272*MiB
        self.assertEqual(packed["expert_transport_bytes_per_device"], extra)
        self.assertEqual(packed["workspace_bytes_per_device"]-native["workspace_bytes_per_device"], extra)
        self.assertGreaterEqual(native["moe_cuda_cache"]-packed["moe_cuda_cache"], extra-MiB)
        self.assertEqual(packed["host_estimated_bytes"], native["host_estimated_bytes"])
        # Resident-only layers need no host transfer ring.
        a.moe_device_layers = 0
        resident = auto.plan(a, g, costs, "pp", {0: 1},
                             {0: dict(total=32*GiB, free=32*GiB)}, ram, allow_full_gpu=True)
        self.assertEqual(resident["expert_transport_bytes_per_device"], 0)

    def test_v41_transport_only_charges_stages_with_host_experts(self):
        g = auto.geometry(self.dspark_metadata(), "float16", 0)
        a = args(tokens=4096, max_context_length=4096, moe_device_layers=2, moe_cuda_cache=0)
        costs = ([GiB] * 4, [MiB] * 4, 0, 0, MiB, False)
        gpu = {d: dict(total=16 * GiB, free=16 * GiB) for d in (0, 1)}
        ram = dict(total=64 * GiB, available=64 * GiB)
        native = auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram)
        g.gguf_expert_bytes = {2: 13 * MiB}
        packed = auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram)
        self.assertEqual(packed["gpu_estimated_bytes"][0], native["gpu_estimated_bytes"][0])
        self.assertEqual(packed["gpu_estimated_bytes"][1] - native["gpu_estimated_bytes"][1],
                         96 * 13 * MiB + 272 * MiB)

    def test_v41_dspark_transport_covers_gpu_only_helper_stages(self):
        g = auto.geometry(self.dspark_metadata(), "float16", 0)
        a = args(tokens=4096, max_context_length=4096, moe_device_layers=2,
                 moe_cuda_cache=0, dspark=5)
        costs = ([GiB] * 4, [MiB] * 4, 0, 0, MiB, False)
        gpu = {d: dict(total=16 * GiB, free=16 * GiB) for d in (0, 1)}
        ram = dict(total=64 * GiB, available=64 * GiB)
        native = auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram)
        g.gguf_expert_bytes = {2: 13 * MiB}
        packed = auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram)
        for device in (0, 1):
            self.assertEqual(packed["gpu_estimated_bytes"][device] - native["gpu_estimated_bytes"][device],
                             96 * 13 * MiB + 272 * MiB)
        # A helper's staging budget cannot be spent again on resident weights/cache.
        gpu[0]["free"] = packed["gpu_estimated_bytes"][0] - 1
        with self.assertRaises(ValueError):
            auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram)

    def test_v41_resident_gguf_prefill_uses_phase_workspace(self):
        metadata = self.dspark_metadata()
        metadata['quantization_config'] = dict(quant_method='fp8', expert_dtype='fp4',
                                                weight_block_size=[32, 32])
        g = auto.geometry(metadata, 'fp4', 0)
        a = args(fast_prefill=True, atype='bfloat16')
        g.gguf_expert_bytes = {i: MiB for i in range(g.layers)}
        with patch.dict(os.environ, {}, clear=True):
            host = auto._workspace_bytes(a, g, 4096, 1048576, 'pp', 0)
            resident = auto._workspace_bytes(a, g, 4096, 1048576, 'pp', 2)
            generic = auto._workspace_bytes(a, g, 4096, 1048576, 'tp', 2)
            self.assertGreater(resident, host)  # resident route/MMQ buffers stay live
            self.assertLess(resident, generic)
            del g.gguf_expert_bytes[1]
            self.assertEqual(auto._workspace_bytes(a, g, 4096, 1048576, 'pp', 2), generic)

    def test_canonical_v41_gguf_phase_budget_keeps_persistent_mmq_scratch(self):
        md = self.dspark_metadata()
        md['gguf_architecture'] = 'deepseek41'
        g = auto.geometry(md, 'fp4', 0)
        tensors = [auto.Tensor(f'blk.{i}.ffn_gate_exps.weight', (g.hidden, g.intermediate, g.experts),
                               10 * MiB * g.experts, 'gguf:16') for i in range(g.layers)]
        auto.weight_costs(tensors, g, args())
        self.assertTrue(g.disk_prefill['streamed_mmq'])
        unsupported = copy.copy(tensors)
        unsupported[0] = auto.Tensor(tensors[0].name, tensors[0].shape, tensors[0].bytes, 'gguf:14')
        auto.weight_costs(unsupported, g, args())
        self.assertFalse(g.disk_prefill['streamed_mmq'])
        auto.weight_costs(tensors, g, args())
        g.gguf_expert_bytes = {i: 10 * MiB for i in range(g.layers)}
        a = args(fast_prefill=True, atype='bfloat16')
        with patch.dict(os.environ, {}, clear=True):
            phased = auto._workspace_bytes(a, g, 4096, 1048576, 'pp', 0)
            generic = auto._workspace_bytes(a, g, 4096, 1048576, 'tp', 0)
            self.assertLess(phased, generic)
            # Even maximally skewed routing must fit, with all BF16 partials.
            capacity = 4096
            grouped = capacity * ((max(g.hidden, g.intermediate) + 255) // 256 * 288 +
                                   max(g.hidden, 2 * g.intermediate) * 4)
            partials = 4096 * g.topk * g.hidden * 2
            self.assertGreater(phased, grouped + partials + 256 * MiB)
            # Outer chunks can exceed both the old row and resident route/grid
            # limits. Persistent inputs/partials grow; projection scratch does not.
            for rows in (8192, 16384, 32768, 65537):
                self.assertTrue(auto._v41_streamed_mmq(g, rows, 32))
                phased_large = auto._workspace_bytes(a, g, rows, 1048576, 'pp', 0)
                self.assertLess(phased_large, auto._workspace_bytes(a, g, rows, 1048576, 'tp', 0))
                self.assertGreaterEqual(phased_large,
                    rows * g.topk * g.hidden * 2 + grouped + rows * g.hidden * 296 // 256)
            maximum = ((1 << 31) - 1 - 255) // g.hidden
            self.assertTrue(auto._v41_streamed_mmq(g, maximum, g.topk))
            self.assertFalse(auto._v41_streamed_mmq(g, maximum + 1, g.topk))
            for field, value in [('hidden', 513), ('intermediate', 257), ('experts', 1025)]:
                bad = copy.copy(g); setattr(bad, field, value)
                self.assertFalse(auto._v41_streamed_mmq(bad, 8192, g.topk))
            self.assertFalse(auto._v41_streamed_mmq(g, 8192, 33))
            self.assertEqual(auto._workspace_bytes(a, g, 4096, 1048576, 'pp', 0, gguf_mmq=False), generic)
            g.disk_prefill['streamed_mmq'] = False
            self.assertEqual(auto._workspace_bytes(a, g, 4096, 1048576, 'pp', 0), generic)
            g.disk_prefill['streamed_mmq'] = True
            for field, value in [('fast_prefill', False), ('atype', 'float32')]:
                previous = getattr(a, field); setattr(a, field, value)
                self.assertEqual(auto._workspace_bytes(a, g, 4096, 1048576, 'pp', 0), generic)
                setattr(a, field, previous)
        a = args(fast_prefill=True, tokens=4096, max_context_length=4096, moe_device_layers=-1,
                 chunked_prefill_size=4096)
        costs = ([4*GiB]*g.layers, [MiB]*g.layers, 0, 0, MiB, False)
        result = auto.plan(a, g, costs, 'pp', {0: 1},
                           {0: dict(total=16*GiB, free=16*GiB, capability=75)}, dict(total=64*GiB, available=64*GiB))
        self.assertEqual(result['expert_transport_bytes_per_device'], 49 * 10 * MiB + 272 * MiB)
        disk_args = copy.copy(a)
        disk_args.moe_device, disk_args.moe_cpu_cache = 'disk', 0
        disk = auto.plan(disk_args, g, costs, 'pp', {0: 1},
                         {0: dict(total=16*GiB, free=16*GiB, capability=75)},
                         dict(total=64*GiB, available=64*GiB))
        self.assertEqual(disk['expert_transport_bytes_per_device'], 25 * 10 * MiB + 16 * MiB)
        self.assertLess(disk['workspace_bytes_per_device'], result['workspace_bytes_per_device'])
        # Both backends bound route skew independently of the outer chunk.
        unsliced = auto._workspace_bytes(a, g, 4096, 1048576, 'pp', 0)
        sliced = auto._workspace_bytes(disk_args, g, 4096, 1048576, 'pp', 0)
        capacity = 4096
        row_bytes = ((max(g.hidden, g.intermediate) + 255) // 256 * 288 +
                     max(g.hidden, 2 * g.intermediate) * 4)
        self.assertEqual(unsliced - sliced, (capacity - min(capacity, 2048)) * row_bytes)
        self.assertGreaterEqual(disk['host_estimated_bytes'], 24 * (10 * MiB + 24 * 1024))
        # Phase release and bounded disk MMQ do not depend on approximate tail replay.
        disk_args.fast_prefill = False
        self.assertEqual(auto._workspace_bytes(disk_args, g, 4096, 1048576, 'pp', 0), sliced)
        disk_args.fast_prefill = True

        for override in ({'FT_GPU_PREFILL': 'off'},
                         {'FASTLLM_DISK_MOE_GPU_PREFILL_MIN_TOKENS': '4097'},
                         {'FASTLLM_DISK_MOE_GPU_PREFILL_MIN_TOKENS': '  +4097tail'}):
            with self.subTest(override=override), patch.dict(os.environ, override):
                self.assertEqual(auto._workspace_bytes(disk_args, g, 4096, 1048576, 'pp', 0),
                                 auto._workspace_bytes(disk_args, g, 4096, 1048576, 'tp', 0))
        pair = auto.plan(a, g, costs, 'pp', {0: 1, 1: 1},
                         {d: dict(total=16*GiB, free=16*GiB, capability=75) for d in (0,1)},
                         dict(total=64*GiB, available=64*GiB))
        self.assertEqual(pair['expert_transport_bytes_per_device'],
                         49 * 10 * MiB + 272 * MiB)
        fallback = auto.plan(a, g, costs, 'pp', {0: 1},
                            {0: dict(total=16*GiB, free=16*GiB, capability=60)},
                            dict(total=64*GiB, available=64*GiB))
        self.assertEqual(fallback['expert_transport_bytes_per_device'], 97 * 10 * MiB + 272 * MiB)
        self.assertGreater(fallback['workspace_bytes_per_device'], result['workspace_bytes_per_device'])

    def test_canonical_v41_auto_chunk_stays_in_streamed_mmq(self):
        md = self.dspark_metadata()
        md['gguf_architecture'] = 'deepseek41'
        g = auto.geometry(md, 'fp4', 0)
        g.disk_prefill['streamed_mmq'] = True
        a = args(fast_prefill=True, tokens=1048576, max_context_length=1048576,
                 moe_device_layers=-1, chunked_prefill_size='auto', moe_cuda_cache=0)
        costs = ([GiB]*g.layers, [MiB]*g.layers, 0, 0, MiB, False)
        gpu = {0: dict(total=64*GiB, free=64*GiB, capability=75)}
        ram = dict(total=128*GiB, available=128*GiB)
        def chunk():
            return auto.plan(a, g, costs, 'pp', {0: 1}, gpu, ram)['chunked_prefill_size']
        self.assertEqual(chunk(), 8192)
        a.chunked_prefill_size = 8192
        self.assertEqual(chunk(), 8192)
        a.chunked_prefill_size = 'auto'
        gpu[0]['capability'] = 60
        self.assertEqual(chunk(), 8192)
        gpu[0]['capability'] = 75
        g.disk_prefill['streamed_mmq'] = False
        self.assertEqual(chunk(), 8192)
        g.disk_prefill['streamed_mmq'] = True
        a.moe_device = 'disk'
        self.assertEqual(chunk(), 8192)
        with patch.dict(os.environ, {'FT_GPU_PREFILL': '0'}):
            self.assertEqual(chunk(), 8192)

    def test_v41_host_staging_is_reused_only_with_early_cuda_placement(self):
        g = auto.geometry(self.dspark_metadata(), 'float16', 0)
        a = args(tokens=4096, max_context_length=4096, moe_device_layers=2,
                 moe_cuda_cache=0, fast_prefill=False)
        costs = ([GiB] * 4, [MiB] * 4, 0, 0, MiB, False)
        gpu = {0: dict(total=16 * GiB, free=16 * GiB)}
        ram = dict(total=64 * GiB, available=64 * GiB)
        with patch.dict(os.environ, {}, clear=True):
            native = auto.plan(a, g, costs, 'pp', {0: 1}, gpu, ram)
            for flag, value in [('FASTLLM_DSV41_REFERENCE_MATH', '1'),
                                ('FASTLLM_DSV41_DUMP_DIR', '/tmp/v41-dump')]:
                with patch.dict(os.environ, {flag: value}):
                    debug = auto.plan(a, g, costs, 'pp', {0: 1}, gpu, ram)
                self.assertEqual(debug['host_estimated_bytes'] - native['host_estimated_bytes'],
                                 native['workspace_bytes_per_device'])

    def test_v41_without_slabs_accounts_for_resident_allocation_pages(self):
        g = auto.geometry(self.dspark_metadata(), 'float16', 0)
        g.gguf_expert_bytes = {0: 4 * MiB, 1: 4 * MiB}
        a = args(tokens=4096, max_context_length=4096, moe_device_layers=2,
                 moe_cuda_cache=0, cuda_slab=64)
        costs = ([GiB] * 4, [MiB] * 4, 0, 0, MiB, False)
        gpu = {0: dict(total=4 * GiB, free=4 * GiB)}
        ram = dict(total=64 * GiB, available=64 * GiB)
        self.assertEqual(auto.plan(a, g, costs, 'pp', {0: 1}, gpu, ram)['resident_layers'], 2)
        a.cuda_slab = 0
        with self.assertRaises(ValueError):
            auto.plan(a, g, costs, 'pp', {0: 1}, gpu, ram)

    def test_v41_later_index_sources_share_persistent_keys(self):
        md = self.dspark_metadata()
        md["index_source_layer_ids"] = [0, 1, 2, 3]
        g = auto.geometry(md, "float16", 0)
        self.assertEqual(g.kv, [1280, 0, 640, 0])
        self.assertEqual(g.kv_reallocation, [1024, 0, 512, 0])
        self.assertEqual(sum(g.kv_padding), 2 * 256 * 1280)

    def test_v41_native_kv_layout_and_1m_capacity_budget(self):
        md = self.dspark_metadata()
        md.update(num_hidden_layers=40, compress_ratios=[2] * 20 + [1] * 20,
                  kv_source_layer_ids=[2, 8, 14, 20],
                  index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36])
        for dtype, per_token, window_row in [('float16', 3200, 1024),
                                            ('float32', 3200, 1024),
                                            ('fp8_e4m3', 1650, 528),
                                            ('fp4', 890, 528),
                                            ('fp4_e2m1', 890, 528)]:
            with self.subTest(dtype=dtype):
                g = auto.geometry(md, dtype, 0)
                self.assertEqual(sum(g.kv), per_token)
                self.assertEqual(sum(g.state), 40 * 128 * window_row)
        g = auto.geometry(md, 'fp4', 0)
        a = args(tokens=1048576, max_context_length=1048576, moe_device='disk',
                 moe_device_layers=-1, moe_cuda_cache=0, moe_cpu_cache=0)
        p = auto.plan(a, g, ([GiB] * 40, [MiB] * 40, 0, 0, GiB, False),
                      'pp', {0: 1}, {0: dict(total=32 * GiB, free=32 * GiB)},
                      dict(total=64 * GiB, available=64 * GiB))
        self.assertEqual(p['kv_logical_bytes_per_device'][0], 890 * 1048576)
        self.assertEqual(p['kv_capacity_bytes_per_device'][0], 890 * 1048576 * 3 // 2 + 4 * 256 * 356)
        self.assertEqual(p['kv_reallocation_bytes_per_device'][0], 288 * 1048576)
        self.assertLess(p['kv_capacity_bytes_per_device'][0] + p['kv_reallocation_bytes_per_device'][0], 1.6 * GiB)

    def test_v41_score_budget_honors_native_chunk_overrides(self):
        g = auto.geometry(self.dspark_metadata(), "float16", 0)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(auto._score_workspace(g, 4096, 1048576), 128 * MiB)
            with patch.dict(os.environ, {"FASTLLM_DSV41_INDEX_CHUNK": "64"}):
                self.assertEqual(auto._score_workspace(g, 4096, 1048576), 384 * MiB)
            with patch.dict(os.environ, {"FASTLLM_DSV41_INDEX_SCORE_MB": "32"}):
                self.assertEqual(auto._score_workspace(g, 4096, 1048576), 32 * MiB)
            # Even a tiny byte budget must fit a full score row.
            with patch.dict(os.environ, {"FASTLLM_DSV41_INDEX_SCORE_MB": "1"}):
                self.assertEqual(auto._score_workspace(g, 4096, 1048576), 6 * MiB)

    def test_v41_weight_budget_matches_native_precision_exceptions(self):
        g = auto.geometry(self.dspark_metadata(), "float16", 0)
        tensors = [auto.Tensor("layers.0.ffn.experts.0.w1.weight", (8, 8), 64, "F8_E4M3")]
        for name in ("layers.0.attn.wq_b", "layers.0.attn.wo_a", "layers.0.engram.wkv"):
            tensors += [auto.Tensor(name + ".weight", (64, 32), 2048, "F8_E4M3"),
                        auto.Tensor(name + ".scale", (2, 1), 2, "F8_E8M0")]
        tensors += [auto.Tensor("head.weight", (64, 32), 4096, "BF16"),
                    auto.Tensor("layers.0.ffn.gate.weight", (8, 32), 512, "BF16")]
        with patch.dict(os.environ, {}, clear=True):
            sizes = auto._deepseek_v41_weight_sizes(tensors, args())
            self.assertEqual(sizes["layers.0.attn.wq_b.weight"], 2056)
            self.assertEqual(sizes["layers.0.attn.wq_b.scale"], 0)
            self.assertNotIn("layers.0.attn.wo_a.weight", sizes)
            self.assertEqual(sizes["head.weight"], 8192)
            self.assertEqual(sizes["layers.0.ffn.gate.weight"], 1024)
            self.assertEqual(sizes["layers.0.engram.wkv.weight"], 2056)
            with patch.dict(os.environ, {"FASTLLM_DSV41_ENGRAM_WKV_FP8": "0"}):
                self.assertNotIn("layers.0.engram.wkv.weight",
                                 auto._deepseek_v41_weight_sizes(tensors, args()))
            for dtype in ("float16", "bfloat16", "float32"):
                self.assertNotIn("layers.0.attn.wq_b.weight",
                                 auto._deepseek_v41_weight_sizes(tensors, args(dtype=dtype)))
            # Missing scales must retain the existing conversion allowance.
            no_scale = [t for t in tensors if not t.name.endswith(".scale")]
            self.assertNotIn("layers.0.attn.wq_b.weight",
                             auto._deepseek_v41_weight_sizes(no_scale, args()))
            self.assertGreater(auto.weight_costs(no_scale, g, args())[1][0],
                               auto.weight_costs(tensors, g, args())[1][0])

    def test_v41_auto_shrinks_chunk_and_reserves_kv_expansion_at_1m(self):
        g = auto.geometry(self.dspark_metadata(), "float16", 0)
        costs = ([GiB] * 4, [MiB] * 4, 0, 0, GiB, False)
        ram = dict(total=64 * GiB, available=64 * GiB)
        a = args(tokens=1048576, max_context_length=1048576, moe_cuda_cache=0,
                 moe_device_layers=-1, chunked_prefill_size=256)
        with patch.dict(os.environ, {}, clear=True):
            p = auto.plan(a, g, costs, "pp", {0: 1},
                          {0: dict(total=32 * GiB, free=32 * GiB)}, ram)
            reserve = (p["gpu_estimated_bytes"][0] - p["workspace_bytes_per_device"] -
                       512 * MiB - sum(costs[1]) - sum(g.state))
            self.assertGreaterEqual(reserve, 1.5 * a.tokens * sum(g.kv) +
                                    a.tokens * max(g.kv_reallocation))
            # Fit the smallest candidate, with no room for a larger one.
            gpu = {0: dict(total=32 * GiB, free=p["gpu_estimated_bytes"][0] + 1)}
            a.gpu_mem_ratio = 1
            a.chunked_prefill_size = "auto"
            fit = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
            self.assertEqual((fit["context_tokens"], fit["chunked_prefill_size"]),
                             (1048576, 256))
            a.chunked_prefill_size = 512
            with self.assertRaises(ValueError):
                auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)

    def test_v41_disk_workspace_reuse_has_guarded_scope_and_full_context_scores(self):
        md = self.dspark_metadata()
        md["quantization_config"] = {"quant_method": "fp8", "expert_dtype": "fp4",
                                     "weight_block_size": [32, 32]}
        g = auto.geometry(md, "float16", 0, 7)
        a = args(moe_device="disk", fast_prefill=True)
        with patch.dict(os.environ, {}, clear=True):
            bounded = auto._workspace_bytes(a, g, 2048, 1048576, "pp", 0)
            old = auto._workspace_bytes(a, g, 2048, 1048576, "tp", 0)
            self.assertLess(bounded, old)
            numa = copy.copy(a)
            numa.moe_device = "numa"
            self.assertEqual(auto._workspace_bytes(numa, g, 2048, 1048576, "pp", 0), bounded)
            self.assertGreater(bounded, auto._workspace_bytes(a, g, 256, 1048576, "pp", 0))
            concurrent = copy.copy(a)
            concurrent.max_batch = 4
            self.assertEqual(auto._workspace_bytes(concurrent, g, 2048, 1048576, "pp", 0), bounded)
            self.assertEqual(auto._workspace_bytes(concurrent, g, 2048, 1048576, "pp", 0,
                                                   prefill=False), old)
            for changes in (dict(dtype="float32"), dict(atype="float32"), dict(fast_prefill=False)):
                other = copy.copy(a)
                vars(other).update(changes)
                self.assertEqual(auto._workspace_bytes(other, g, 2048, 1048576, "pp", 0), old)
            self.assertEqual(auto._workspace_bytes(a, g, 2048, 1048576, "pp", 1), old)
            with patch.dict(os.environ, {"FASTLLM_DSV41_DUMP_DIR": "/tmp/dump"}):
                self.assertEqual(auto._workspace_bytes(a, g, 2048, 1048576, "pp", 0), old)
            with patch.dict(os.environ, {"FASTLLM_DSV41_REFERENCE_MATH": "false"}):
                # Native V41EnvFlag treats every non-empty value except "0" as enabled.
                self.assertEqual(auto._workspace_bytes(a, g, 2048, 1048576, "pp", 0), old)
            with patch.dict(os.environ, {"FASTLLM_DSV41_INDEX_SCORE_MB": "1024"}):
                self.assertGreater(auto._workspace_bytes(a, g, 2048, 1048576, "pp", 0), bounded)

    def test_v41_concurrent_decode_keeps_single_prefill_and_full_kv_budget(self):
        md = self.dspark_metadata()
        md['gguf_architecture'] = 'deepseek41'
        g = auto.geometry(md, 'fp4', 0)
        g.disk_prefill['streamed_mmq'] = True
        g.gguf_expert_bytes = {i: MiB for i in range(g.layers)}
        costs = ([GiB] * g.layers, [MiB] * g.layers, 0, 0, GiB, False)
        gpu = {0: dict(total=64 * GiB, free=64 * GiB)}
        ram = dict(total=128 * GiB, available=128 * GiB)
        plans = []
        with patch.dict(os.environ, {}, clear=True):
            for batch in (1, 2, 4):
                a = args(fast_prefill=True, tokens=batch * 1048576, max_context_length=1048576,
                         max_batch=batch, chunked_prefill_size=4096, moe_device_layers=0)
                p = auto.plan(a, g, costs, 'pp', {0: 1}, gpu, ram, allow_full_gpu=True)
                plans.append(p)
                self.assertEqual((p['max_batch'], p['context_tokens'], p['total_tokens']),
                                 (batch, 1048576, batch * 1048576))
                self.assertEqual(p['kv_logical_bytes_per_device'][0], batch * 1048576 * sum(g.kv))
                self.assertEqual(p['resident_layers'], g.layers)
            self.assertEqual(len({p['workspace_bytes_per_device'] for p in plans}), 1)
            self.assertGreater(plans[-1]['gpu_estimated_bytes'][0], plans[0]['gpu_estimated_bytes'][0])
            self.assertGreater(plans[-1]['kv_capacity_bytes_per_device'][0], plans[0]['kv_capacity_bytes_per_device'][0])

    def test_v41_large_verify_batch_cannot_reuse_prefill_phase_budget(self):
        md = self.dspark_metadata()
        md['quantization_config'] = dict(quant_method='fp8', expert_dtype='fp4', weight_block_size=[32, 32])
        g = auto.geometry(md, 'fp4', 0, 7)
        g.gguf_expert_bytes = {i: MiB for i in range(len(g.kv))}
        costs = ([GiB] * len(g.kv), [MiB] * len(g.kv), 0, 0, GiB, False)
        a = args(fast_prefill=True, tokens=1048576, max_context_length=4096,
                 max_batch=256, dspark=7, chunked_prefill_size=512, moe_device_layers=0)
        gpu = {0: dict(total=64 * GiB, free=64 * GiB)}
        ram = dict(total=128 * GiB, available=128 * GiB)
        with patch.dict(os.environ, {}, clear=True):
            fast = auto.plan(a, g, costs, 'pp', {0: 1}, gpu, ram, allow_full_gpu=True)
            a.fast_prefill = False
            plain = auto.plan(a, g, costs, 'pp', {0: 1}, gpu, ram, allow_full_gpu=True)
            self.assertEqual(fast['workspace_bytes_per_device'], plain['workspace_bytes_per_device'])
            self.assertGreater(fast['workspace_bytes_per_device'], GiB)

    def test_v41_reused_workspace_preserves_chunk_boundary_and_kv_reserve(self):
        md = self.dspark_metadata()
        md["quantization_config"] = {"quant_method": "fp8", "expert_dtype": "fp4",
                                     "weight_block_size": [32, 32]}
        g = auto.geometry(md, "float16", 0)
        a = args(moe_device="disk", fast_prefill=True, tokens=1048576,
                 max_context_length=1048576, moe_device_layers=-1, moe_cpu_cache=0,
                 moe_cuda_cache=0, chunked_prefill_size=2048, gpu_mem_ratio=1)
        costs = ([GiB] * 4, [MiB] * 4, 0, 0, GiB, False)
        ram = dict(total=64 * GiB, available=64 * GiB)
        with patch.dict(os.environ, {}, clear=True):
            p = auto.plan(a, g, costs, "pp", {0: 1}, {0: dict(total=32 * GiB, free=32 * GiB)}, ram)
            gpu = {0: dict(total=32 * GiB, free=p["gpu_estimated_bytes"][0])}
            a.chunked_prefill_size = "auto"
            fit = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
            self.assertEqual((fit["context_tokens"], fit["chunked_prefill_size"]), (1048576, 2048))
            gpu[0]["free"] -= 1
            smaller = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
            self.assertEqual(smaller["chunked_prefill_size"], 1024)
            a.chunked_prefill_size = 2048
            with self.assertRaises(ValueError):
                auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)

    def test_v41_disk_8192_candidate_respects_capacity_context_and_explicit_chunk(self):
        md = self.dspark_metadata()
        md["quantization_config"] = {"quant_method": "fp8", "expert_dtype": "fp4",
                                     "weight_block_size": [32, 32]}
        g = auto.geometry(md, "fp4", 0)
        a = args(moe_device="disk", fast_prefill=True, tokens=1048576,
                 max_context_length=1048576, moe_device_layers=-1, moe_cpu_cache=0,
                 moe_cuda_cache=0, chunked_prefill_size=8192, gpu_mem_ratio=1)
        costs = ([GiB] * 4, [MiB] * 4, 0, 0, GiB, False)
        ram = dict(total=64 * GiB, available=64 * GiB)
        roomy = {0: dict(total=32 * GiB, free=32 * GiB)}
        with patch.dict(os.environ, {}, clear=True):
            def plan(gpu):
                return auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
            explicit = plan(roomy)
            gpu = {0: dict(total=32 * GiB, free=explicit["gpu_estimated_bytes"][0])}
            a.chunked_prefill_size = "auto"
            fit = plan(gpu)
            self.assertEqual((fit["context_tokens"], fit["chunked_prefill_size"]), (1048576, 8192))
            gpu[0]["free"] -= 1
            self.assertEqual(plan(gpu)["chunked_prefill_size"], 4096)
            a.chunked_prefill_size = 8192
            with self.assertRaises(ValueError):
                plan(gpu)
            a.chunked_prefill_size = 8196
            self.assertEqual(plan(roomy)["chunked_prefill_size"], 8196)
            a.chunked_prefill_size = "auto"
            a.tokens = a.max_context_length = 6000
            self.assertEqual(plan(roomy)["chunked_prefill_size"], 6000)
            a.tokens = a.max_context_length = 1048576
            a.moe_device = "numa"
            self.assertEqual(plan(roomy)["chunked_prefill_size"], 8192)
            a.moe_device, g.family = "disk", "fixture"
            self.assertEqual(plan(roomy)["chunked_prefill_size"], 4096)

    def test_dspark_has_bounded_draft_kv_and_budgets_every_draft_stage(self):
        md = self.dspark_metadata()
        off = auto.geometry(md, "float16", 0)
        on = auto.geometry(md, "float16", 0, 7)
        short = auto.geometry(md, "float16", 0, 2)
        self.assertEqual(on.kv, off.kv + [0, 0])
        self.assertEqual((on.dspark_block_size, short.dspark_block_size), (7, 5))
        self.assertGreater(sum(on.state), sum(off.state) + 2 * 128 * 512 * 2)
        self.assertGreater(on.activation_width, off.activation_width)
        tensors = [auto.Tensor("layers.0.ffn.experts.0.w1.weight", (8, 8), 64, "F8_E4M3")]
        for stage in range(3):
            prefix = "mtp.%d.ffn.experts.0.w1" % stage
            tensors += [auto.Tensor(prefix + ".weight", (8, 32), 256, "I8"),
                        auto.Tensor(prefix + ".scale", (8, 2), 16, "F8_E8M0"),
                        auto.Tensor("mtp.%d.attn.wq_a.weight" % stage, (8, 8), 128, "BF16")]
        a = args(dspark=7, speculative_algorithm="dspark")
        experts, dense, *_ = auto.weight_costs(tensors, on, a)
        self.assertEqual(experts, [64, 0, 0, 0, 288, 288])
        self.assertEqual(dense, [0, 0, 0, 0, 128, 128])
        self.assertEqual(auto.weight_costs(tensors, off, args())[0], [64, 0, 0, 0])
        auto.validate_options(a)
        with self.assertRaises(ValueError):
            auto.validate_options(args(dspark=7, speculative_algorithm="dspark",
                                       speculative_draft_model_path="external"))
        with self.assertRaises(ValueError):
            auto.geometry({**md, "model_type": "qwen4_exp"}, "float16", 0, 7)
        for changes in ({"num_nextn_predict_layers": 0}, {"dspark_target_layer_ids": [4]},
                        {"compress_ratios": [1, 1, 2, 2, 1, 0]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                auto.geometry({**md, **changes}, "float16", 0, 7)

    def test_dspark_draft_experts_follow_tail_layer_residency_and_dense_final_stage(self):
        g = auto.geometry(self.dspark_metadata(), "float16", 0, 7)
        costs = ([GiB] * 6, [MiB] * 4 + [2 * MiB, 3 * MiB], 0, 0, GiB, False)
        gpu = {d: dict(total=32 * GiB, free=32 * GiB) for d in (0, 1)}
        ram = dict(total=128 * GiB, available=128 * GiB)
        # Main prefix 0..2 and draft stage 0 (owner=2) are GPU resident;
        # main layer 3 and draft stage 1 (owner=3) remain on the host.
        a = args(dspark=7, speculative_algorithm="dspark", moe_cuda_cache=0, moe_device_layers=1)
        partial = auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram)
        host = auto.plan(args(dspark=7, moe_cuda_cache=0, moe_device_layers=-1),
                         g, costs, "pp", {0: 1, 1: 1}, gpu, ram)
        self.assertEqual(host['host_estimated_bytes'] - partial['host_estimated_bytes'], 4 * GiB)
        self.assertEqual(partial['gpu_estimated_bytes'][0] - host['gpu_estimated_bytes'][0], GiB)
        self.assertEqual(partial['gpu_estimated_bytes'][1] - host['gpu_estimated_bytes'][1], 3 * GiB)
        without_draft_dense = (costs[0], [MiB] * 4 + [0, 0], *costs[2:])
        q = auto.plan(a, g, without_draft_dense, "pp", {0: 1, 1: 1}, gpu, ram)
        self.assertEqual(partial['gpu_estimated_bytes'][0], q['gpu_estimated_bytes'][0])
        self.assertEqual(partial['gpu_estimated_bytes'][1] - q['gpu_estimated_bytes'][1], 5 * MiB)
        full = auto.plan(args(dspark=7, moe_cuda_cache=0, moe_device_layers=0),
                         g, costs, "pp", {0: 1, 1: 1}, gpu, ram, allow_full_gpu=True)
        self.assertEqual(host['host_estimated_bytes'] - full['host_estimated_bytes'], 6 * GiB)

    def test_dspark_1m_budget_leaves_less_cache_without_shortening_context(self):
        md = self.dspark_metadata()
        gpu = {0: dict(total=64 * GiB, free=64 * GiB)}
        ram = dict(total=512 * GiB, available=512 * GiB)
        plans = []
        for drafts in (0, 7):
            g = auto.geometry(md, "float16", 0, drafts)
            costs = ([16 * GiB] * 4 + ([GiB] * 2 if drafts else []),
                     [MiB] * len(g.kv), 0, 0, GiB, False)
            a = args(dspark=drafts, tokens=1048576, max_context_length=1048576,
                     chunked_prefill_size=4096, moe_device_layers=-1)
            plans.append(auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram))
        off, on = plans
        self.assertEqual((on['context_tokens'], on['total_tokens']), (1048576, 1048576))
        self.assertLess(on['moe_cuda_cache'], off['moe_cuda_cache'])
        self.assertGreaterEqual(on['host_estimated_bytes'] - off['host_estimated_bytes'], 2 * GiB)
        self.assertLessEqual(on['gpu_estimated_bytes'][0], on['gpu_budget_bytes'][0])

    def test_exact_qsa_streaming_geometry_excludes_the_full_context_index(self):
        md = {"model_type": "qwen4_exp", "num_hidden_layers": 4,
              "max_position_embeddings": 262144, "hidden_size": 2560,
              "num_experts": 512, "num_experts_per_tok": 8, "moe_intermediate_size": 1024,
              "num_key_value_heads": 2, "head_dim": 256}
        for mtp in (0, 3):
            g = auto.geometry(md, "float16", mtp)
            self.assertEqual(g.streamed_kv, [0, 0, 0, 2048] + ([2048] if mtp else []))
            self.assertEqual(g.kv, [0, 0, 0, 2176] + ([2176] if mtp else []))
            fp8 = auto.geometry(md, "fp8_e4m3", mtp)
            self.assertEqual(fp8.streamed_kv, [n // 2 for n in g.streamed_kv])
            self.assertEqual(fp8.kv, [n - raw // 2 for n, raw in zip(g.kv, g.streamed_kv)])
            fp4 = auto.geometry(md, "fp4", mtp)
            self.assertEqual(fp4.streamed_kv, [raw // 32 * 9 for raw in g.streamed_kv])
            self.assertEqual(fp4.kv, [n - raw + packed for n, raw, packed in
                                      zip(g.kv, g.streamed_kv, fp4.streamed_kv)])
        for dtype in ("bfloat16", "float32"):
            self.assertEqual(auto.geometry(md, dtype, 0).streamed_kv, [])
        for changes in ({"head_dim": 64}, {"indexer_budget": 0}, {"indexer_compress_ratio": 8},
                        {"compress_ratios": [0, 0, 0, 8]}):
            self.assertEqual(auto.geometry({**md, **changes}, "float16", 0).streamed_kv, [])

    @patch.dict(os.environ, {}, clear=True)
    def test_qwen_paged_tp_partitions_heads_and_replicates_index_and_metadata(self):
        md = dict(model_type="qwen4_exp", num_hidden_layers=4, max_position_embeddings=1048576,
                  hidden_size=2048, num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512,
                  num_key_value_heads=2, head_dim=256)
        _, costs, _, ram = fixture()
        gpu = {d: dict(total=24 * GiB, free=24 * GiB) for d in range(4)}
        a = args(tokens=524288, page_size=128, moe_device_layers=0, moe_cuda_cache=0)
        for dtype, raw in [("float16", 2048), ("fp8_e4m3", 1024), ("fp4", 576)]:
            g = auto.geometry(md, dtype, 0)
            a.kv_cache_dtype = dtype
            for ranks in (2, 4):
                p = auto.plan(a, g, costs, "tp", dict.fromkeys(range(ranks), 1), gpu, ram, allow_full_gpu=True)
                # Two KV heads: four ranks duplicate each head twice. The index
                # and per-page metadata remain on every rank in both layouts.
                expected = a.tokens * (raw // 2 + 128 + 1) + 2 * 4 * 131 * 4
                self.assertEqual(p["kv_capacity_bytes_per_device"], dict.fromkeys(range(ranks), expected))
        for override in (dict(partial_rotary_factor=.5), dict(indexer_head_dim=64)):
            self.assertFalse(auto.geometry({**md, **override}, "float16", 0).paged_qsa)
        # Four independent tails, each with seven provisional rows, can use
        # four more pages than the aligned token pool alone.
        a.kv_cache_dtype = "fp8_e4m3"
        a.max_batch = 4
        g = auto.geometry(md, a.kv_cache_dtype, 0)
        g.dflash = auto.DFlashBudget(128 << 20, 8, 8, 2, 2, 16, 128, 128)
        p = auto.plan(a, g, costs, "tp", {0: 1, 1: 1}, gpu, ram, allow_full_gpu=True)
        expected = (a.tokens + 4 * a.page_size) * (1024 // 2 + 128 + 1) + 4 * 2 * 4 * 131 * 4
        self.assertEqual(p["kv_capacity_bytes_per_device"], {0: expected, 1: expected})
        with patch.dict(os.environ, FASTLLM_SKIP_WARMUP="1"):
            fallback = auto.plan(a, g, costs, "tp", {0: 1, 1: 1}, gpu, ram, allow_full_gpu=True)
            self.assertNotIn("kv_capacity_bytes_per_device", fallback)
            mirror = 2 * 12288 * 129 * 4  # two ranks, warmup rounded to three 4096-row blocks
            self.assertEqual(fallback["host_estimated_bytes"] - p["host_estimated_bytes"],
                             a.tokens * sum(g.kv) - mirror)

    @patch.dict(os.environ, {}, clear=True)
    def test_streaming_counts_tiered_index_draft_host_budget_and_staging(self):
        g, costs, gpu, ram = fixture()
        g.family, g.context = "qwen4", 131072
        g.kv, g.streamed_kv = [2176] * 4, [2048] * 4
        a = args(atype="float16", kv_cache_dtype="float16", tokens=131072,
                 max_context_length=131072, moe_device_layers=-1, moe_cuda_cache=0)
        full = auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram)
        streamed = auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram, kv_resident=32768)
        self.assertGreater(streamed["kvmem"]["host_mib"], 1280)  # 4 target + possible draft + page
        self.assertEqual(streamed["workspace_bytes_per_device"] - full["workspace_bytes_per_device"],
                         131072 * 2048 + 131076 * 4)
        for d in gpu:
            # Two layers save 384 MiB of KV and 24 MiB of GPU index,
            # minus 256 MiB for staging and the page and token tables.
            saved = full["gpu_estimated_bytes"][d] - streamed["gpu_estimated_bytes"][d]
            self.assertGreater(saved, 150 * MiB)
            self.assertLess(saved, 152 * MiB)
        a.max_batch = 2
        a.tokens += 8193  # The shared KVMem budget need not be a multiple of the GPU page.
        wide = copy.deepcopy(g)
        wide.kv = [2304] * 4
        mirror_rows = (a.tokens + 2 * 4095) // 4096 * 4096
        logical_rows = (a.tokens + 2 * 3 + 3) // 4 * 4
        index_growth = (mirror_rows * 4 + logical_rows) * 128 * 4
        # Both histories reach the default snapshot limit. The incoming
        # checkpoint still needs one full mirror and compressed index.
        incoming_growth = a.max_context_length * (4 + 1) * 128 * 4

        def plan(model):
            return auto.plan(a, model, costs, "pp", {0: 1, 1: 1}, gpu, ram, kv_resident=32768)

        concurrent, wider = plan(g), plan(wide)
        self.assertEqual(concurrent["total_tokens"], a.tokens)
        self.assertEqual(concurrent["kvmem"]["max_tokens"], a.max_context_length)
        self.assertEqual(wider["kvmem"], concurrent["kvmem"])
        self.assertEqual(wider["host_estimated_bytes"] - concurrent["host_estimated_bytes"],
                         index_growth + incoming_growth)
        self.assertGreater(concurrent["kvmem"]["host_mib"], streamed["kvmem"]["host_mib"])
        self.assertGreater(concurrent["gpu_estimated_bytes"][0], streamed["gpu_estimated_bytes"][0])
        a.prefix_cache = "false"
        self.assertEqual(plan(wide)["host_estimated_bytes"] - plan(g)["host_estimated_bytes"], index_growth)
        a.moe_device_layers = 0
        with self.assertRaises(ValueError):
            auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram,
                      kv_resident=32768, allow_full_gpu=True)

    def test_pp_layer_assignment_matches_native_boundary(self):
        # Model calls SelectDeviceFromMap(layer + 1, block_cnt), using <=.
        self.assertEqual([auto.layer_device(i, 4, {0: 1, 1: 1}) for i in range(4)], [0, 0, 1, 1])
        self.assertEqual(auto.devices(args(device="cudapp=0,1")), ("pp", {0: 1, 1: 1}))



class StandardGraphCapacityTest(unittest.TestCase):
    def test_extra_graph_storage_reduces_cache_without_changing_context(self):
        g, costs, gpu, ram = fixture()
        g.family = "qwen4"
        g.experts = 512
        gpu = {d: {"total":4*GiB, "free":4*GiB} for d in gpu}
        a = args(auto=True, moe_device_layers=-1)
        with patch.dict(os.environ, {}, clear=True):
            base = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
        with patch.dict(os.environ, {"FASTLLM_QWEN38_HYBRID_GRAPH": "1"}, clear=True):
            full = auto.plan(a, g, costs, "pp", {0: 1}, gpu, ram)
            budget = full["runtime_bytes_per_device"]
            extra = sum(x[0] for x in budget.values())
            self.assertGreater(extra, 0)
            self.assertLess(full["moe_cuda_cache"], base["moe_cuda_cache"])
            self.assertGreaterEqual(base["moe_cuda_cache"]-full["moe_cuda_cache"], extra)
            self.assertEqual(full["context_tokens"], base["context_tokens"])
            self.assertEqual(full["chunked_prefill_size"], base["chunked_prefill_size"])
            with self.assertRaises(ValueError):
                auto.plan(args(auto=True, moe_device_layers=-1, moe_cuda_cache=base["moe_cuda_cache"]),
                          g, costs, "pp", {0: 1}, gpu, ram)

    def test_owner_and_graph_guards_preserve_existing_plans(self):
        g, costs, gpu, ram = fixture()
        g.family = "qwen4"
        g.experts = 512
        gpu = {d: {"total":4*GiB, "free":4*GiB} for d in gpu}
        a = args(auto=True, moe_device_layers=-1)
        with patch.dict(os.environ, {}, clear=True):
            base = auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram)
        with patch.dict(os.environ, {"FASTLLM_QWEN38_HYBRID_GRAPH":"1"}, clear=True):
            self.assertEqual(auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram), base)
        with patch.dict(os.environ, {"FASTLLM_QWEN38_HYBRID_GRAPH":"1", "FASTLLM_QWEN38_OWNED_PP":"1"}, clear=True):
            full = auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram)
            self.assertLess(full["moe_cuda_cache"], base["moe_cuda_cache"])
            self.assertTrue(all(x > 0 for x in full["runtime_bytes_per_device"]["graphs"].values()))
            os.environ["FASTLLM_CUDA_GRAPH"] = "0"
            self.assertEqual(auto.plan(a, g, costs, "pp", {0: 1, 1: 1}, gpu, ram), base)

    def test_gguf_and_shortened_verifiers_keep_separate_capacity(self):
        g, costs, gpu, ram = fixture()
        g.family = "qwen4"
        g.experts = 512
        gpu = {d: {"total":4*GiB, "free":4*GiB} for d in gpu}
        a = args(auto=True, moe_device_layers=-1)
        with patch.dict(os.environ, {"FASTLLM_QWEN38_HYBRID_GRAPH":"1"}, clear=True):
            one = auto._standard_full_graph_bytes(a, g, "pp", {0:1}, 0, costs[0], 1)
            g.gguf_expert_bytes = {i: costs[0][i]//g.experts for i in range(g.layers)}
            packed = auto._standard_full_graph_bytes(a, g, "pp", {0:1}, 0, costs[0], 1)
            self.assertGreater(packed["graphs"][0], one["graphs"][0])
            self.assertGreater(packed["staging"][0], one["staging"][0])
            a.mtp = 3
            verify = auto._standard_full_graph_bytes(a, g, "pp", {0:1}, 0, costs[0], 1)
            self.assertGreater(verify["graphs"][0], packed["graphs"][0])
            self.assertEqual(verify["staging"], packed["staging"])


if __name__ == "__main__":
    unittest.main()
