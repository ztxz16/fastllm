"""One-flag selection and explicit CLI precedence, without allocating weights."""
import copy
import io
import os
from pathlib import Path
import sys
import tempfile
import json
import types
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from fastllm_pytools import auto_config as auto, hybrid_auto as memory
from fastllm_pytools.util import make_normal_parser, make_normal_llm_model, _AutoArgumentParser

GiB = 1 << 30


class AutoConfigTest(unittest.TestCase):
    def setUp(self):
        # These fixtures mock model loading and do not load the kernel runtime.
        kernels = patch('fastllm_pytools.kernel_policy.configure', return_value=None)
        kernels.start()
        self.addCleanup(kernels.stop)
        self.g = memory.Geometry('qwen4', 4, 65536, 128, 8, 2, 64,
                                 [1024] * 4, [1 << 20] * 4, 4, 1024, 1024)
        self.costs = ([GiB] * 4, [1 << 20] * 4, 1 << 20, 1 << 20, GiB, False)
        self.gpu = {d: {'total': 8 * GiB, 'free': 8 * GiB} for d in (0, 1)}
        info = {d: {'sm': 40, 'clock_khz': 1500000, 'memory_bandwidth': 400e9,
                    'link_bandwidth': 12e9, 'capability': 75} for d in (0, 1)}
        self.hardware = info, {(a, b): True for a in info for b in info}
        self.ram = {'total': 32 * GiB, 'available': 32 * GiB}

    def resolve(self, a, *, use_numa=True, metadata=None, tensors=None):
        # Keep planning-policy fixtures independent of this host's CPU quota
        # and CUDA device count. CPU calibration has dedicated tests below.
        with patch.object(memory, 'model_inputs', return_value=(metadata or {}, tensors or [], self.g)), \
                patch.object(memory, 'geometry', return_value=self.g), \
                patch.object(memory, 'weight_costs', return_value=self.costs), \
                patch.object(auto, 'cpu_threads', return_value=36), \
                patch('fastllm_pytools.util._cuda_device_count', return_value=len(self.gpu)), \
                patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            return auto.resolve(a, self.gpu.__getitem__, hardware=self.hardware,
                                ram=self.ram, use_numa=use_numa)

    def args(self, *options):
        return make_normal_parser('test').parse_args(['model.gguf', '--auto', *options])

    def test_dflash_inventory_separates_sidecar_from_mtp(self):
        args = self.args('--draft', 'draft', '--draft_tokens', '3')
        args.speculative_algorithm = 'dflash'
        args.speculative_num_draft_tokens = 4  # normalized by make_normal_llm_model
        target = {'vocab_size': 128}
        draft = {'architectures': ['DFlash2DraftModel'], 'hidden_size': self.g.hidden,
                 'vocab_size': 128, 'num_hidden_layers': 2, 'num_key_value_heads': 1,
                 'head_dim': 16, 'sliding_window': 128,
                 'dflash_config': {'block_size': 8, 'target_layer_ids': [0, 1]}}
        tensors = [memory.Tensor('fc.weight', (128, 256), 65536, 'BF16')]
        with patch.object(memory, 'inventory', side_effect=[(target, []), (draft, tensors)]), \
                patch.object(memory, 'geometry', return_value=self.g):
            _, target_tensors, model = memory.model_inputs(args)
        self.assertEqual(target_tensors, [])
        self.assertEqual((model.dflash.weights, model.dflash.block, model.dflash.verify), (65536, 8, 4))
        self.assertGreater(model.dflash.root_bytes(128, 4, 512), model.dflash.root_bytes(128, 1, 512))
        draft['dflash_config']['target_layer_ids'] = [0, self.g.layers - 1]
        with patch.object(memory, 'inventory', side_effect=[(target, []), (draft, tensors)]), \
                patch.object(memory, 'geometry', return_value=self.g), self.assertRaisesRegex(ValueError, 'capture'):
            memory.model_inputs(args)

    def test_dflash_without_paged_qsa_requires_resident_gpu_and_respects_explicit_limits(self):
        self.g.dflash = memory.DFlashBudget(128 << 20, 8, 8, 2, 2, 16, 128, 128)
        self.costs = ([2 * GiB] * 4, *self.costs[1:])
        args = self.args('--speculative_algorithm', 'dflash', '--draft', 'draft')
        plan = self.resolve(args)
        self.assertEqual((plan['mode'], plan['moe_device_layers'], args.max_batch), ('tp', 0, 4))
        self.assertEqual((plan['dflash']['draft_tokens'], args.tokens), (7, -1))
        args = self.args('--speculative_algorithm', 'dflash', '--draft', 'draft',
                         '--tokens', '8192', '--max_batch', '2')
        plan = self.resolve(args)
        self.assertEqual((args.tokens, args.max_batch, plan['total_tokens']), (8192, 2, 8192))
        args = self.args('--speculative_algorithm', 'dflash', '--draft', 'draft',
                         '--moe_device_layers', '1')
        with self.assertRaisesRegex(ValueError, 'fully CUDA-resident'):
            self.resolve(args)

    def test_dflash_elastic_auto_preserves_prefix_and_prefers_tp_over_single_card(self):
        self.kvmem_dflash_fixture()
        self.g.paged_qsa = True
        self.g.experts = 256
        self.g.kv, self.g.streamed_kv = [1152] * 4, [1024] * 4
        self.costs = ([4 * GiB] * 4, *self.costs[1:])
        self.gpu = {d: dict(total=8 * GiB, free=8 * GiB) for d in (0, 1)}
        options = ('--draft', 'draft', '--speculative_algorithm', 'dflash', '--max_batch', '1',
                   '--tokens', '524288', '--max_context_length', '524288', '--prefix_cache', 'true',
                   '--kv_cache_dtype', 'fp8_e4m3', '--chunked_prefill_size', '1024')
        args = self.args(*options)
        plan = self.resolve(args)
        self.assertEqual((plan['mode'], plan['resident_layers'], args.moe_device), ('tp', 0, 'numa'))
        self.assertEqual((args.tokens, args.max_context_length, args.prefix_cache), (524288, 524288, 'true'))
        self.assertIsNone(args.kvmem)
        self.assertGreater(args.moe_cuda_cache, 0)
        self.assertEqual(set(plan['moe_cuda_cache_growth_reserve']), {0, 1})
        for d, size in plan['gpu_estimated_bytes'].items():
            self.assertLessEqual(size, plan['gpu_budget_bytes'][d])
        self.assertLessEqual(plan['host_estimated_bytes'], plan['host_budget_bytes'])
        for flags in (('--moe_device_layers', '0'), ('--moe_cuda_cache', '0'), ('--ep', '2'),
                      ('--attn-dp-size', '2'), ('--auto_host_memory_limit', '1g')):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.resolve(self.args(*options, '--tp', '2', *flags))
        single = self.resolve(self.args(*options, '--tp', 'off'))
        self.assertEqual(len(single['gpu_budget_bytes']), 1)

    def test_dflash_auto_keeps_smaller_resident_batch_before_elastic_fallback(self):
        self.kvmem_dflash_fixture()
        self.g.paged_qsa = True
        self.g.experts = 256
        self.g.state = [32 << 20] * 4
        self.costs = ([1536 << 20] * 4, *self.costs[1:])
        self.gpu = {d: dict(total=6 * GiB, free=6 * GiB) for d in (0, 1)}
        options = ('--draft', 'draft', '--speculative_algorithm', 'dflash', '--tp', '2',
                   '--tokens', '16384', '--chunked_prefill_size', '256')
        plan = self.resolve(self.args(*options))
        self.assertEqual((plan['resident_layers'], plan['max_batch']), (4, 1))
        explicit = self.resolve(self.args(*options, '--max_batch', '4'))
        self.assertEqual(explicit['max_batch'], 4)
        self.assertLess(explicit['resident_layers'], self.g.layers)

    def test_dflash_tp_budgets_rank_local_state_and_respects_host_embedding(self):
        self.g.dflash = memory.DFlashBudget(128 << 20, 8, 8, 2, 2, 16, 128, 128)
        def plan(*extra):
            args = self.args('--speculative_algorithm', 'dflash', '--draft', 'draft',
                             '--tp', '2', '--max_batch', '4', '--chunked_prefill_size', '256', *extra)
            return self.resolve(args), args
        full, args = plan()
        self.assertTrue(args.cuda_embedding)
        self.assertFalse(args.low_gpu_mem)
        self.g.state[0] += 16 << 20
        larger, _ = plan()
        # 4 requests, 8 retained states, half the new GDN heads on each rank.
        for rank, size in full['gpu_estimated_bytes'].items():
            self.assertEqual(larger['gpu_estimated_bytes'][rank] - size, 4 * 8 * (8 << 20))
        _, low = plan('--low_gpu_mem')
        self.assertTrue(low.low_gpu_mem)
        self.assertFalse(low.cuda_embedding)

    def test_dflash_serial_prefill_preserves_concurrent_verify_budget(self):
        self.g.dflash = memory.DFlashBudget(128 << 20, 8, 8, 2, 2, 16, 128, 128)
        def plan(batch, chunk):
            args = self.args('--draft', 'draft', '--speculative_algorithm', 'dflash',
                             '--tp', '2', '--tokens', '8192', '--max_batch', str(batch),
                             '--chunked_prefill_size', str(chunk))
            return self.resolve(args)
        single, four = plan(1, 1024), plan(4, 1024)
        self.assertEqual(single['workspace_bytes_per_device'], four['workspace_bytes_per_device'])
        self.assertGreater(four['dflash']['root_bytes'], single['dflash']['root_bytes'])
        self.assertGreater(plan(4, 8)['workspace_bytes_per_device'],
                           plan(1, 8)['workspace_bytes_per_device'])

    def mixed_fixture(self):
        self.g = memory.Geometry('deepseek_v41', 8, 65536, 128, 128, 8, 64,
                                 [1024] * 8, [1 << 20] * 8, 4, 1024, 1024)
        self.costs = ([4 * GiB] * 8, [1 << 20] * 8, 1 << 20, 1 << 20, 4 * GiB, False)
        self.ram = {'total': 32 * GiB, 'available': 30 * GiB}

    def test_hy4_auto_uses_its_embedded_engram_and_respects_cache_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text(json.dumps({'model_type': 'hy_v4_flash',
                'text_config': {'engram_layer_ids': [1]}}))
            header = json.dumps({'model.layers.1.engram_layer.multi_head_embedding.embedding.weight': {
                'dtype': 'BF16', 'shape': [1], 'data_offsets': [0, 2]}}).encode()
            (root / 'model.safetensors').write_bytes(len(header).to_bytes(8, 'little') + header + bytes(2))
            args = self.args('-p', directory, '--device', 'cuda:1', '--tp', 'off', '--moe_cuda_cache', '0')
            plan = self.resolve(args)
            self.assertEqual((args.device, args.moe_device, args.moe_cuda_cache), ('cuda:1', 'numa', 0))
            self.assertEqual(plan['automatic']['policy'], 'hy4-single-cuda-host-experts')
            args = self.args('-p', directory, '--auto_gpu_memory_limit', '1g')
            with self.assertRaisesRegex(ValueError, 'enough memory'):
                self.resolve(args)

    def test_exl3_uses_canonical_numa_weights_with_shared_cuda_cache(self):
        self.mixed_fixture()
        self.ram = {'total':128*GiB, 'available':120*GiB}
        metadata = {}  # Storage capabilities come from tensors, even in mixed checkpoints.
        tensors = [memory.Tensor('layers.0.ffn.experts.0.w1.weight', (128,128), 6656, 'EXL3')]
        a = self.args('--device','cuda:0','--moe_device_layers','-1')
        result = self.resolve(a,metadata=metadata,tensors=tensors)
        self.assertEqual(result['moe_device'],'numa')
        self.assertGreater(result['moe_cuda_cache'],0)
        self.assertEqual(result['resident_expert_layers'],0)
        explicit = self.resolve(self.args('--device','cuda:0','--moe_device_layers','-1',
            '--moe_cuda_cache','1g'),metadata=metadata,tensors=tensors)
        self.assertEqual(explicit['moe_cuda_cache'],GiB)
        for backend in ('cpu','numa'):
            plan = self.resolve(self.args('--moe_device',backend),metadata=metadata,tensors=tensors)
            self.assertEqual(plan['moe_device'],backend)
            self.assertGreater(plan['moe_cuda_cache'],0)
        with self.assertRaisesRegex(ValueError,'storage format'):
            self.resolve(self.args('--moe_device','disk'),metadata=metadata,tensors=tensors)

    def test_disk_cache_ratio_default_alias_and_validation(self):
        self.assertEqual(self.args().auto_disk_cache_ratio, .5)
        self.assertEqual(self.args('--auto-disk-cache-ratio', '.7').auto_disk_cache_ratio, .7)
        for value in (-.1, 1.1, float('nan'), float('inf'), '.5', None, True):
            a = self.args()
            a.auto_disk_cache_ratio = value  # Also validate saved JSON values.
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'auto_disk_cache_ratio'):
                self.resolve(a)

    def test_disk_cache_ratio_changes_only_the_numa_disk_boundary(self):
        self.mixed_fixture()
        plans = []
        for ratio, expected_layers in ((0, 5), (.25, 4), (.5, 2), (.6, 1)):
            a = self.args('--auto_disk_cache_ratio', str(ratio))
            p = self.resolve(a)
            plans.append(p)
            self.assertEqual(p['numa_layers'], expected_layers)
            self.assertEqual(p['autotune_placement']['front'], {'numa': expected_layers})
            self.assertEqual(a.moe_device_layers, 8 - expected_layers)
            self.assertGreaterEqual(p['moe_cpu_cache'], p['disk_expert_bytes'] * ratio)
            self.assertEqual(p['disk_expert_bytes'], (8 - expected_layers) * 4 * GiB)
            self.assertLessEqual(p['host_estimated_bytes'], p['host_budget_bytes'])
            for d in p['gpu_budget_bytes']:
                self.assertLessEqual(p['gpu_estimated_bytes'][d], p['gpu_budget_bytes'][d])
                self.assertLessEqual(p['moe_cuda_cache_per_device'][d], p['moe_cuda_cache'])
        self.assertEqual(len({(p['device'], p['resident_layers'], p['chunked_prefill_size']) for p in plans}), 1)
        # Even the all-disk cache cannot cover 75%; retain the existing safe
        # fallback and explain the unmet recommendation instead of failing.
        fallback = self.resolve(self.args('--auto_disk_cache_ratio', '.75'))
        self.assertNotIn('autotune_placement', fallback)
        self.assertTrue(any('coverage' in note for note in fallback['notes']))

    def test_disk_cache_ratio_preserves_explicit_placement_and_host_only(self):
        self.mixed_fixture()
        for option, value in (('moe_device', 'disk'), ('moe_device_layers', '-1'),
                              ('moe_cuda_cache', '0'), ('moe_cpu_cache', '1g')):
            with self.subTest(option=option):
                p = self.resolve(self.args('--' + option, value))
                self.assertNotIn('autotune_placement', p)
        self.assertNotIn('autotune_placement', self.resolve(self.args(), use_numa=False))
        explicit_tp = self.resolve(self.args('--tp', 'cuda:0,1'))
        self.assertEqual(explicit_tp['mode'], 'tp')
        self.assertNotIn('autotune_placement', explicit_tp)
        self.ram = {'total': 64 * GiB, 'available': 64 * GiB}
        host = self.resolve(self.args())
        self.assertEqual(host['moe_device'], 'numa')
        self.assertNotIn('autotune_placement', host)

    def test_mixed_disk_budget_includes_both_transport_pools(self):
        self.mixed_fixture()
        a = self.args('--moe_device', 'disk')
        baseline = self.resolve(a)
        with patch.object(memory, 'weight_costs', return_value=self.costs):
            _, original = auto.mixed_disk_plan(a, baseline, {}, [], self.g, self.gpu, self.ram, .5)
            baseline['expert_transport_bytes_per_device'] += GiB
            baseline['workspace_bytes_per_device'] += GiB
            baseline['expert_host_staging_bytes'] += GiB
            _, mixed = auto.mixed_disk_plan(a, baseline, {}, [], self.g, self.gpu, self.ram, .5)
        self.assertEqual(original['numa_layers'], mixed['numa_layers'])
        self.assertEqual(original['moe_cpu_cache'] - mixed['moe_cpu_cache'], GiB)
        self.assertEqual(mixed['expert_host_staging_bytes'], GiB)
        self.assertEqual(mixed['expert_transport_bytes_per_device'], GiB)
        for d in mixed['gpu_budget_bytes']:
            original_cache = original['moe_cuda_cache'] + original['moe_cuda_cache_per_device'][d]
            mixed_cache = mixed['moe_cuda_cache'] + mixed['moe_cuda_cache_per_device'][d]
            self.assertEqual(original_cache - mixed_cache, GiB)
            self.assertLessEqual(mixed['gpu_estimated_bytes'][d], mixed['gpu_budget_bytes'][d])

    def test_mixed_disk_draft_weights_follow_their_target_layers(self):
        self.mixed_fixture()
        self.g.kv += [1024, 1024]
        self.g.state += [1 << 20, 1 << 20]
        self.costs = (self.costs[0] + [3 * GiB, GiB], self.costs[1] + [1 << 20, 1 << 20],
                      *self.costs[2:])
        p = self.resolve(self.args())
        boundary = p['resident_layers'] + p['numa_layers']
        self.assertLessEqual(boundary, 6)
        self.assertEqual(p['disk_expert_bytes'], (8 - boundary) * 4 * GiB + 4 * GiB)
        self.assertGreaterEqual(p['disk_cpu_cache_ratio'], .5)

    def test_streamed_disk_gguf_chunk_priority_preserves_host_policy(self):
        self.g.family = 'deepseek_v41'
        self.g.disk_prefill = {'canonical_gguf': True, 'streamed_mmq': True}
        small = dict(chunked_prefill_size=1024, resident_layers=0, moe_cuda_cache=2*GiB,
                     expert_transport_bytes_per_device=256*1024**2)
        large = dict(small, chunked_prefill_size=2048, moe_cuda_cache=GiB)
        self.assertGreater(auto._deepseek_priority(large, self.g, 'disk'),
                           auto._deepseek_priority(small, self.g, 'disk'))
        prompt = dict(large, chunked_prefill_size=4096, moe_cuda_cache=GiB//2)
        # Bounded internal route slices keep large outer chunks streamed;
        # the interactive soft target itself remains 4K.
        self.assertEqual(auto._deepseek_priority(dict(prompt, chunked_prefill_size=8192), self.g, 'disk'),
                         auto._deepseek_priority(prompt, self.g, 'disk'))
        self.assertGreater(auto._deepseek_priority(prompt, self.g, 'disk'),
                           auto._deepseek_priority(large, self.g, 'disk'))
        larger = dict(prompt, chunked_prefill_size=8192, moe_cuda_cache=3*GiB)
        self.assertGreater(auto._deepseek_priority(larger, self.g, 'disk'),
                           auto._deepseek_priority(prompt, self.g, 'disk'))
        fallback = dict(larger, expert_transport_bytes_per_device=0)
        self.assertGreater(auto._deepseek_priority(prompt, self.g, 'disk'),
                           auto._deepseek_priority(fallback, self.g, 'disk'))
        # Concurrent decode does not multiply V4.1's streamed prefill rows.
        self.assertEqual(auto._deepseek_priority(dict(prompt, max_batch=4), self.g, 'disk'),
                         auto._deepseek_priority(prompt, self.g, 'disk'))
        for backend in ('numa', 'cpu'):
            self.assertLess(auto._deepseek_priority(large, self.g, backend),
                            auto._deepseek_priority(small, self.g, backend))
        small['expert_transport_bytes_per_device'] = large['expert_transport_bytes_per_device'] = 0
        self.assertLess(auto._deepseek_priority(large, self.g, 'disk'),
                        auto._deepseek_priority(small, self.g, 'disk'))

    def test_tracking_aliases_zero_and_subcommands(self):
        parser = _AutoArgumentParser()
        sub = parser.add_subparsers(dest='command')
        sub.add_parser('server', parents=[make_normal_parser('test', add_help=False)])
        a = parser.parse_args(['server', 'model', '--auto', '--moe-cuda-cache=0', '-t4', '--moe_device_layers', '-1'])
        self.assertTrue({'auto', 'moe_cuda_cache', 'threads', 'moe_device_layers'} <= set(a._auto_explicit))
        b = parser.parse_args(['server', 'model'])
        self.assertNotIn('threads', b._auto_explicit)
        self.assertFalse(b.auto)

    def test_one_flag_is_concrete_before_loading(self):
        a = self.args()
        p = self.resolve(a)
        self.assertEqual((a.max_context_length, a.tokens, a.max_batch), (65536, 65536, 1))
        self.assertEqual(a.moe_device, 'numa')
        self.assertTrue(all(getattr(a, k) != 'auto' for k in memory.AUTO_OPTIONS))
        self.assertTrue(p['automatic']['cuda_graph'])
        self.assertGreater(a.threads, 0)
        self.assertLessEqual(p['host_estimated_bytes'], p['host_budget_bytes'])
        for d in p['gpu_budget_bytes']:
            self.assertLessEqual(p['gpu_estimated_bytes'][d], p['gpu_budget_bytes'][d])

    def test_deepseek_disk_prefers_large_chunk_and_cpu_embedding(self):
        self.g.family = 'deepseek_v41'
        a = self.args('--moe_device', 'disk', '--moe_device_layers', '-1')
        p = self.resolve(a)
        self.assertEqual(a.chunked_prefill_size, 8192)
        self.assertTrue(a.low_gpu_mem)
        self.assertFalse(a.cuda_embedding)
        self.assertTrue(p['automatic']['low_gpu_mem'])
        explicit = self.args('--moe_device', 'disk', '--moe_device_layers', '-1',
                             '--cuda_embedding', '--chunked_prefill_size', '512')
        self.resolve(explicit)
        self.assertTrue(explicit.cuda_embedding)
        self.assertFalse(explicit.low_gpu_mem)
        self.assertEqual(explicit.chunked_prefill_size, 512)
        # A full-GPU plan does not need the constrained-memory preference.
        full = self.args('--moe_device', 'disk', '--moe_device_layers', '0')
        self.resolve(full)
        self.assertFalse(full.low_gpu_mem)

    def test_deepseek_hybrid_ratio_default_and_explicit_precedence(self):
        self.g.family = 'deepseek_v41'
        for backend in ('numa', 'cpu', 'disk'):
            for options, ratio in (((), .95), (('--gpu_mem_ratio', '.9'), .9),
                                   (('--gpu_mem_ratio', '.97'), .97)):
                with self.subTest(backend=backend, options=options):
                    a = self.args('--device', 'cuda:0', '--moe_device', backend,
                                  '--moe_device_layers', '-1', *options)
                    p = self.resolve(a)
                    self.assertEqual(a.gpu_mem_ratio, ratio)
                    self.assertEqual(p['gpu_mem_ratio'], ratio)
                    self.assertAlmostEqual(p['gpu_budget_bytes'][0], 8 * GiB * ratio, delta=1)
        capped = self.args('--device', 'cuda:0', '--moe_device_layers', '-1',
                           '--auto_gpu_memory_limit', '6g')
        self.assertEqual(self.resolve(capped)['gpu_budget_bytes'][0], 6 * GiB)

    def test_hybrid_ratio_does_not_change_full_gpu_or_other_models(self):
        self.g.family = 'deepseek_v41'
        full = self.args('--device', 'cuda:0', '--moe_device_layers', '0')
        p = self.resolve(full)
        self.assertEqual(p['resident_layers'], self.g.layers)
        self.assertEqual((full.gpu_mem_ratio, p['gpu_mem_ratio']), (.9, .9))
        self.g.family = 'qwen4'
        other = self.args('--device', 'cuda:0', '--moe_device_layers', '-1')
        p = self.resolve(other)
        self.assertEqual((other.gpu_mem_ratio, p['gpu_mem_ratio']), (.9, .9))

    def test_deepseek_numa_prefers_largest_feasible_chunk_and_pp(self):
        self.g.family = 'deepseek_v41'
        a = self.args('--moe_device', 'numa', '--moe_device_layers', '-1')
        p = self.resolve(a)
        self.assertEqual((p['mode'], a.chunked_prefill_size), ('pp', 8192))
        self.assertEqual(a.moe_device, 'numa')

    def test_deepseek_gguf_auto_slabs_honor_explicit_opt_out(self):
        self.g.family = 'deepseek_v41'
        tensors = [memory.Tensor('layers.0.ffn.experts.0.w2.weight', (256, 256), 1 << 20, 'gguf:12')]
        with patch.object(memory, 'model_inputs', return_value=({}, tensors, self.g)), \
                patch.object(memory, 'geometry', return_value=self.g), \
                patch.object(memory, 'weight_costs', return_value=self.costs), \
                patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            for flags, expected in [((), 64), (('--cuda_slab', '0'), 0), (('--cuda_slab', '32'), 32)]:
                a = self.args(*flags)
                p = auto.resolve(a, self.gpu.__getitem__, hardware=self.hardware,
                                 ram=self.ram, use_numa=True)
                self.assertEqual(a.cuda_slab, expected)
                self.assertEqual(p['cuda_slab'], expected)

    def deepseek_cache_fixture(self):
        self.g.family, self.g.experts = 'deepseek_v41', 256
        self.g.activation_width = 512 * 1024
        self.costs = ([4 * GiB] * 4, *self.costs[1:])
        return ('--moe_device', 'numa', '--moe_device_layers', '-1')

    def test_deepseek_cache_target_precedes_larger_chunk(self):
        # Latency ranking depends on CPU throughput, not the test host's cores.
        options = (*self.deepseek_cache_fixture(), '--threads', '8')
        p = self.resolve(self.args(*options))
        large = self.resolve(self.args(*options, '--chunked_prefill_size', '2048'))
        small = self.resolve(self.args(*options, '--chunked_prefill_size', '512'))
        medium = self.resolve(self.args(*options, '--chunked_prefill_size', '1024'))
        self.assertEqual((p['mode'], p['chunked_prefill_size']), ('pp', 1024))
        self.assertGreaterEqual(p['moe_cuda_cache'], 3 * GiB)
        self.assertLess(large['moe_cuda_cache'], 3 * GiB)
        # After the 1024 / 3 GiB targets, latency wins over a larger chunk.
        self.assertGreaterEqual(medium['moe_cuda_cache'], 3 * GiB)
        self.assertEqual(medium['moe_cuda_cache'], p['moe_cuda_cache'])
        self.assertGreater(small['moe_cuda_cache'], p['moe_cuda_cache'])

    def test_deepseek_chunk_floor_precedes_cache_target_and_can_fall_back(self):
        # Keep this boundary case at its original budget as defaults evolve.
        options = (*self.deepseek_cache_fixture(), '--device', 'cuda:0', '--gpu_mem_ratio', '.9')
        self.gpu[0]['free'] = 21 * GiB // 4
        p = self.resolve(self.args(*options))
        small = self.resolve(self.args(*options, '--chunked_prefill_size', '256'))
        self.assertEqual(p['chunked_prefill_size'], 1024)
        self.assertLess(p['moe_cuda_cache'], 3 * GiB)
        self.assertGreaterEqual(small['moe_cuda_cache'], 3 * GiB)
        # Both targets are soft: retain a safe plan when 1024 cannot fit.
        self.gpu[0]['free'] = 5 * GiB // 2
        fallback = self.resolve(self.args(*options))
        self.assertEqual(fallback['chunked_prefill_size'], 256)
        self.assertLessEqual(fallback['gpu_estimated_bytes'][0], fallback['gpu_budget_bytes'][0])

    def test_deepseek_cache_targets_keep_explicit_values_and_short_context(self):
        options = (*self.deepseek_cache_fixture(), '--device', 'cuda:0')
        cases = [(('--moe_cuda_cache', '0'), 2048, 0),
                 (('--chunked_prefill_size', '2048'), 2048, None),
                 (('--chunked_prefill_size', '256', '--moe_cuda_cache', '1g'), 256, GiB),
                 (('--max_context_length', '128'), 128, None)]
        for flags, chunk, cache in cases:
            with self.subTest(flags=flags):
                a = self.args(*options, *flags)
                p = self.resolve(a)
                self.assertEqual(a.chunked_prefill_size, chunk)
                if cache is not None:
                    self.assertEqual(a.moe_cuda_cache, cache)
                if chunk == 128:
                    self.assertEqual((a.max_context_length, a.tokens), (128, 128))
                self.assertLessEqual(p['gpu_estimated_bytes'][0], p['gpu_budget_bytes'][0])
                self.assertLessEqual(p['host_estimated_bytes'], p['host_budget_bytes'])

    def test_deepseek_auto_excludes_tp_even_with_better_cache(self):
        options = self.deepseek_cache_fixture()
        original = memory.plan
        modes = []
        def plan(args, model, costs, mode, *rest, **kwargs):
            modes.append(mode)
            # Present feasible per-topology results whose priorities differ.
            trial = copy.copy(args)
            trial.chunked_prefill_size = 2048 if mode == 'pp' else 512
            trial.moe_cuda_cache = GiB if mode == 'pp' else 3 * GiB
            return original(trial, model, costs, mode, *rest, **kwargs)
        with patch.object(memory, 'plan', side_effect=plan):
            p = self.resolve(self.args(*options))
            self.assertEqual((p['mode'], p['chunked_prefill_size'], p['moe_cuda_cache']),
                             ('pp', 2048, GiB))
            self.assertEqual(set(modes), {'pp'})
            explicit = self.resolve(self.args(*options, '--tp', '2'))
            self.assertEqual((explicit['mode'], explicit['chunked_prefill_size'], explicit['moe_cuda_cache']),
                             ('tp', 512, 3 * GiB))

    def test_deepseek_auto_uses_disk_pp_instead_of_tp_capacity_fallback(self):
        self.g.family = 'deepseek_v41'
        original = memory.plan
        modes = []
        def plan(args, model, costs, mode, *rest, **kwargs):
            modes.append(mode)
            if mode == 'pp' and args.moe_device != 'disk':
                raise ValueError('Host experts only fit with TP')
            return original(args, model, costs, mode, *rest, **kwargs)
        with patch.object(memory, 'plan', side_effect=plan):
            p = self.resolve(self.args())
            self.assertEqual((p['moe_device'], p['mode']), ('disk', 'pp'))
            self.assertEqual(set(modes), {'pp'})
            with self.assertRaisesRegex(ValueError, 'Host experts only fit with TP'):
                self.resolve(self.args('--moe_device', 'numa'))
        a = self.args()
        with patch.dict(os.environ, {'FASTLLM_TP': '2'}, clear=True):
            layouts = list(auto.topologies(a, set(a._auto_explicit), self.hardware[0], self.gpu,
                                          family='deepseek_v41'))
        self.assertEqual([row[2] for row in layouts], ['tp'])

    def test_deepseek_full_gpu_does_not_need_cache_target(self):
        self.g.family = 'deepseek_v41'
        p = self.resolve(self.args('--device', 'cuda:0'))
        self.assertEqual(p['resident_layers'], self.g.layers)
        self.assertEqual(p['moe_cuda_cache'], 0)

    def test_deepseek_latency_can_choose_full_gpu_over_larger_hybrid_chunk(self):
        self.g.family = 'deepseek_v41'
        self.g.activation_width = 1 << 19
        self.costs = ([23 * GiB // 4] * 4, *self.costs[1:])
        self.gpu[0] = dict(total=30 * GiB, free=30 * GiB)
        # Both candidates meet the chunk/cache targets. A larger hybrid
        # chunk must not veto the faster full-GPU candidate before ranking.
        with patch.object(auto, 'latency_score', side_effect=lambda p, *rest:
                          1 if p['resident_layers'] == self.g.layers else 100):
            p = self.resolve(self.args('--device', 'cuda:0', '--gpu_mem_ratio', '.9', '--max_batch', '2'))
        self.assertEqual((p['resident_layers'], p['chunked_prefill_size']), (self.g.layers, 1024))

    def test_deepseek_implicit_embedding_is_charged_before_chunk_selection(self):
        self.g.family = 'deepseek_v41'
        def costs(tensors, model, a):
            c = list(self.costs)
            if a.cuda_embedding and not a.low_gpu_mem:
                c[2] += GiB
            return tuple(c)
        with patch.object(memory, 'model_inputs', return_value=({}, [], self.g)), \
                patch.object(memory, 'geometry', return_value=self.g), \
                patch.object(memory, 'weight_costs', side_effect=costs), \
                patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            plans = []
            for flags in ((), ('--low_gpu_mem',)):
                a = self.args('--device', 'cuda:0', '--moe_device', 'disk', '--moe_device_layers', '-1',
                              '--chunked_prefill_size', '512', '--moe_cuda_cache', '0', *flags)
                # Mark the default false explicitly to exercise normal mode.
                if not flags:
                    a._auto_explicit.append('low_gpu_mem')
                plans.append(auto.resolve(a, self.gpu.__getitem__, hardware=self.hardware,
                                          ram=self.ram, use_numa=True))
            self.assertEqual(sum(plans[0]['gpu_estimated_bytes'].values()) -
                             sum(plans[1]['gpu_estimated_bytes'].values()), GiB)

    def test_optional_memory_limits_cap_auto_planning_budgets(self):
        a = self.args('--auto-gpu-memory-limit', '6g', '--auto-host-memory-limit', '20g')
        p = self.resolve(a)
        self.assertEqual((a.auto_gpu_memory_limit, a.auto_host_memory_limit), (6 * GiB, 20 * GiB))
        self.assertTrue(all(value <= 6 * GiB for value in p['gpu_budget_bytes'].values()))
        self.assertLessEqual(p['host_budget_bytes'], 20 * GiB)
        self.assertEqual(p['automatic']['gpu_memory_limit'], 6 * GiB)
        self.assertEqual(p['automatic']['host_memory_limit'], 20 * GiB)

    def test_optional_memory_limits_are_unset_by_default(self):
        a = self.args()
        self.assertIsNone(a.auto_gpu_memory_limit)
        self.assertIsNone(a.auto_host_memory_limit)
        self.assertIsNone(a.force_ddr_limit)

    def test_host_budget_override_is_final_and_auto_preserves_defaults(self):
        normal = self.resolve(self.args())
        self.assertEqual(normal, self.resolve(self.args('--force_ddr_limit', 'auto')))
        for flag, value, expected in (('--force_ddr_limit', '40g', 40 * GiB),
                                      ('--force-ddr-limit', '20GiB', 20 * GiB)):
            with self.subTest(flag=flag):
                p = self.resolve(self.args(flag, value))
                self.assertEqual(p['host_budget_bytes'], expected)
                self.assertEqual(p['automatic']['force_ddr_limit'], expected)
                self.assertIsNone(p['automatic']['host_memory_limit'])
                self.assertEqual(p['gpu_budget_bytes'], normal['gpu_budget_bytes'])

    def test_host_budget_override_can_avoid_disk_experts(self):
        self.mixed_fixture()
        normal = self.resolve(self.args())
        self.assertGreater(normal['disk_expert_bytes'], 0)
        a = self.args('--force_ddr_limit', '40g')
        forced = self.resolve(a)
        self.assertEqual(a.moe_device, 'numa')
        self.assertEqual(forced['moe_cpu_cache'], 0)
        self.assertGreater(forced['host_estimated_bytes'], normal['host_budget_bytes'])
        self.assertLessEqual(forced['host_estimated_bytes'], 40 * GiB)

    def test_host_budget_and_limit_are_mutually_exclusive_in_cli_and_saved_settings(self):
        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
            self.args('--auto_host_memory_limit', '20g', '--force_ddr_limit', '40g')
        a = self.args('--force_ddr_limit', '40g')
        a.auto_host_memory_limit = '20g'  # Saved JSON bypasses argparse.
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            self.resolve(a)

    def test_host_budget_override_rejects_invalid_saved_values(self):
        for value in (0, -1, float('inf'), float('nan'), True, 'invalid'):
            a = self.args()
            a.force_ddr_limit = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'force_ddr_limit'):
                self.resolve(a)

    def test_memory_limits_cannot_inflate_detected_capacity(self):
        normal = self.resolve(self.args())
        capped = self.resolve(self.args('--auto_gpu_memory_limit', '1t',
                                        '--auto_host_memory_limit', '2t'))
        for field in ('gpu_budget_bytes', 'host_budget_bytes'):
            self.assertEqual(normal[field], capped[field])

    def test_memory_limits_reject_zero_and_insufficient_budgets(self):
        for flag in ('--auto_gpu_memory_limit', '--auto_host_memory_limit'):
            for size in ('0', '1'):
                with self.subTest(flag=flag, size=size), self.assertRaises(ValueError):
                    self.resolve(self.args(flag, size))

    def test_optional_memory_limits_accept_terabyte_suffixes(self):
        a = self.args('--auto-gpu-memory-limit', '1t', '--auto-host-memory-limit', '2TiB')
        self.assertEqual(a.auto_gpu_memory_limit, 1 << 40)
        self.assertEqual(a.auto_host_memory_limit, 2 << 40)

    def test_thread_environment_matches_native_numa_precedence(self):
        for environment, expected in [
                ({'FT_THREADS': '7', 'FASTLLM_NUMA_THREADS': '4'}, 7),
                ({'FASTLLM_NUMA_THREADS': '4'}, 8),
                ({'FASTLLM_NUMA_THREADS': '4', 'FT_NUMAS': '1'}, 4),
                ({'FASTLLM_NUMA_THREADS': '4', 'FT_NUMAS': '0'}, 8)]:
            with self.subTest(environment=environment), \
                    patch.dict(os.environ, environment, clear=True), \
                    patch.object(Path, 'glob', return_value=[Path('node0'), Path('node1')]):
                self.assertEqual(auto.cpu_threads(), expected)

    def test_explicit_threads_skip_linear_calibration(self):
        from fastllm_pytools import cpu_tuning
        self.g.hidden, self.g.intermediate = 2048, 1024
        with patch.object(cpu_tuning, 'select_threads', side_effect=AssertionError('explicit threads must skip')):
            p = self.resolve(self.args('-t', '8'))
        self.assertEqual(p['threads'], 8)

    def test_v41_numa_calibration_uses_dominant_format_and_decode_rows(self):
        from fastllm_pytools import cpu_tuning
        self.g.family, self.g.hidden, self.g.intermediate, self.g.topk = 'deepseek_v41', 5120, 2304, 6
        tensors = [memory.Tensor('blk.0.ffn_gate_exps.weight', (2, 2), 100, 'gguf:29'),
                   memory.Tensor('blk.1.ffn_gate_exps.weight', (2, 2), 10, 'gguf:16')]
        for drafts, backend in ((None, ''), (0, ''), (3, ''), (5, ''), (7, ''), (5, 'cpu'), (5, 'disk')):
            args = self.args() if drafts is None else self.args('--dspark', str(drafts))
            args.moe_device = backend
            metadata = {'model_type': 'deepseek_v41'}
            with self.subTest(drafts=drafts, backend=backend), \
                    patch.object(memory, 'model_inputs', return_value=(metadata, tensors, self.g)), \
                    patch.object(auto, 'cpu_threads', return_value=64), \
                    patch.dict(os.environ, {}, clear=True), \
                    patch.object(cpu_tuning, 'select_threads', side_effect=RuntimeError('stop after dispatch')) as calibrate:
                with self.assertRaisesRegex(RuntimeError, 'stop after dispatch'):
                    auto.resolve(args, self.gpu.__getitem__, hardware=self.hardware, ram=self.ram, use_numa=True)
            if not backend:
                calibrate.assert_called_once_with(5120, 2304, 29, 64, numa=True, rows=(5 if drafts is None else drafts) + 1, topk=6)
            else:
                calibrate.assert_called_once_with(5120, 2304, 16, 64)

    def test_qwen_calibration_retains_mixed_gate_down_formats_and_real_shape(self):
        from fastllm_pytools import cpu_tuning
        self.g.hidden, self.g.intermediate, self.g.topk = 2560, 640, 10
        tensors = [memory.Tensor('blk.0.ffn_gate_exps.weight', (512, 640, 2560), 100, 'gguf:22'),
                   memory.Tensor('blk.0.ffn_up_exps.weight', (512, 640, 2560), 100, 'gguf:22'),
                   memory.Tensor('blk.0.ffn_down_exps.weight', (512, 2560, 640), 70, 'gguf:42')]
        self.assertEqual(auto.standard_moe_calibration_pair(tensors, self.g), (22, 42))
        # A matching arithmetic shape alone must not change an unmeasured
        # model/hardware profile's calibration dispatch.
        for drafts in (0, 3):
            args = self.args('--mtp', str(drafts))
            with patch.object(memory, 'model_inputs', return_value=({}, tensors, self.g)), \
                    patch.object(auto, 'cpu_threads', return_value=60), \
                    patch.dict(os.environ, {}, clear=True), \
                    patch.object(cpu_tuning, 'select_threads', side_effect=RuntimeError('dispatch')) as calibrate:
                with self.assertRaisesRegex(RuntimeError, 'dispatch'):
                    auto.resolve(args, self.gpu.__getitem__, hardware=self.hardware, ram=self.ram, use_numa=True)
            calibrate.assert_called_once_with(2560, 640, 12, 60)

    def test_native_nvfp4_calibration_requires_both_valid_e4m3_scale_shapes(self):
        self.g.hidden, self.g.intermediate = 2560, 640
        tensors = []
        for part, rows, columns in (('gate', 640, 2560), ('down', 2560, 640)):
            name = 'model.layers.0.mlp.experts.0.' + part + '_proj.weight'
            tensors.extend([memory.Tensor(name, (rows, columns//2), rows*columns//2, 'U8'),
                            memory.Tensor(name + '_scale', (rows, columns//16), rows*columns//16, 'F8_E4M3')])
        self.assertEqual(auto.standard_moe_calibration_pair(tensors, self.g), (-1, -1))
        self.assertIsNone(auto.standard_moe_calibration_pair(tensors[:-1], self.g))

    def test_auto_threads_record_linear_calibration(self):
        from fastllm_pytools import cpu_tuning
        self.g.hidden, self.g.intermediate = 2048, 1024
        detail = {'selected': 6, 'method': 'quantized-gemv', 'elapsed_ms': 200}
        with patch.object(cpu_tuning, 'select_threads', return_value=(6, detail)) as calibrate:
            p = self.resolve(self.args())
        calibrate.assert_called_once()
        self.assertEqual(p['threads'], 6)
        self.assertEqual(p['automatic']['cpu_thread_benchmark'], detail)

    def test_v41_packed_fp4_and_exl3_use_native_numa_batches(self):
        from fastllm_pytools import cpu_tuning
        self.g.family, self.g.hidden, self.g.intermediate, self.g.topk = 'deepseek_v41', 5120, 2304, 6
        for kind, scale_kind, block in ((1009, 'F8_E8M0', 32), (-1, 'F8_E4M3', 16), (-6, None, None)):
            tensors = []
            for part, rows, columns in (('w1', 2304, 5120), ('w2', 5120, 2304)):
                name = 'layers.0.ffn.experts.0.' + part + '.weight'
                if scale_kind:
                    tensors.extend([memory.Tensor(name, (rows, columns//2), rows*columns//2, 'I8'),
                                    memory.Tensor(name[:-len('.weight')] + '.scale',
                                                  (rows, columns//block), rows*columns//block, scale_kind)])
                else:
                    tensors.append(memory.Tensor(name, (rows, columns), rows*columns*3//8 + 2*(rows+columns), 'EXL3'))
            for batch, drafts in ((1, 0), (1, 5), (4, 5), (8, 7)):
                args = self.args('--max_batch', str(batch), '--dspark', str(drafts))
                with self.subTest(kind=kind, batch=batch, drafts=drafts), \
                        patch.object(memory, 'model_inputs', return_value=({'model_type': 'deepseek_v41'}, tensors, self.g)), \
                        patch.object(auto, 'cpu_threads', return_value=124), \
                        patch.dict(os.environ, {}, clear=True), \
                        patch.object(cpu_tuning, 'select_threads', side_effect=RuntimeError('dispatch')) as calibrate:
                    with self.assertRaisesRegex(RuntimeError, 'dispatch'):
                        auto.resolve(args, self.gpu.__getitem__, hardware=self.hardware, ram=self.ram, use_numa=True)
                calibrate.assert_called_once_with(5120, 2304, kind, 124,
                                                 numa=True, rows=batch*(drafts+1), topk=6)

    def test_explicit_parameters_override_policy_even_when_equal_to_defaults(self):
        a = self.args('--device', 'cuda:1', '--tp', 'off', '--moe_cuda_cache', '0',
                      '--moe_cpu_cache', '0', '--moe_device_layers', '-1', '--ngram_device', 'cpu',
                      '--chunked_prefill_size', '256', '--threads', '3', '--mtp', '1',
                      '--atype', 'float32', '--kv_cache_dtype', 'float32',
                      '--max_context_length', '8192', '--tokens', '16384', '--max_batch', '2')
        expected = {k: copy.deepcopy(getattr(a, k)) for k in a._auto_explicit}
        p = self.resolve(a)
        for k, value in expected.items():
            self.assertEqual(getattr(a, k), value, k)
        self.assertEqual(set(p['gpu_budget_bytes']), {1})
        self.assertEqual(p['resident_layers'], 0)

    def test_full_residency_when_it_fits(self):
        p = self.resolve(self.args('--device', 'cuda:0'))
        self.assertEqual(p['resident_layers'], self.g.layers)
        self.assertEqual((p['moe_device_layers'], p['moe_cuda_cache']), (0, 0))

    def test_muse_15_packed_weight_costs(self):
        args = self.args("--tokens", "8192")
        args.dtype = auto.muse_weight_dtype({"quant_method": "fractional_q4"})
        self.assertEqual(args.dtype, "bfloat16")
        text = dict(model_type="muse_glimmer_text", num_hidden_layers=52, hidden_size=6656,
                    num_attention_heads=32, num_key_value_heads=2, head_dim=128,
                    intermediate_size=19968, max_position_embeddings=1048576)
        g = memory.geometry(text, "bfloat16", 0)
        key = "model.language_model.layers.0.mlp.down_proj.weight"
        self.assertEqual(auto.muse_weight_dtype({"format": "int-quantized"}), "bfloat16")
        w8 = [memory.Tensor(key, (32, 512), 16384, "I8"),
              memory.Tensor(key + "_scale", (32, 1), 64, "BF16")]
        self.assertEqual(sum(memory.weight_costs(w8, g, args)[1]), 32 * 520)
        self.assertGreater(sum(memory.weight_costs(w8[:1], g, args)[1]), 32 * 520)
        q = [memory.Tensor(key + "_packed", (32, 256), 8192, "U8"),
             memory.Tensor(key + "_scale", (32, 2), 128, "F16"),
             memory.Tensor(key + "_offset", (32, 2), 128, "F16")]
        self.assertEqual(sum(memory.weight_costs(q, g, args)[1]), 64 * 132)
        self.assertGreater(sum(memory.weight_costs(q[:2], g, args)[1]), 64 * 132)
        # Other families and malformed layouts retain conservative conversion budgets.
        self.assertNotIn(q[0].name, memory._packed_fp4_sizes(q, args))
        quant = dict(quant_method="modelopt", quant_algo="MIXED_PRECISION",
                     quantized_layers={"layer": {"quant_algo": "NVFP4", "group_size": 16}})
        self.assertEqual(auto.muse_weight_dtype(quant), "bfloat16")
        nv = [memory.Tensor(key, (32, 256), 8192, "U8"),
              memory.Tensor(key + "_scale", (32, 32), 1024, "F8_E4M3"),
              memory.Tensor(key + "_scale_2", (1,), 4, "F32")]
        self.assertEqual(sum(memory.weight_costs(nv, g, args)[1]), 32 * (32 * 9 + 4) + 4)
        block = dict(type="float", num_bits=8, block_structure=[128, 128])
        self.assertEqual(auto.muse_weight_dtype(dict(config_groups={"block": {"weights": block}})), "fp8_e4m3")
        self.assertEqual(auto.muse_weight_dtype({}), "auto")

    def test_muse_gguf_architecture_uses_native_gqa_geometry(self):
        meta = {"general.architecture": "muse-glimmer", "muse-glimmer.block_count": 52,
                "muse-glimmer.embedding_length": 6656, "muse-glimmer.context_length": 1048576,
                "muse-glimmer.attention.head_count": 32, "muse-glimmer.attention.head_count_kv": 2,
                "muse-glimmer.attention.key_length": 128, "muse-glimmer.feed_forward_length": 19968}
        g = memory.geometry(meta, "bfloat16", 0)
        self.assertEqual((g.family, g.tp_kv_heads, sum(g.kv)), ("muse_glimmer", 2, 52 * 1024))
        args = self.args()
        auto.apply_model_defaults(args, meta)
        self.assertEqual(args.max_batch, 4)
        args.mmproj = "mmproj.gguf"
        vision = [memory.Tensor("v.position_embd.weight", (1024, 128), 262144, "gguf:1"),
                  memory.Tensor("mm.0.weight", (128, 512), 69632, "gguf:8")]
        with patch.object(memory, "inventory", side_effect=[(meta, []), ({}, vision)]):
            _, tensors, _ = memory.model_inputs(args)
        self.assertEqual([t.bytes for t in tensors], [1024 * 128 * 4, 128 * 512 * 2])

    def test_muse_glimmer_dflash2_and_native_kvmem_use_single_cuda(self):
        text = dict(model_type="muse_glimmer_text", num_hidden_layers=52, hidden_size=6656,
                    num_attention_heads=32, num_key_value_heads=2, head_dim=128,
                    intermediate_size=19968, max_position_embeddings=131072, vocab_size=202048)
        target = dict(model_type="muse_glimmer", text_config=text)
        draft = dict(architectures=["DFlash2DraftModel"], hidden_size=6656, vocab_size=202048,
                     num_hidden_layers=5, num_key_value_heads=2, head_dim=128, sliding_window=2048,
                     dflash_config=dict(block_size=16, target_layer_ids=[1, 13, 25, 37, 49]))
        tensors = [memory.Tensor("model.language_model.layers.0.self_attn.q_proj.weight",
                                 (4096, 6656), 4096 * 6656 * 2, "BF16")]
        sidecar = [memory.Tensor("fc.weight", (6656, 33280), 6656 * 33280 * 2, "BF16")]
        for flags in (["--kvmem", "4096"], ["--draft", "draft"],
                      ["--draft", "draft", "--kvmem", "4096"]):
            args = self.args("--tokens", "8192", *flags)
            if "--draft" in flags:
                args.speculative_algorithm = "dflash"
                args.speculative_num_draft_tokens = 4
            env = {"FASTLLM_CUDA_GRAPH": "off"} if "--draft" in flags else {}
            with self.subTest(flags=flags), patch.dict(os.environ, env, clear=True), \
                    patch.object(memory, "inventory", side_effect=[(target, tensors), (draft, sidecar)]), \
                    redirect_stdout(io.StringIO()):
                auto.apply_model_defaults(args, target)
                plan = auto.resolve(args, self.gpu.__getitem__, hardware=self.hardware,
                                    ram=self.ram, use_numa=True)
                self.assertEqual((args.atype, args.kv_cache_dtype, args.max_batch), ("bfloat16", "bfloat16", 4))
                self.assertEqual(len(plan["gpu_budget_bytes"]), 1)
                self.assertEqual(args.tp, "off")
                self.assertEqual(bool(args.kvmem), "--kvmem" in flags)
                self.assertNotIn("mtp_verify_cuda_graph", plan["automatic"])
                self.assertNotIn("FASTLLM_QWEN35_MTP_VERIFY_CUDA_GRAPH", os.environ)
                if "--draft" in flags:
                    self.assertFalse(plan["automatic"]["cuda_graph"])

    def test_muse_glimmer_fp8_tp_uses_text_geometry_and_lazily_budgets_vision(self):
        metadata = dict(model_type="muse_glimmer", text_config=dict(
            model_type="muse_glimmer_text", num_hidden_layers=52, hidden_size=6656,
            num_attention_heads=32, num_key_value_heads=2, head_dim=128,
            intermediate_size=19968, max_position_embeddings=131072))
        prefix = "model.language_model.layers.0.self_attn.q_proj"
        weight = memory.Tensor(prefix + ".weight", (4096, 6656), 4096 * 6656, "F8_E4M3")
        scale = memory.Tensor(prefix + ".weight_scale", (32, 52), 32 * 52 * 4, "F32")
        vision = memory.Tensor("model.vision_tower.proj.weight", (128, 128), 32768, "BF16")
        tensors = [weight, scale, vision]
        g = memory.geometry(metadata, "bfloat16", 0)
        self.assertEqual(sum(g.kv), 52 * 2 * 128 * 2 * 2)
        self.assertEqual(g.tp_kv_heads, 2)
        with self.assertRaises(ValueError):
            memory.geometry(metadata, "bfloat16", 1)
        args = self.args("--tokens", "8192")
        with patch.object(memory, "inventory", return_value=(metadata, tensors)), \
                patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            auto.apply_model_defaults(args, metadata)
            plan = auto.resolve(args, self.gpu.__getitem__, hardware=self.hardware, ram=self.ram, use_numa=True)
        self.assertEqual((args.atype, args.kv_cache_dtype), ("bfloat16", "bfloat16"))
        self.assertEqual((args.tp, args.max_batch, args.mtp), ("cuda:0,1", 4, 0))
        self.assertTrue(args.cuda_embedding)
        self.assertEqual(plan["max_context_length"], 8192)
        costs = memory.weight_costs(tensors, g, args)
        self.assertEqual(sum(costs[1]), weight.bytes + scale.bytes)
        self.assertEqual(costs[3], vision.bytes)

    def test_dense_qwen3_uses_real_gqa_geometry_and_budgets_a_tied_output_head(self):
        metadata = dict(model_type="qwen3", num_hidden_layers=28, hidden_size=1024,
                        num_attention_heads=16, num_key_value_heads=8, head_dim=128,
                        intermediate_size=3072, max_position_embeddings=40960)
        g = memory.geometry(metadata, "float16", 0)
        self.assertEqual(sum(g.kv), 28 * 8 * 128 * 2 * 2)
        self.assertEqual(g.attention_score_heads, 16)
        embedding = memory.Tensor("model.embed_tokens.weight", (151936, 1024), 151936 * 1024 * 2, "BF16")
        tensors = [embedding, memory.Tensor("model.layers.0.mlp.up_proj.weight", (3072, 1024), GiB, "BF16")]
        a = self.args()
        with patch.object(memory, 'inventory', return_value=(metadata, tensors)), \
                patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            p = auto.resolve(a, self.gpu.__getitem__, hardware=self.hardware, ram=self.ram, use_numa=True)
            self.assertEqual(os.environ['FASTLLM_CUDA_GRAPH'], '0')
            self.assertFalse(p['automatic']['cuda_graph'])
        self.assertEqual((a.max_context_length, a.moe_device_layers, a.moe_cuda_cache, a.moe_cpu_cache),
                         (40960, 0, 0, 0))
        costs = memory.weight_costs(tensors, g, a)
        self.assertEqual(sum(costs[0]), 0)
        self.assertGreaterEqual(costs[2], 2 * embedding.bytes)
        self.assertLessEqual(p['host_estimated_bytes'], p['host_budget_bytes'])
        for d in p['gpu_budget_bytes']:
            self.assertLessEqual(p['gpu_estimated_bytes'][d], p['gpu_budget_bytes'][d])
        for mtp, dspark in ((1, 0), (0, 7)):
            with self.assertRaises(ValueError):
                memory.geometry(metadata, "float16", mtp, dspark)
        with patch.object(memory, 'inventory', return_value=(metadata, tensors)), \
                patch.dict(os.environ, {'FASTLLM_CUDA_GRAPH': '1'}, clear=True), redirect_stdout(io.StringIO()):
            p = auto.resolve(self.args(), self.gpu.__getitem__, hardware=self.hardware, ram=self.ram, use_numa=True)
            self.assertEqual(os.environ['FASTLLM_CUDA_GRAPH'], '1')
            self.assertTrue(p['automatic']['cuda_graph'])

    def test_sensenova_loop_counts_cache_per_visit_and_keeps_explicit_batch(self):
        config = dict(model_type='qwen3_5_text', num_hidden_layers=4, hidden_size=512,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=128,
                      intermediate_size=1024, max_position_embeddings=4096,
                      linear_num_key_heads=2, linear_num_value_heads=4,
                      linear_key_head_dim=32, linear_value_head_dim=64,
                      linear_conv_kernel_dim=4, mtp_num_hidden_layers=1,
                      layer_types=['full_attention', 'linear_attention'] * 2)
        metadata = dict(model_type='sensenova_loop', text_config=config,
                        loop_settings=dict(start=1, end=3, eval_count=2))
        kv = 2 * 128 * 2 * 2
        gdn = 4 * (4 * 32 * 64 + (2 * 2 * 32 + 4 * 64) * 4)
        geometry = memory.geometry(metadata, 'bfloat16', 2)
        self.assertEqual(geometry.kv, [kv, 0, 2 * kv, 0, kv])
        self.assertEqual(geometry.state[:4], [0, 6 * gdn, 0, 3 * gdn])
        for args, batch in ((self.args(), 1), (self.args('--max_batch', '8'), 8)):
            auto.apply_model_defaults(args, metadata)
            self.assertEqual((args.max_batch, args.cuda_embedding, args.mtp), (batch, True, 0))

    def test_qwen35_auto_uses_embedded_mtp_tp_and_native_context(self):
        config = dict(model_type='qwen3_5_text', num_hidden_layers=64, hidden_size=5120,
                      num_attention_heads=24, num_key_value_heads=4, head_dim=256,
                      intermediate_size=17408, max_position_embeddings=262144,
                      layer_types=['linear_attention'] * 3 + ['full_attention'] * 1)
        config['layer_types'] *= 16
        config.update(linear_num_key_heads=16, linear_num_value_heads=48,
                      linear_key_head_dim=128, linear_value_head_dim=128,
                      linear_conv_kernel_dim=4, mtp_num_hidden_layers=1)
        metadata = {'model_type': 'qwen3_5', 'text_config': config}
        geometry = memory.geometry(metadata, 'float16', 5)
        self.assertEqual((len(geometry.kv), sum(bool(x) for x in geometry.kv[:64])), (65, 16))
        self.assertEqual(geometry.kv[3], 4096)
        self.assertGreater(geometry.state[0], 0)
        costs = ([0] * 65, [300 << 20] * 65, 3 * GiB, 4 * GiB, GiB, False)
        gpu = {d: {'total': 72 * GiB, 'free': 72 * GiB} for d in (0, 1)}
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'mtp.safetensors').write_bytes(b'draft')
            a = self.args()
            a.path = directory
            a.dtype = 'fp8_e4m3'
            with patch.object(memory, 'model_inputs', return_value=(metadata, [], geometry)), \
                    patch.object(memory, 'weight_costs', return_value=costs), \
                    patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                result = auto.resolve(a, gpu.__getitem__, hardware=self.hardware,
                                      ram={'total': 256 * GiB, 'available': 256 * GiB},
                                      use_numa=True)
                self.assertNotIn('FASTLLM_QWEN35_MTP_VERIFY_CUDA_GRAPH', os.environ)
            self.assertEqual((a.tp, a.max_batch, a.max_context_length, a.tokens, a.mtp),
                             ('cuda:0,1', 4, 262144, 1048576, 5))
            self.assertTrue(a.cuda_embedding)
            self.assertEqual(result['mode'], 'tp')
            self.assertTrue(result['automatic']['mtp_verify_cuda_graph'])

            opt_out = self.args('--mtp', '0', '--max_batch', '2', '--max_context_length', '65536')
            opt_out.path = directory
            opt_out_costs = (costs[0][:-1], costs[1][:-1], *costs[2:])
            with patch.object(memory, 'model_inputs', return_value=(metadata, [], geometry)), \
                    patch.object(memory, 'weight_costs', return_value=opt_out_costs), \
                    patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                auto.resolve(opt_out, gpu.__getitem__, hardware=self.hardware,
                             ram={'total': 256 * GiB, 'available': 256 * GiB}, use_numa=True)
            self.assertEqual((opt_out.mtp, opt_out.max_batch, opt_out.max_context_length),
                             (0, 2, 65536))

            constrained = self.args()
            constrained.path = directory
            smaller = {d: {'total': 44 * GiB, 'free': 44 * GiB} for d in (0, 1)}
            with patch.object(memory, 'model_inputs', return_value=(metadata, [], geometry)), \
                    patch.object(memory, 'weight_costs', return_value=costs), \
                    patch.dict(os.environ, {'FASTLLM_QWEN35_MTP_VERIFY_CUDA_GRAPH': '0'}, clear=True), redirect_stdout(io.StringIO()):
                fallback = auto.resolve(constrained, smaller.__getitem__, hardware=self.hardware,
                                        ram={'total': 256 * GiB, 'available': 256 * GiB}, use_numa=True)
            self.assertFalse(fallback['automatic']['mtp_verify_cuda_graph'])
            self.assertTrue(4096 <= constrained.max_context_length < 262144)
            self.assertEqual(constrained.tokens, 4 * constrained.max_context_length)

    def test_hybrid_prefers_cache_and_keeps_per_device_headroom(self):
        self.g.experts = 256
        self.costs = ([4 * GiB] * 4, [1 << 20] * 4, 1 << 20, 0, GiB, False)
        self.gpu[1]['free'] -= GiB
        a = self.args('--device', 'cudapp=2')
        p = self.resolve(a)
        self.assertEqual(p['resident_layers'], 0)
        cache = p['moe_cuda_cache_per_device']
        self.assertEqual(cache[0] - cache[1], GiB)
        self.assertEqual(a.moe_cuda_cache, max(cache.values()))
        for d in cache:
            self.assertLessEqual(p['gpu_estimated_bytes'][d], p['gpu_budget_bytes'][d])
            self.assertGreaterEqual(self.gpu[d]['free'] - p['gpu_budget_bytes'][d],
                                    self.gpu[d]['total'] * .099)
        # Explicit cache sizes still mean the same amount on every device.
        explicit = self.resolve(self.args('--device', 'cudapp=2', '--moe_cuda_cache', '1g'))
        self.assertNotIn('moe_cuda_cache_per_device', explicit)
        tp = self.resolve(self.args('--tp', '2'))
        self.assertNotIn('moe_cuda_cache_per_device', tp)

    def test_partial_residency_remains_a_host_capacity_fallback(self):
        self.costs = ([4 * GiB] * 4, [1 << 20] * 4, 1 << 20, 0, GiB, False)
        self.ram = dict(total=16 * GiB, available=16 * GiB)
        p = self.resolve(self.args('--device', 'cudapp=2'))
        self.assertEqual(p['moe_device'], 'numa')
        self.assertGreater(p['resident_layers'], 0)
        self.assertLess(p['resident_layers'], self.g.layers)
        self.assertLessEqual(p['host_estimated_bytes'], p['host_budget_bytes'])

    def test_insufficient_memory_does_not_modify_request(self):
        a = self.args('--moe_cuda_cache', '100g')
        before = vars(a).copy()
        with self.assertRaises(ValueError):
            self.resolve(a)
        self.assertEqual(vars(a), before)

    def test_disk_experts_are_a_capacity_fallback(self):
        self.costs = ([4 * GiB] * 4, [1 << 20] * 4, 1 << 20, 0, GiB, False)
        self.gpu = {d: {'total': 3 * GiB, 'free': 3 * GiB} for d in (0, 1)}
        self.ram = {'total': 8 * GiB, 'available': 8 * GiB}
        a = self.args()
        p = self.resolve(a)
        self.assertEqual(a.moe_device, 'disk')
        self.assertLessEqual(p['host_estimated_bytes'], p['host_budget_bytes'])
        self.assertGreaterEqual(a.moe_cpu_cache, 0)

    def test_default_capacity_covers_explicit_batch_without_lowering_precision(self):
        a = self.args('--max_batch', '4', '--max_context_length', '8192', '--kv_cache_dtype', 'fp8_e4m3')
        self.resolve(a)
        self.assertEqual((a.max_batch, a.max_context_length, a.tokens, a.kv_cache_dtype), (4, 8192, 32768, 'fp8_e4m3'))

    def test_forced_draft_residency_preserves_capacity_error_before_disk_fallback(self):
        self.g.family = 'deepseek_v41'
        seen = []
        def reject(trial, *unused, **kw):
            seen.append(trial.moe_device)
            raise ValueError('complete draft exceeds device budget')
        with patch.object(memory, 'plan', side_effect=reject):
            with self.assertRaisesRegex(ValueError, 'complete draft exceeds device budget'):
                self.resolve(self.args('--draft-gpu-resident', '1'))
        self.assertIn('numa', seen)
        self.assertNotIn('disk', seen)

    def test_unequal_expert_layers_use_weighted_pp_before_disk(self):
        self.g.family = 'deepseek_v41'
        self.g.layers = 6
        self.g.kv = [1024] * 6
        self.g.state = [1 << 20] * 6
        self.costs = ([GiB] * 3 + [2 * GiB] * 3, [1 << 20] * 6, 0, 0, 2 * GiB, False)
        self.gpu = {d: dict(total=4 * GiB, free=4 * GiB) for d in range(3)}
        info = {d: self.hardware[0][0].copy() for d in self.gpu}
        self.hardware = info, {(a, b): True for a in info for b in info}
        self.ram = dict(total=7 * GiB, available=7 * GiB)
        p = self.resolve(self.args('--max_context_length', '4096'))
        self.assertEqual(p['moe_device'], 'numa')
        self.assertEqual(p['mode'], 'pp')
        self.assertEqual(p['resident_layers'], 5)
        self.assertEqual(p['device'], "{'cuda:0': 2, 'cuda:1': 2, 'cuda:2': 1}")
        self.assertEqual(p['moe_cpu_cache'], 0)
        # An explicit layout must not silently become a different partition.
        fixed = self.resolve(self.args('--max_context_length', '4096', '--device', 'cudapp=0,1,2'))
        self.assertEqual(fixed['device'], 'cudapp=0,1,2')
        self.assertEqual(fixed['moe_device'], 'disk')

    def test_v41_shared_cpu_and_numa_have_identical_capacity_plans(self):
        self.g.family = 'deepseek_v41'
        self.g.experts = 128
        self.g.gguf_expert_bytes = {i: 2 * GiB // 128 for i in range(4)}
        self.costs = ([2 * GiB] * 4, [1 << 20] * 4, 1 << 20, 1 << 20, 2 * GiB, False)
        self.gpu = {d: dict(total=6 * GiB, free=6 * GiB) for d in (0, 1)}
        self.ram = dict(total=int(12.5 * GiB), available=int(12.5 * GiB))
        plans = [self.resolve(self.args('--max_context_length', '4096', '--moe_device', backend))
                 for backend in ('cpu', 'numa')]
        for p in plans:
            self.assertGreater(p['moe_cuda_cache'], 0)
            self.assertEqual(p['expert_transport_bytes_per_device'], 96 * (2 * GiB // 128) + 272 * (1 << 20))
            self.assertLessEqual(p['host_estimated_bytes'], p['host_budget_bytes'])
        for key in ('device', 'mode', 'resident_layers', 'chunked_prefill_size',
                    'moe_cuda_cache', 'host_estimated_bytes', 'gpu_estimated_bytes'):
            self.assertEqual(plans[0][key], plans[1][key], key)
        legacy = self.resolve(self.args('--max_context_length', '4096'), use_numa=False)
        self.assertEqual(legacy['moe_device'], 'cpu')
        self.assertEqual(legacy['moe_cuda_cache'], 0)
        self.assertEqual(legacy['expert_transport_bytes_per_device'], 0)

    def test_v41_capacity_fallback_does_not_change_other_families(self):
        for family in ('qwen3', 'qwen4', 'glm5'):
            with self.subTest(family=family):
                self.g.family = family
                backends = []
                original = memory.prepare
                def prepare(a, *rest, **kwargs):
                    backends.append(a.moe_device)
                    if a.moe_device == 'numa':
                        raise ValueError('Force existing disk fallback')
                    return original(a, *rest, **kwargs)
                with patch.object(memory, 'prepare', side_effect=prepare), \
                        patch.object(auto, 'capacity_pp_topologies') as weighted:
                    p = self.resolve(self.args())
                self.assertEqual(set(backends), {'numa', 'disk'})
                self.assertEqual(p['moe_device'], 'disk')
                self.assertNotIn('cuda_slab', p)
                weighted.assert_not_called()

    def test_shared_cpu_models_use_the_numa_cache_capacity_policy(self):
        for family in ('qwen4', 'glm5'):
            with self.subTest(family=family):
                self.g.family, self.g.experts = family, 128
                self.costs = ([8 * GiB] * 4, [1 << 20] * 4, 1 << 20, 1 << 20, 8 * GiB, False)
                self.ram = dict(total=128 * GiB, available=128 * GiB)
                plans = [self.resolve(self.args('--moe_device', backend))
                         for backend in ('cpu', 'numa')]
                self.assertGreater(plans[0]['moe_cuda_cache'], 0)
                for key in ('mode', 'resident_layers', 'chunked_prefill_size',
                            'moe_cuda_cache', 'host_estimated_bytes', 'gpu_estimated_bytes'):
                    self.assertEqual(plans[0][key], plans[1][key], key)
                legacy = self.resolve(self.args('--moe_device', 'cpu'), use_numa=False)
                if family == 'glm5':
                    self.assertEqual(legacy['moe_cuda_cache'], 0)

    def test_capacity_pp_ratios_are_unique_after_normalization(self):
        layouts = [('cudapp=0,1', 'off', 'pp', {0: 1, 1: 1})]
        mappings = [mapping for _, _, _, mapping in
                    auto.capacity_pp_topologies(self.g, self.costs, layouts, self.gpu)]
        self.assertNotIn({0: 1, 1: 1}, mappings)
        self.assertEqual(len(mappings), len({tuple(m.items()) for m in mappings}))

    def test_resident_qwen4_measures_kv_up_to_native_or_1m_unless_explicit(self):
        for native, options, window, tokens in [
                (2097152, (), 1048576, -1), (262144, (), 262144, -1),
                (262144, ('--tokens', '16384'), 16384, 16384),
                (262144, ('--max_context_length', '65536'), 65536, 65536)]:
            with self.subTest(native=native, options=options):
                self.g.context = native
                a = self.args(*options)
                p = self.resolve(a)
                self.assertEqual((a.max_context_length, a.tokens), (window, tokens))
                if tokens == -1:
                    self.assertEqual(p['resident_layers'], self.g.layers)
                    self.assertLess(p['planning_tokens'], window)
                self.assertIsNone(a.kvmem)
                self.assertFalse(p['automatic']['kv_streaming'])

    def test_qwen4_auto_window_reaches_runtime_as_a_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{"model_type":"qwen4_exp"}')
            for explicit in (False, True):
                with self.subTest(explicit=explicit):
                    options = ['--max_context_length', '1048576'] if explicit else []
                    args = make_normal_parser('test').parse_args([directory, '--auto', *options])
                    runtime = MagicMock()
                    model = runtime.model.return_value
                    model.get_max_input_len.return_value = 1048576
                    model.get_kv_cache_token_limit.return_value = 200000
                    model.get_max_batch.return_value = 1

                    def plan(a, query):
                        a.device, a.tp, a.moe_device = 'cuda:0', 'off', 'numa'
                        a.max_batch, a.max_context_length = 1, 1048576
                        a.tokens = 1048576 if explicit else -1
                        return {'family': 'qwen4', 'tokens': a.tokens, 'automatic': {'cuda_graph': True}}

                    with patch.object(auto, 'resolve', side_effect=plan), \
                            patch.dict(sys.modules, {'ftllm': types.SimpleNamespace(llm=runtime)}), \
                            patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                        make_normal_llm_model(args)
                    self.assertEqual(runtime.model.call_args.kwargs['max_context_length'],
                                     1048576 if explicit else -1)
                    if explicit:
                        model.set_max_context_length.assert_not_called()
                    else:
                        self.assertEqual([c.args for c in model.set_max_context_length.call_args_list],
                                         [(1048576,), (200000,)])

    def test_deepseek_1m_target_respects_native_window_and_explicit_capacity(self):
        self.g.family, self.g.context = 'deepseek_v41', 2097152
        self.gpu = {0: dict(total=64 * GiB, free=64 * GiB)}
        self.hardware = ({0: self.hardware[0][0]}, {(0, 0): True})
        self.ram = dict(total=128 * GiB, available=128 * GiB)
        for options, expected in [((), 1048576), (('--tokens', '65536'), 65536),
                                  (('--max_context_length', '131072'), 131072)]:
            with self.subTest(options=options):
                a = self.args(*options)
                self.resolve(a)
                self.assertEqual((a.max_context_length, a.tokens), (expected, expected))
        self.g.context = 262144
        a = self.args()
        self.resolve(a)
        self.assertEqual(a.max_context_length, 262144)

    def test_deepseek_auto_packs_native_kv_and_respects_explicit_storage(self):
        self.g.family = 'deepseek_v41'
        md = {'model_type': 'deepseek_v41', 'head_dim': 512, 'index_head_dim': 128}
        for flag, expected in [(None, 'fp4'), ('float16', 'float16'),
                               ('fp4_e2m1', 'fp4_e2m1'), ('auto', 'auto')]:
            with self.subTest(flag=flag), \
                    patch.object(memory, 'model_inputs', return_value=(md, [], self.g)), \
                    patch.object(memory, 'geometry', return_value=self.g) as geometry, \
                    patch.object(memory, 'weight_costs', return_value=self.costs), \
                    patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                a = self.args(*(['--kv_cache_dtype', flag] if flag else []))
                p = auto.resolve(a, self.gpu.__getitem__, hardware=self.hardware,
                                 ram=self.ram, use_numa=True)
                self.assertEqual(a.kv_cache_dtype, expected)
                self.assertEqual(p['kv_cache_dtype'], expected)
                self.assertEqual(geometry.call_args.args[1], expected)

    def test_lossless_kv_default_checks_native_debug_flag_and_geometry(self):
        self.g.family = 'deepseek_v41'
        md = {'text_config': {'head_dim': 512, 'index_head_dim': 128}}
        for flag, expected in [('', 'fp4'), ('0', 'fp4'), ('1', 'float16'),
                               ('false', 'float16'), ('off', 'float16')]:
            with patch.dict(os.environ, {'FASTLLM_DSV41_DISABLE_FAKE_QUANT': flag}, clear=True):
                self.assertEqual(auto.default_kv_dtype(self.g, md), expected)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(auto.default_kv_dtype(self.g, {'head_dim': 513, 'index_head_dim': 128}), 'float16')
            self.assertEqual(auto.default_kv_dtype(self.g, {'head_dim': None, 'index_head_dim': 128}), 'float16')
            self.g.family = 'qwen4'
            self.assertEqual(auto.default_kv_dtype(self.g, md), 'float16')
            self.assertEqual(auto.default_kv_dtype(self.g, {'text_config': None}), 'float16')

    def test_deepseek_auto_defaults_allow_explicit_opt_out_and_leave_other_models_alone(self):
        md = {'model_type': 'deepseek_v41', 'text_config': {'model_type': 'deepseek_v41_text'}}
        for options, drafts, fast in [((), 5, True), (('--dspark', '0'), 0, True),
                                     (('--speculative_algorithm', 'off'), 0, True),
                                     (('--mtp', '0'), 0, True),
                                     (('--dspark', '3', '--no-fast-prefill'), 3, False)]:
            a = self.args(*options)
            auto.apply_model_defaults(a, md)
            self.assertEqual((a.dspark, a.fast_prefill), (drafts, fast))
            self.assertEqual(a.speculative_dspark_confidence_threshold, 0.0)
        for family in ('qwen4_exp', 'glm5_next'):
            a = self.args()
            auto.apply_model_defaults(a, {'model_type': family})
            self.assertEqual((a.dspark, a.fast_prefill), (0, False))
            self.assertEqual(a.speculative_dspark_confidence_threshold, .5)
        a = make_normal_parser('test').parse_args(['model'])
        auto.apply_model_defaults(a, md)
        self.assertEqual((a.dspark, a.fast_prefill), (0, False))
        self.assertEqual(a.speculative_dspark_confidence_threshold, .5)

    def test_deepseek_auto_defaults_reach_planner_and_runtime_with_cli_json_precedence(self):
        cases = [({}, [], 5, True, 0),
                 ({}, ['--dspark', '5'], 5, True, 0),
                 ({}, ['--dspark', '3', '--speculative_dspark_confidence_threshold', '.2'], 3, True, .2),
                 ({'speculative_dspark_confidence_threshold': .5}, [], 5, True, .5),
                 ({'speculative_dspark_confidence_threshold': .5},
                  ['--speculative-dspark-confidence-threshold', '0'], 5, True, 0),
                 ({'speculative_dspark_confidence_threshold': 0},
                  ['--speculative_dspark_confidence_threshold', '.5'], 5, True, .5),
                 ({}, ['--speculative_algorithm', 'off', '--no_fast_prefill'], 0, False, 0),
                 ({'dspark': 0, 'fast_prefill': False}, [], 0, False, 0),
                 ({'dspark': 0, 'fast_prefill': False}, ['--dspark', '7', '--fast_prefill'], 7, True, 0)]
        for saved, cli, drafts, fast, threshold in cases:
            with self.subTest(saved=saved, cli=cli), tempfile.TemporaryDirectory() as d:
                Path(d, 'config.json').write_text(json.dumps({'model_type': 'deepseek_v41',
                    'text_config': {'model_type': 'deepseek_v41_text', 'dspark_block_size': 5,
                                    'dspark_target_layer_ids': [2, 3], 'dspark_noise_token_id': 100}}))
                cfg = Path(d, 'serve.json')
                cfg.write_text(json.dumps({'path': d, 'auto': True, **saved}))
                a = make_normal_parser('test').parse_args([str(cfg), *cli])
                runtime = MagicMock()
                model = runtime.model.return_value
                model.get_max_input_len.return_value = 1048576
                model.get_max_batch.return_value = 1
                def resolve(a, query):
                    self.assertEqual((a.dspark, a.fast_prefill), (drafts, fast))
                    self.assertEqual(os.environ.get('FASTLLM_DSPARK_TOKENS'), str(drafts) if drafts else None)
                    if drafts:
                        self.assertEqual(float(os.environ['FASTLLM_DSPARK_CONFIDENCE_THRESHOLD']), threshold)
                    a.device, a.tp, a.moe_device = 'cuda:0', 'off', 'numa'
                    a.threads, a.tokens, a.max_context_length, a.max_batch = 64, 1048576, 1048576, 1
                    a.chunked_prefill_size, a.moe_cuda_cache = 4096, GiB
                    return {'automatic': {'cuda_graph': True}}
                def load(*unused, **kwargs):
                    self.assertEqual(os.environ['FASTLLM_DSV41_DECODER_SWA_BOUNDED_REPLAY'], '1' if fast else '0')
                    runtime.set_cuda_graph.assert_called_once_with(True)
                    return model
                runtime.model.side_effect = load
                with patch.object(auto, 'resolve', side_effect=resolve), \
                        patch.dict(sys.modules, {'ftllm': types.SimpleNamespace(llm=runtime)}), \
                        patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                    self.assertIs(make_normal_llm_model(a), model)

    def test_muse_gguf_draft_has_distinct_dispatch_and_capture_boundaries(self):
        class Planned(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory, 'muse.gguf')
            draft = Path(directory, 'dflash.gguf')
            target.touch()
            draft.touch()
            args = make_normal_parser("test").parse_args(
                [str(target), "--auto", "--draft", str(draft), "--draft_tokens", "7"])
            draft_meta = {'general.architecture': 'dflash', 'dflash.block_size': 16,
                          'dflash.conv_kernel_size': 2, 'dflash.selector_rank': 32,
                          'dflash.embedding_length': 256, 'dflash.block_count': 1,
                          'dflash.attention.head_count_kv': 1, 'dflash.attention.key_length': 128,
                          'dflash.attention.sliding_window': 64, 'dflash.target_layers': [1]}
            config = {'model_type': 'muse_glimmer', 'gguf_architecture': 'muse-glimmer',
                      'architectures': ['MuseGlimmerForConditionalGeneration']}

            def resolve(opts, query):
                self.assertEqual(opts.speculative_algorithm, "dflash")
                self.assertEqual(os.environ['FASTLLM_DFLASH_MODEL_PATH'], str(draft))
                self.assertEqual(os.environ['FASTLLM_DFLASH_BLOCK_SIZE'], '8')
                self.assertNotIn('FASTLLM_DSPARK_TOKENS', os.environ)
                raise Planned

            with patch('fastllm_pytools.util.read_gguf_metadata', return_value=draft_meta), \
                    patch('fastllm_pytools.util.read_gguf_tensor_names', return_value={'fc.weight', 'selector_hidden.weight'}), \
                    patch('fastllm_pytools.util.get_gguf_model_config', return_value=config), \
                    patch.object(auto, 'resolve', side_effect=resolve), \
                    patch.dict(sys.modules, {'ftllm': types.SimpleNamespace(llm=MagicMock())}), \
                    patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                with self.assertRaises(Planned):
                    make_normal_llm_model(args)
            tables = [memory.Tensor(name + ".weight", (256, 32), 8192, "gguf:8")
                      for name in ('selector_predecessor', 'selector_successor')]
            adapted = memory._muse_gguf_draft(draft_meta, tables)
            self.assertEqual(adapted["dflash_config"]["target_layer_ids"], [0])
            with self.assertRaises(ValueError):
                memory._muse_gguf_draft(draft_meta, tables[:1])
        weights = list(tables)
        for name, kind in (("ffn_up", 8), ("ffn_gate", 8), ("ffn_down", 8), ("attn_q", 8),
                           ("attn_output", 40), ("attn_norm", 1)):
            shape = (256,) if name == "attn_norm" else (256, 256)
            weights.append(memory.Tensor("blk.0.%s.weight" % name, shape, 32768, "gguf:%d" % kind))
        sizes = memory._muse_gguf_draft_sizes(weights)
        self.assertEqual(sizes["selector_predecessor.weight"], 16384)
        self.assertEqual(sizes["blk.0.ffn_up.weight"], 32768)
        self.assertEqual(sizes["blk.0.attn_q.weight"], 131072)
        self.assertEqual(sizes["blk.0.attn_output.weight"], 32768 + 4 * 256)
        self.assertEqual(sizes["blk.0.attn_norm.weight"], 1024)
        weights[2] = memory.Tensor("blk.0.ffn_up.weight", (256, 256), 40000, "gguf:12")
        sizes = memory._muse_gguf_draft_sizes(weights)
        self.assertEqual(sizes["blk.0.ffn_up.weight"], 131072)
        self.assertEqual(sizes["blk.0.ffn_gate.weight"], 131072)

    def test_deepseek_gguf_auto_threshold_reaches_external_draft_runtime(self):
        class Planned(Exception):
            pass

        for cli, threshold in [([], 0), (['--speculative-dspark-confidence-threshold', '.5'], .5)]:
            with self.subTest(cli=cli), tempfile.TemporaryDirectory() as d:
                target, draft = Path(d, 'target.gguf'), Path(d, 'draft.gguf')
                target.touch()
                draft.touch()
                a = make_normal_parser('test').parse_args(
                    [str(target), '--auto', '--draft', str(draft), '--draft_tokens', '5', *cli])
                config = {'model_type': 'deepseek_v41', 'gguf_architecture': 'deepseek41'}
                draft_config = {'dspark_block_size': 5, 'dspark_target_layer_ids': [2, 3],
                                'dspark_noise_token_id': 100}

                def resolve(args, query):
                    self.assertEqual(args.dspark, 5)
                    self.assertEqual(args.speculative_algorithm, 'dspark')
                    self.assertEqual(args.speculative_dspark_confidence_threshold, threshold)
                    self.assertEqual(os.environ['FASTLLM_DSPARK_TOKENS'], '5')
                    self.assertEqual(args.speculative_draft_model_path, str(draft))
                    self.assertEqual(float(os.environ['FASTLLM_DSPARK_CONFIDENCE_THRESHOLD']), threshold)
                    raise Planned

                with patch('fastllm_pytools.util.read_gguf_metadata',
                           return_value={'general.architecture': 'dflash', 'dflash.block_size': 5}), \
                        patch('fastllm_pytools.util.read_gguf_tensor_names', return_value=set()), \
                        patch('fastllm_pytools.util.get_gguf_model_config', return_value=config), \
                        patch('fastllm_pytools.deepseek_v41_gguf.dspark_config', return_value=draft_config), \
                        patch.object(auto, 'resolve', side_effect=resolve), \
                        patch.dict(sys.modules, {'ftllm': types.SimpleNamespace(llm=MagicMock())}), \
                        patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                    with self.assertRaises(Planned):
                        make_normal_llm_model(a)

    def streaming_fixture(self):
        self.g.context = 262144
        self.g.kv = [8320] * 4
        self.g.streamed_kv = [8192] * 4
        self.gpu = {d: {'total': 3 * GiB, 'free': 3 * GiB} for d in (0, 1)}

    def streaming_args(self, *options):
        return self.args('--prefix_cache', 'false', '--cache_history', 'false', *options)

    def test_explicit_kvmem_dflash_uses_single_numa_or_resident_tp2(self):
        self.streaming_fixture()
        self.gpu = {d: dict(total=5 * GiB, free=5 * GiB) for d in (0, 1)}
        self.g.dflash = memory.DFlashBudget(128 << 20, 8, 8, 2, 2, 16, 128, 128)
        self.g.tp_kv_heads = 2
        options = ('--kvmem', '4096', '--draft', 'draft', '--speculative_algorithm', 'dflash',
                   '--max_batch', '4', '--tokens', '131072', '--chunked_prefill_size', '256')
        one = self.args(*options, '--device', 'cuda:0')
        one.cache_history = 'true'  # MoE default, never requested by the user.
        single = self.resolve(one)
        self.assertEqual((one.moe_device, one.cache_history, one.prefix_cache), ('numa', 'false', ''))
        self.assertLess(single['resident_layers'], self.g.layers)
        two = self.args(*options)
        dual = self.resolve(two)
        self.assertEqual((dual['mode'], dual['resident_layers'], two.moe_device_layers), ('tp', 4, 0))
        for args, plan in [(one, single), (two, dual)]:
            self.assertEqual((args.max_batch, args.tokens), (4, 131072))
            self.assertEqual(plan['dflash']['draft_tokens'], 7)
            self.assertTrue(plan['automatic']['kv_streaming'])
            self.assertEqual(json.loads(args.kvmem), plan['kvmem'])
            self.assertEqual(plan['kvmem'], dict(resident_tokens=4096, max_tokens=131072,
                                                 prefill_tokens=256, host_mib=5122))
            self.assertLessEqual(plan['host_estimated_bytes'], plan['host_budget_bytes'])
            for d, used in plan['gpu_estimated_bytes'].items():
                self.assertLessEqual(used, plan['gpu_budget_bytes'][d])

    def test_kvmem_grows_one_window_without_multiplying_the_pool(self):
        self.streaming_fixture()
        self.gpu = {d: dict(total=10 * GiB, free=10 * GiB) for d in (0, 1)}
        self.g.dflash = memory.DFlashBudget(128 << 20, 8, 8, 2, 2, 16, 128, 128)
        self.g.tp_kv_heads = 2
        self.g.qsa_budget = 2048
        options = ('--kvmem', '4096', '--draft', 'draft', '--speculative_algorithm', 'dflash')
        a = self.args(*options)
        plan = self.resolve(a)
        self.assertEqual((plan['mode'], plan['resident_layers'], a.max_batch), ('tp', 4, 4))
        self.assertEqual((a.max_context_length, a.tokens), (262144, 393216))
        # With no private forks to budget, the old shared capacity remains available.
        uncached = self.args(*options, '--prefix_cache', 'false')
        self.resolve(uncached)
        self.assertEqual((uncached.max_context_length, uncached.tokens), (262144, 524288))
        self.assertEqual(json.loads(a.kvmem)['max_tokens'], a.max_context_length)
        self.g.context = 1048576
        b = self.args(*options)
        larger = self.resolve(b)
        self.assertGreaterEqual(b.max_context_length, a.tokens)
        self.assertLess(b.max_context_length, self.g.context)  # limited by host RAM
        self.assertEqual((b.tokens, b.max_context_length), (larger['total_tokens'], larger['context_tokens']))
        self.assertEqual((b.max_batch, b.chunked_prefill_size), (a.max_batch, a.chunked_prefill_size))
        self.assertLessEqual(larger['host_estimated_bytes'], larger['host_budget_bytes'])
        self.ram = dict(total=96 * GiB, available=96 * GiB)
        c = self.args(*options)
        self.resolve(c)
        self.assertEqual((c.max_context_length, c.tokens), (1048576, 1048576))

    def kvmem_dflash_fixture(self):
        self.streaming_fixture()
        self.g.context = 1048576
        self.g.kv, self.g.streamed_kv = [2176] * 4, [2048] * 4
        self.g.dflash = memory.DFlashBudget(128 << 20, 8, 8, 2, 2, 16, 128, 128)
        self.g.tp_kv_heads, self.g.qsa_budget = 2, 2048
        self.g.activation_width, self.g.prefill_retained_width = 114688, 65536

    def kvmem_tp_fixture(self):
        self.kvmem_dflash_fixture()
        self.gpu = {d: dict(total=3700 << 20, free=3700 << 20) for d in (0, 1)}
        return ('--kvmem', '4096', '--draft', 'draft', '--speculative_algorithm', 'dflash')

    def test_single_gpu_kvmem_dflash_residency_and_memory_limits(self):
        self.kvmem_dflash_fixture()
        self.gpu = {0: dict(total=16 * GiB, free=16 * GiB)}
        self.hardware = {0: self.hardware[0][0]}, {}
        options = ('--kvmem', '32768', '--draft', 'draft', '--speculative_algorithm', 'dflash',
                   '--tokens', '524288', '--max_context_length', '524288', '--max_batch', '1',
                   '--chunked_prefill_size', '8192', '--cuda_embedding')
        roomy = self.resolve(self.args(*options))
        self.assertEqual((roomy['gpu_mem_ratio'], roomy['resident_layers']), (.9, self.g.layers))

        # More than 5% but less than 10% free after the full residency estimate.
        self.gpu[0]['free'] = roomy['gpu_estimated_bytes'][0] + GiB
        args = self.args(*options)
        plan = self.resolve(args)
        self.assertEqual((args.gpu_mem_ratio, plan['resident_layers']), (.95, self.g.layers))
        self.assertEqual((args.tokens, args.max_context_length, args.chunked_prefill_size), (524288, 524288, 8192))
        self.assertEqual(plan['kvmem']['resident_tokens'], 32768)
        self.assertTrue(any('gpu_mem_ratio' in note for note in plan['notes']))

        for flag, value, resource in (('--gpu_mem_ratio', '.9', 'CUDA:0'),
                                      ('--auto_gpu_memory_limit', '1g', 'CUDA:0'),
                                      ('--auto_host_memory_limit', '1g', 'host RAM')):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, resource + '.*short by .* MiB.*' + flag):
                self.resolve(self.args(*options, '--moe_device_layers', '0', flag, value))

        # A single GPU must not use the TP-only 0.98 fallback.
        self.gpu[0]['free'] = roomy['gpu_estimated_bytes'][0] + GiB // 2
        with self.assertRaisesRegex(ValueError, 'CUDA:0.*short by'):
            self.resolve(self.args(*options, '--moe_device_layers', '0'))

    def test_kvmem_native_mtp_tp_charges_one_prompt_and_per_lane_state(self):
        self.kvmem_dflash_fixture()
        self.g.dflash = None
        self.g.gdn_verify_row_bytes = 8192
        self.gpu = {d: dict(total=10 * GiB, free=10 * GiB) for d in (0, 1)}
        options = ('--tp', '2', '--kvmem', '4096', '--mtp', '7', '--tokens', '262144',
                   '--max_context_length', '262144', '--chunked_prefill_size', '2048')
        one = self.resolve(self.args(*options, '--max_batch', '1'))
        four = self.resolve(self.args(*options, '--max_batch', '4'))
        forced = self.resolve(self.args(*options, '--max_batch', '4', '--moe_device_layers', '0'))
        self.assertEqual((four['mode'], four['resident_layers'], four['max_batch']), ('tp', 4, 4))
        self.assertEqual(four['workspace_bytes_per_device'], one['workspace_bytes_per_device'])
        self.assertEqual(four['gpu_estimated_bytes'], forced['gpu_estimated_bytes'])
        self.assertGreater(four['gpu_estimated_bytes'][0], one['gpu_estimated_bytes'][0])
        # One more MiB of per-layer GDN state adds two rank-local copies per
        # lane (live and rollback), regardless of the seven draft positions.
        self.g.state = [2 * memory.MiB] * self.g.layers
        larger = self.resolve(self.args(*options, '--max_batch', '4'))
        self.assertEqual(larger['gpu_estimated_bytes'][0] - four['gpu_estimated_bytes'][0],
                         self.g.layers * 4 * 2 * memory.MiB // 2)
        self.g.vocab_size = 131072
        sampled = self.resolve(self.args(*options, '--max_batch', '4'))
        self.assertEqual(sampled['gpu_estimated_bytes'][0] - larger['gpu_estimated_bytes'][0],
                         4 * 8 * self.g.vocab_size * 2 * 4)
        self.assertEqual(sampled['gpu_estimated_bytes'][1], larger['gpu_estimated_bytes'][1])

    def test_kvmem_tp_prefers_one_lane_only_under_pressure(self):
        options = self.kvmem_tp_fixture()
        roomy = self.args(*options)
        self.resolve(roomy)
        self.assertEqual((roomy.max_batch, roomy.gpu_mem_ratio), (4, .95))

        self.gpu[0]['free'] = 3590 << 20
        single = self.args(*options)
        plan = self.resolve(single)
        self.assertEqual((plan['mode'], plan['resident_layers'], single.chunked_prefill_size), ('tp', 4, 1024))
        self.assertEqual((single.max_batch, plan['max_batch'], single.gpu_mem_ratio), (1, 1, .95))
        self.assertEqual((single.tokens, single.max_context_length), (1048576, 1048576))
        manual_one = self.args(*options, '--max_batch', '1')
        self.resolve(manual_one)
        self.assertEqual(manual_one.tokens, single.tokens)
        for override in [('--max_batch', '4'), ('--gpu_mem_ratio', '.98')]:
            manual = self.args(*options, *override)
            self.resolve(manual)
            self.assertEqual((manual.max_batch, manual.gpu_mem_ratio), (4, .98))

    def test_kvmem_tp_uses_tiled_workspace_and_keeps_explicit_gpu_limits(self):
        options = self.kvmem_tp_fixture() + ('--tp', '2', '--max_batch', '4')
        a = self.args(*options)
        plan = self.resolve(a)
        self.assertEqual((plan['resident_layers'], a.chunked_prefill_size), (4, 1024))
        self.assertEqual((a.gpu_mem_ratio, a.max_context_length, a.tokens), (.95, 1048576, 1048576))
        # Only the logical-to-physical row table grows past the tile limit.
        half = self.args(*options, '--tokens', '524288', '--max_context_length', '524288')
        smaller = self.resolve(half)
        self.assertEqual(plan['workspace_bytes_per_device'] - smaller['workspace_bytes_per_device'],
                         (a.tokens - half.tokens) * 4)
        # Both TP ranks keep their own FP32 index. The host KV budget
        # covers the shared pool once, even with four active requests.
        delta = a.tokens - half.tokens
        self.assertEqual(plan['kvmem']['host_mib'] - smaller['kvmem']['host_mib'],
                         delta * 5 * 2048 >> 20)
        self.assertGreaterEqual(plan['host_estimated_bytes'] - smaller['host_estimated_bytes'],
                                delta * (5 * 2048 + 2 * 4 * (128 + 128 * 4 + 4)))
        b = self.args(*options, '--gpu_mem_ratio', '.935')
        limited = self.resolve(b)
        self.assertEqual((b.gpu_mem_ratio, b.max_batch), (.935, 4))
        self.assertLess(b.max_context_length, a.max_context_length)
        # An optional extension of a 95% plan must not silently select 98%.
        self.gpu[0]['free'] = 3640 << 20
        normal = self.args(*options)
        self.resolve(normal)
        self.assertEqual(normal.gpu_mem_ratio, .95)
        self.assertGreater(normal.tokens, 131072)
        self.assertLess(normal.tokens, self.g.context)
        c = self.args(*options, '--gpu_mem_ratio', '.98')
        larger = self.resolve(c)
        self.assertEqual((c.gpu_mem_ratio, c.max_context_length, c.tokens), (.98, 1048576, 1048576))
        for item in (plan, limited, larger):
            for dev, budget in item['gpu_budget_bytes'].items():
                self.assertLessEqual(item['gpu_estimated_bytes'][dev], budget)
        # If even the initial window needs 98%, retain TP and the expert
        # placement. Only the optional growth should be declined.
        self.gpu[0]['free'] = 3500 << 20
        tight = self.args(*options)
        baseline = self.resolve(tight)
        self.assertEqual((baseline['mode'], baseline['resident_layers'], tight.max_batch), ('tp', 4, 4))
        self.assertEqual((tight.gpu_mem_ratio, tight.tokens), (.98, 131072))

    def test_kvmem_largest_resident_chunk_at_fixed_capacity(self):
        options = self.kvmem_tp_fixture() + ('--tp', '2', '--max_batch', '4', '--tokens', '524288',
                                             '--max_context_length', '524288', '--cuda_embedding')
        self.gpu = {d: dict(total=8 * GiB, free=8 * GiB) for d in (0, 1)}
        fixed = self.resolve(self.args(*options, '--chunked_prefill_size', '1536'))
        cap = max(fixed['gpu_estimated_bytes'].values())
        limited = options + ('--auto_gpu_memory_limit', str(cap))
        best = self.resolve(self.args(*limited))
        self.assertEqual((best['resident_layers'], best['chunked_prefill_size']), (self.g.layers, 1536))
        self.assertEqual((best['tokens'], best['max_batch'], best['kvmem']['prefill_tokens']), (524288, 4, 1536))
        self.assertLessEqual(max(best['gpu_estimated_bytes'].values()), cap)
        tighter = self.resolve(self.args(*options, '--auto_gpu_memory_limit', str(cap - 1)))
        self.assertEqual((tighter['resident_layers'], tighter['chunked_prefill_size']), (self.g.layers, 1280))
        manual = self.resolve(self.args(*limited, '--chunked_prefill_size', '1024'))
        self.assertEqual(manual['chunked_prefill_size'], 1024)

    def test_kvmem_tp_limits_growth_by_host_ram_and_keeps_fp4_accounting(self):
        options = self.kvmem_tp_fixture() + ('--tp', '2', '--max_batch', '4')
        # The four live requests fit in 10 GiB, but isolated prefix snapshots need more RAM.
        with self.assertRaisesRegex(ValueError, 'host RAM'):
            self.resolve(self.args(*options, '--auto_host_memory_limit', '10g'))
        no_prefix = self.resolve(self.args(*options, '--auto_host_memory_limit', '10g', '--prefix_cache', 'false'))
        self.assertLessEqual(no_prefix['host_estimated_bytes'], no_prefix['host_budget_bytes'])
        for flag, value in [('--auto_host_memory_limit', '11g'), ('--kv_cache_dtype', 'fp4')]:
            a = self.args(*options, flag, value)
            plan = self.resolve(a)
            self.assertEqual((a.max_batch, plan['resident_layers'], a.chunked_prefill_size), (4, 4, 1024))
            self.assertLess(a.tokens, self.g.context)
            self.assertLessEqual(plan['host_estimated_bytes'], plan['host_budget_bytes'])

    def test_kvmem_fp4_budgets_host_index_and_full_layer_staging(self):
        # Keep the mocked KV geometry fixed. Both formats allow the index
        # to spill to host, only FP4 requires a full layer of staging.
        options = self.kvmem_tp_fixture() + ('--tp', '2', '--max_batch', '4', '--tokens', '196608',
                                            '--max_context_length', '196608', '--chunked_prefill_size', '1024')
        fp4, fp16 = (self.resolve(self.args(*options, '--kv_cache_dtype', dtype))
                     for dtype in ('fp4', 'float16'))
        extra = fp4['workspace_bytes_per_device'] - fp16['workspace_bytes_per_device']
        self.assertGreater(extra, 0)
        self.assertEqual(fp4['host_estimated_bytes'] - fp16['host_estimated_bytes'], extra)
        self.assertEqual(fp4['gpu_estimated_bytes'][0] - fp16['gpu_estimated_bytes'][0], extra)

    def test_explicit_kvmem_rejects_conflicts_and_keeps_limits(self):
        self.streaming_fixture()
        for invalid in (('--prefix_cache', 'false', '--cache_history', 'true'),
                        ('--tokens', '2048'), ('--kv_cache_limit', '1g'),
                        ('--kvmem', '4097'), ('--kvmem', '{"resident_tokens":4096,"host_mib":64}')):
            a = self.args('--kvmem', '4096', *invalid)
            before = vars(a).copy()
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.resolve(a)
            self.assertEqual(vars(a), before)
        a = self.args('--kvmem', '4096', '--gpu_mem_ratio', '.8', '--max_batch', '2',
                      '--max_context_length', '32768', '--kv_cache_dtype', 'fp8_e4m3')
        result = self.resolve(a)
        self.assertEqual((a.gpu_mem_ratio, a.max_context_length, a.tokens), (.8, 32768, 65536))
        self.assertEqual((result['kvmem']['resident_tokens'], result['kv_cache_dtype']), (4096, 'fp8_e4m3'))
        self.ram['available'] = GiB
        with self.assertRaises(ValueError):
            self.resolve(self.args('--kvmem', '4096'))

    def test_kvmem_native_prefix_cache(self):
        self.streaming_fixture()
        budgets = {}
        for options, prefix in [((), ''), (('--prefix_cache', 'true'), 'true'),
                                (('--prefix_cache', 'false'), 'false'), (('--cache_history', 'true'), 'true')]:
            with self.subTest(options=options):
                args = self.args('--kvmem', '4096', '--max_batch', '2', '--max_context_length', '8192',
                                 '--tokens', '16384', *options)
                result = self.resolve(args)
                budgets[options] = result['host_estimated_bytes']
                self.assertEqual((args.prefix_cache, args.cache_history), (prefix, 'false'))
        self.assertEqual(budgets[()], budgets[('--prefix_cache', 'true')])
        self.assertEqual(budgets[()], budgets[('--cache_history', 'true')])
        self.assertGreater(budgets[()], budgets[('--prefix_cache', 'false')])

    def test_kvmem_prefix_budget_respects_runtime_limits(self):
        args = self.args()
        with patch.dict(os.environ, {'FASTLLM_PREFIX_CACHE': '0', 'FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_MB': '4'}):
            self.assertEqual(memory._qwen_kvmem_prefix_bytes(args, 2, 8192, 1024), 0)
            args.prefix_cache = 'true'
            self.assertEqual(memory._qwen_kvmem_prefix_bytes(args, 1, 8192, 1024), 0)
            self.assertEqual(memory._qwen_kvmem_prefix_bytes(args, 2, 8192, 1024), 8 * memory.MiB)
            self.assertEqual(memory._qwen_kvmem_prefix_bytes(args, 2, 1024, 1024), 5 * memory.MiB)

    def test_default_reuse_is_not_disabled_to_fit_memory(self):
        self.streaming_fixture()
        a = self.args('--device', 'cuda:0', '--moe_device', 'numa')
        before = vars(a).copy()
        with self.assertRaises(ValueError):
            self.resolve(a)
        self.assertEqual(vars(a), before)
        self.assertTrue(self.resolve(self.streaming_args(
            '--device', 'cuda:0', '--moe_device', 'numa'))['automatic']['kv_streaming'])

    def test_streaming_preserves_128k_and_budgets_host_and_prefill_staging(self):
        self.streaming_fixture()
        a = self.streaming_args('--device', 'cuda:0', '--moe_device', 'numa')
        p = self.resolve(a)
        config = json.loads(a.kvmem)
        self.assertEqual((a.max_context_length, a.tokens, a.max_batch), (131072, 131072, 1))
        self.assertEqual(config['resident_tokens'], 32768)
        self.assertEqual(config['max_tokens'], 131072)
        self.assertGreaterEqual(config['host_mib'], 131072 * 8192 * 5 // memory.MiB)
        self.assertGreater(p['workspace_bytes_per_device'], GiB)  # full one-layer staging
        self.assertLess(p['resident_layers'], self.g.layers)     # Hybrid only
        self.assertLessEqual(p['gpu_estimated_bytes'][0], p['gpu_budget_bytes'][0])
        self.assertLessEqual(p['host_estimated_bytes'], p['host_budget_bytes'])
        self.assertTrue(p['automatic']['kv_streaming'])

    def test_streaming_uses_smaller_resident_pool_only_when_needed(self):
        self.streaming_fixture()
        self.gpu[0] = dict(total=int(2.4 * GiB), free=int(2.4 * GiB))
        a = self.streaming_args('--device', 'cuda:0', '--moe_device', 'numa')
        self.resolve(a)
        self.assertEqual(json.loads(a.kvmem)['resident_tokens'], 16384)

    def test_streaming_keeps_explicit_tp(self):
        self.streaming_fixture()
        a = self.streaming_args('--tp', '2', '--moe_device', 'numa')
        p = self.resolve(a)
        self.assertEqual((p['mode'], set(p['gpu_budget_bytes'])), ('tp', {0, 1}))
        self.assertTrue(p['automatic']['kv_streaming'])

    def test_streaming_can_increase_expert_cache_when_full_kv_already_fits(self):
        self.streaming_fixture()
        self.g.experts = 256
        options = ('--device', 'cudapp=2', '--moe_device_layers', '-1', '--chunked_prefill_size', '512')
        with patch.object(auto, 'kv_residencies', return_value=[0]):
            full = self.resolve(self.streaming_args(*options))
        original = memory.plan
        with patch.object(memory, 'plan', wraps=original) as plans:
            streamed = self.resolve(self.streaming_args(*options))
        self.assertEqual(streamed['kvmem']['resident_tokens'], 32768)
        self.assertGreater(streamed['moe_cuda_cache'], full['moe_cuda_cache'])
        self.assertEqual(streamed['chunked_prefill_size'], full['chunked_prefill_size'])
        self.assertEqual({call.kwargs['kv_resident'] for call in plans.call_args_list}, {0, 32768})

    def test_streaming_precedes_latency_estimates_when_experts_do_not_fit(self):
        self.streaming_fixture()
        self.g.experts = 256
        options = ('--device', 'cudapp=2', '--moe_device_layers', '-1', '--chunked_prefill_size', '512')
        for full_score in (9., 10.5, 12.):
            with self.subTest(full_score=full_score), patch.object(auto, 'latency_score',
                    side_effect=lambda p, *unused: 10. if 'kvmem' in p else full_score):
                result = self.resolve(self.streaming_args(*options))
            self.assertIn('kvmem', result)

    def test_full_kv_room_is_checked_per_device(self):
        self.streaming_fixture()
        self.g.experts = 256
        self.gpu = {0: dict(total=5 * GiB, free=5 * GiB),
                    1: dict(total=20 * GiB, free=20 * GiB)}
        p = self.resolve(self.streaming_args('--device', 'cudapp=2', '--moe_device_layers', '-1',
                                   '--chunked_prefill_size', '512'))
        self.assertIn('kvmem', p)

    def test_smaller_streaming_pool_is_tried_even_when_full_kv_fits(self):
        self.streaming_fixture()
        self.g.experts = 256
        original = memory.plan
        def plan(*args, **kwargs):
            if kwargs.get('kv_resident') == 32768:
                raise ValueError('32K pool does not fit')
            return original(*args, **kwargs)
        with patch.object(memory, 'plan', side_effect=plan):
            p = self.resolve(self.streaming_args('--device', 'cudapp=2', '--moe_device_layers', '-1',
                                       '--chunked_prefill_size', '512'))
        self.assertEqual(p['kvmem']['resident_tokens'], 16384)

    def test_full_kv_remains_available_when_streaming_does_not_help_or_fit(self):
        self.streaming_fixture()
        self.gpu = {d: dict(total=12 * GiB, free=12 * GiB) for d in (0, 1)}
        # Do not change a fully resident GPU configuration into hybrid streaming.
        full = self.resolve(self.streaming_args('--device', 'cuda:0'))
        self.assertEqual(full['resident_layers'], self.g.layers)
        self.assertNotIn('kvmem', full)
        options = ('--device', 'cudapp=2', '--moe_device_layers', '-1', '--moe_cuda_cache', '0')
        self.assertNotIn('kvmem', self.resolve(self.streaming_args(*options)))
        cached = self.resolve(self.streaming_args('--device', 'cudapp=2', '--moe_device_layers', '-1'))
        self.assertEqual(cached['resident_layers'], 0)
        self.assertNotIn('kvmem', cached)
        original = memory.plan
        def plan(*args, **kwargs):
            if kwargs.get('kv_resident'):
                raise ValueError('No room for pinned KV')
            return original(*args, **kwargs)
        with patch.object(memory, 'plan', side_effect=plan):
            self.assertNotIn('kvmem', self.resolve(self.streaming_args('--device', 'cudapp=2')))

    def test_short_context_does_not_stream_just_to_increase_cache(self):
        self.streaming_fixture()
        with patch.object(memory, 'plan', wraps=memory.plan) as plans:
            p = self.resolve(self.streaming_args('--device', 'cudapp=2', '--max_context_length', '32768'))
        self.assertNotIn('kvmem', p)
        self.assertEqual({call.kwargs['kv_resident'] for call in plans.call_args_list}, {0})

    def test_hybrid_pp_mtp_selects_cpu_embedding_without_overriding_explicit_choice(self):
        options = ('--device', 'cudapp=2', '--moe_device_layers', '-1', '--mtp', '3')
        a = self.args(*options)
        p = self.resolve(a)
        self.assertTrue(a.low_gpu_mem)
        self.assertFalse(a.cuda_embedding)
        self.assertTrue(p['low_gpu_mem'])
        for extra in (('--cuda_embedding',), ('--low_gpu_mem',)):
            a = self.args(*options, *extra)
            self.resolve(a)
            self.assertEqual(a.low_gpu_mem, extra == ('--low_gpu_mem',))
            self.assertEqual(a.cuda_embedding, extra == ('--cuda_embedding',))
        a = self.args(*options, '--no-low-gpu-mem')
        self.resolve(a)
        self.assertFalse(a.low_gpu_mem)

    def test_automatic_cpu_embedding_does_not_change_other_execution_paths(self):
        for options in (('--device', 'cudapp=2', '--mtp', '0'),
                        ('--device', 'cuda:0', '--mtp', '3'),
                        ('--tp', '2', '--mtp', '3'),
                        ('--device', 'cudapp=2', '--mtp', '3', '--moe_device_layers', '0')):
            a = self.args(*options)
            self.resolve(a)
            self.assertFalse(a.low_gpu_mem)
        self.g.family = 'glm5'
        a = self.args('--device', 'cudapp=2', '--mtp', '3', '--moe_device_layers', '-1')
        self.resolve(a)
        self.assertFalse(a.low_gpu_mem)

    def test_streaming_does_not_hide_insufficient_ram_or_mutate_failed_request(self):
        self.streaming_fixture()
        self.ram = dict(total=8 * GiB, available=8 * GiB)
        a = self.streaming_args('--device', 'cuda:0', '--moe_device', 'numa')
        before = vars(a).copy()
        with self.assertRaises(ValueError):
            self.resolve(a)
        self.assertEqual(vars(a), before)

    def test_host_streaming_precedes_disk_experts(self):
        self.streaming_fixture()
        self.gpu = {d: dict(total=8 * GiB, free=8 * GiB) for d in (0, 1)}
        original = memory.plan
        def plan(args, *rest, **kwargs):
            if args.moe_device != 'disk' and not kwargs.get('kv_resident'):
                raise ValueError('Full KV leaves too little room for host expert residency')
            return original(args, *rest, **kwargs)
        with patch.object(memory, 'plan', side_effect=plan):
            p = self.resolve(self.streaming_args())
        self.assertEqual(p['moe_device'], 'numa')
        self.assertTrue(p['automatic']['kv_streaming'])

    def test_streaming_preserves_explicit_features_and_supported_model_boundary(self):
        self.streaming_fixture()
        a = self.streaming_args()
        a.atype = a.kv_cache_dtype = 'float16'
        a.tokens = a.max_context_length = 131072
        a.max_batch = 1
        fp8 = copy.copy(a)
        fp8.kv_cache_dtype = 'fp8_e4m3'
        self.assertEqual(auto.kv_residencies(fp8, self.g), [0, 32768, 16384, 8192])
        concurrent = copy.copy(a)
        concurrent.max_batch = 2
        concurrent.tokens += 8192
        self.assertEqual(auto.kv_residencies(concurrent, self.g), [0, 32768, 16384, 8192])
        for changes in ({'max_batch': 0}, {'atype': 'bfloat16'},
                        {'tokens': 262144}, {'prefix_cache': 'true'}, {'cache_history': 'true'},
                        {'kvmem': '{"enabled":false}'}):
            with self.subTest(changes=changes):
                trial = copy.copy(a)
                vars(trial).update(changes)
                trial._auto_explicit = [*a._auto_explicit, *changes]
                self.assertEqual(auto.kv_residencies(trial, self.g), [0])
        for env in ({'FASTLLM_PREFIX_CACHE': '1'}, {'FASTLLM_SKIP_WARMUP': '1'}):
            trial = copy.copy(a)
            if 'FASTLLM_PREFIX_CACHE' in env:
                trial.prefix_cache = ''
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(auto.kv_residencies(trial, self.g), [0])
        self.g.family = 'glm5'
        self.assertEqual(auto.kv_residencies(a, self.g), [0])

    def test_default_reuse_reaches_runtime_and_streaming_requires_opt_out(self):
        self.streaming_fixture()
        self.gpu = {d: dict(total=8 * GiB, free=8 * GiB) for d in (0, 1)}
        self.costs = ([4 * GiB] * 4, [1 << 20] * 4, 1 << 20, 0, GiB, False)
        cases = (
            ((), True, '', False),
            (('--cache_history', 'true'), True, '', False),
            (('--prefix_cache', 'false'), True, 'false', False),
            (('--cache_history', 'false'), False, '', False),
            (('--prefix_cache', 'false', '--cache_history', 'false'), False, 'false', True),
        )
        for options, history, prefix, streaming in cases:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as d:
                Path(d, 'config.json').write_text(json.dumps({'model_type': 'qwen4_exp'}))
                a = make_normal_parser('test').parse_args([d, '--auto', *options])
                runtime = MagicMock()
                runtime.get_cuda_memory_info.side_effect = self.gpu.__getitem__
                model = runtime.model.return_value
                model.get_max_input_len.return_value = 131072
                model.get_max_batch.return_value = 1
                def warmup():
                    if streaming:
                        model.set_kvmem.assert_called_once_with(**json.loads(a.kvmem))
                    else:
                        model.set_kvmem.assert_not_called()
                    if history:
                        model.set_save_history.assert_called_once_with(True)
                    else:
                        model.set_save_history.assert_not_called()
                        runtime.set_cpu_historycache.assert_not_called()
                    self.assertEqual(os.environ.get('FASTLLM_PREFIX_CACHE', ''), prefix)
                model.warmup.side_effect = warmup
                with patch.object(memory, 'model_inputs', return_value=({}, [], self.g)), \
                        patch.object(memory, 'geometry', return_value=self.g), \
                        patch.object(memory, 'weight_costs', return_value=self.costs), \
                        patch.object(memory, 'host_memory', return_value=self.ram), \
                        patch.object(auto, 'cuda_hardware', return_value=self.hardware), \
                        patch.dict(sys.modules, {'ftllm': types.SimpleNamespace(llm=runtime)}), \
                        patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                    self.assertIs(make_normal_llm_model(a), model)
                self.assertEqual(model.hybrid_auto_plan['automatic']['kv_streaming'], streaming)
                self.assertEqual(a.cache_history, 'true' if history else 'false')
                self.assertEqual(a.prefix_cache, prefix)
                model.warmup.assert_called_once()

    def test_tp_off_and_heterogeneous_gpus_exclude_auto_tp(self):
        a = self.args('--tp', 'off')
        self.assertTrue(all(row[2] == 'pp' for row in auto.topologies(a, set(a._auto_explicit), self.hardware[0], self.gpu)))
        a = self.args()
        with patch.dict(os.environ, {'FASTLLM_TP': 'off'}, clear=True):
            self.assertTrue(all(row[2] == 'pp' for row in auto.topologies(a, set(a._auto_explicit), self.hardware[0], self.gpu)))
        self.hardware[0][1]['capability'] = 89
        a = self.args()
        self.assertTrue(all(row[2] == 'pp' for row in auto.topologies(a, set(a._auto_explicit), self.hardware[0], self.gpu)))

    def test_explicit_tp_and_hidden_ordinal(self):
        a = self.args('--tp', '2')
        p = self.resolve(a)
        self.assertEqual((p['mode'], set(p['gpu_budget_bytes'])), ('tp', {0, 1}))
        with self.assertRaisesRegex(ValueError, 'not visible'):
            self.resolve(self.args('--device', 'cuda:2'))

    def test_qwen4_35b_nvfp4_full_gpu_kernel_default_follows_final_placement(self):
        self.g.layers, self.g.hidden, self.g.intermediate = 40, 2048, 512
        self.g.experts, self.g.topk = 256, 8
        self.g.kv, self.g.state = [1024] * 40, [1 << 20] * 40
        self.costs = ([64 << 20] * 40, [1 << 20] * 40, *self.costs[2:])
        tensors = []
        for name, columns in [('gate_proj', 2048), ('down_proj', 512)]:
            weight = 'model.layers.0.mlp.experts.0.' + name + '.weight'
            tensors.extend([memory.Tensor(weight, (64, columns // 2), 32 * columns, 'U8'),
                            memory.Tensor(weight + '_scale', (64, columns // 16), 4 * columns, 'F8_E4M3')])

        def plan(*flags, weights=tensors):
            args = self.args('--threads', '4', *flags)
            args.command = 'server'
            from fastllm_pytools.kernel_policy import resolve_mode
            resolve_mode(args)  # Model startup resolves the generic default before placement.
            result = self.resolve(args, tensors=weights)
            return args.kernel_tune, result

        for flags in [('--device', 'cuda:0'), ('--tp', '2', '--mtp', '3', '--ngram_device', 'disk')]:
            mode, result = plan(*flags)
            self.assertEqual((mode, result['automatic']['kernel_tune'], result['resident_layers']),
                             ('off', 'off', 40))
        for flags, expected in [(('--kernel-tune', 'quick'), 'quick'),
                                (('--kernel-tune', 'cache', '--kernel-profile', 'profile.json'), 'cache'),
                                (('--kernel-profile', 'profile.json'), 'quick'),
                                (('--kernel-policy', 'policy.json'), 'quick')]:
            self.assertEqual(plan(*flags)[0], expected)
        self.assertEqual(plan('--moe_device_layers', '-1')[0], 'quick')
        self.assertEqual(plan(weights=[])[0], 'quick')
        self.g.dflash = memory.DFlashBudget(128 << 20, 8, 8, 2, 2, 16, 128, 128)
        mode, result = plan('--tp', '2', '--draft', 'draft', '--speculative_algorithm', 'dflash')
        self.assertEqual(mode, 'off')
        self.assertNotIn('freeze_kernels_after_warmup', result['automatic'])

    def test_single_gpu_mtp_prefers_residency_without_forcing_a_smaller_explicit_pool(self):
        # 4 GiB of experts plus 4 GiB of KV at 128K exceeds the 8 GiB card.
        self.g.context = 1048576
        self.g.kv = [8192] * self.g.layers
        def choose(*extra):
            a = self.args('--device', 'cuda:0', '--mtp', '7', *extra)
            return self.resolve(a)

        p = choose()
        self.assertEqual((p['resident_layers'], p['moe_cuda_cache'], p['kv_cache_dtype']), (4, 0, 'float16'))
        self.assertEqual((p['planning_tokens'], p['tokens'], p['max_context_length']), (65536, -1, self.g.context))
        self.assertEqual(p['gpu_mem_ratio'], .95)
        self.assertFalse(p['automatic']['low_gpu_mem'])
        for ratio in (.9, .98):
            self.assertEqual(choose('--gpu_mem_ratio', str(ratio))['gpu_mem_ratio'], ratio)
        self.assertEqual(choose('--max_batch', '2')['max_batch'], 2)
        for extra in (('--tokens', '131072'), ('--max_context_length', '131072'),
                      ('--moe_device_layers', '-1')):
            p = choose(*extra)
            self.assertNotIn('planning_tokens', p)
            self.assertLess(p['resident_layers'], self.g.layers)
            self.assertEqual(p['tokens'], 131072)
        self.g.kv = [1024] * self.g.layers
        self.assertEqual(choose()['planning_tokens'], 131072)
        self.costs = ([3 * GiB] * 4, *self.costs[1:])
        hybrid = choose()
        self.assertLess(hybrid['resident_layers'], self.g.layers)
        self.assertEqual(hybrid['gpu_mem_ratio'], .9)

    def test_native_mtp_plans_compact_single_gpu_before_growing_kv(self):
        self.g.context = 1048576
        self.g.kv = [8192] * 4
        # The unpacked experts alone fill the card. With compact weights,
        # the resident plan can use the same 64K window as the test above.
        self.costs = ([2 * GiB] * 4, *self.costs[1:])
        self.g.compact_expert_savings = {i: GiB for i in range(4)}
        self.hardware[0][0].update(capability=120, compact_nvfp4_moe=True)
        scale = 'model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale'
        tensors = [memory.Tensor(scale, (64, 128), 8192, 'F8_E4M3')]
        args = self.args('--device', 'cuda:0', '--mtp', '7')
        p = self.resolve(args, tensors=tensors)
        self.assertEqual((p['resident_layers'], p['planning_tokens'], args.tokens), (4, 65536, -1))
        self.hardware[0][0]['compact_nvfp4_moe'] = False
        fallback = self.resolve(self.args('--device', 'cuda:0', '--mtp', '7'), tensors=tensors)
        self.assertLess(fallback['resident_layers'], 4)

    def test_native_mtp_uses_resident_tp_verifier_when_it_fits(self):
        self.costs = ([2 * GiB] * 4, *self.costs[1:])
        args = self.args('--mtp', '3')
        p = self.resolve(args)
        self.assertEqual((p['mode'], p['resident_layers'], args.max_batch), ('tp', 4, 4))
        self.assertEqual((p['planning_tokens'], args.tokens, args.cuda_slab), (16384, -1, 16))
        self.assertTrue(args.cuda_embedding)
        args = self.args('--mtp', '3', '--tokens', '8192', '--max_batch', '2',
                         '--max_context_length', '4096', '--cuda_slab', '0', '--low_gpu_mem')
        p = self.resolve(args)
        self.assertEqual((p['mode'], args.max_batch, args.max_context_length, args.tokens),
                         ('tp', 2, 4096, 8192))
        self.assertEqual((args.cuda_slab, args.cuda_embedding), (0, False))
        self.assertNotIn('planning_tokens', p)
        args = self.args('--mtp', '3', '--auto_gpu_memory_limit', '6g')
        p = self.resolve(args)
        self.assertNotIn('planning_tokens', p)
        self.assertGreater(args.tokens, 0)

    def test_native_mtp_keeps_pp_when_tp_is_disabled_or_needs_host_experts(self):
        for flags in (('--tp', 'off'), ('--moe_device_layers', '-1')):
            args = self.args('--mtp', '3', *flags)
            p = self.resolve(args)
            self.assertEqual((p['mode'], args.tokens, args.max_batch), ('pp', self.g.context, 1))
        self.costs = ([6 * GiB] * 4, *self.costs[1:])
        p = self.resolve(self.args('--mtp', '3'))
        self.assertEqual(p['mode'], 'pp')
        self.assertLess(p['resident_layers'], self.g.layers)
        self.assertNotIn('planning_tokens', p)
        with patch.object(auto, 'cuda_graph_enabled', return_value=False):
            p = self.resolve(self.args('--mtp', '3'))
        self.assertEqual((p['mode'], p['max_batch']), ('pp', 1))

    def test_qwen4_no_draft_prefers_resident_tp2_and_preserves_overrides(self):
        with patch.object(auto, 'latency_score', return_value=1):
            args = self.args()
            plan = self.resolve(args)
            self.assertEqual((plan['tp'], plan['resident_layers'], args.max_batch), ('cuda:0,1', 4, 1))
            self.assertTrue(args.cuda_embedding)
            for flags in (('--tp', 'off'), ('--device', 'cuda:0'), ('--moe_device_layers', '-1')):
                self.assertEqual(self.resolve(self.args(*flags))['mode'], 'pp')
            self.assertEqual(self.resolve(self.args('--tp', '2'))['mode'], 'tp')

    def test_qwen4_falls_back_when_attention_heads_cannot_use_tp2(self):
        for metadata in ({'text_config': {'linear_num_key_heads': 3}},
                         {'general.architecture': 'qwen4exp', 'qwen4exp.attention.head_count_kv': 3}):
            self.assertEqual(self.resolve(self.args(), metadata=metadata)['mode'], 'pp')
        self.assertEqual(self.resolve(self.args(), metadata={'num_key_value_heads': 1})['mode'], 'tp')
        with self.assertRaisesRegex(ValueError, 'attention head counts'):
            self.resolve(self.args('--tp', '2'), metadata={'linear_num_value_heads': 3})

    def test_host_experts_take_priority_over_disk_pp(self):
        original = memory.plan
        def plan(args, model, costs, mode, *rest, **kwargs):
            if mode == 'pp' and args.moe_device != 'disk':
                raise ValueError('Host experts only fit with TP')
            return original(args, model, costs, mode, *rest, **kwargs)
        with patch.object(memory, 'plan', side_effect=plan):
            p = self.resolve(self.args())
            self.assertEqual((p['moe_device'], p['mode']), ('numa', 'tp'))

    def test_large_lookup_table_prefers_disk_unless_explicit(self):
        tensors = [memory.Tensor('per_layer_token_embd.weight', (1,), 8 * GiB, 'F16')]
        for options, expected in [((), 'disk'), (('--ngram_device', 'cpu'), 'cpu')]:
            with self.subTest(options=options), \
                    patch.object(memory, 'model_inputs', return_value=({}, tensors, self.g)), \
                    patch.object(memory, 'geometry', return_value=self.g), \
                    patch.object(memory, 'weight_costs', return_value=self.costs), \
                    patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                a = self.args(*options)
                auto.resolve(a, self.gpu.__getitem__, hardware=self.hardware,
                             ram=self.ram, use_numa=True)
                self.assertEqual(a.ngram_device, expected)

    def test_missing_cuda_driver_has_actionable_error(self):
        with patch.object(auto.ctypes, 'CDLL', side_effect=OSError('missing')):
            with self.assertRaisesRegex(ValueError, 'NVIDIA CUDA driver'):
                auto.cuda_hardware()

    def test_policy_searches_across_chunks_without_changing_capacity_only_default(self):
        a = self.args('--device', 'cuda:0', '--moe_device', 'numa')
        a.moe_device_layers, a.moe_cuda_cache, a.moe_cpu_cache, a.chunked_prefill_size = -1, 'auto', 0, 'auto'
        a.tokens, a.max_batch = 8192, 1
        p = memory.plan(a, self.g, self.costs, 'pp', {0: 1}, self.gpu, self.ram)
        q = memory.plan(a, self.g, self.costs, 'pp', {0: 1}, self.gpu, self.ram,
                        rank=lambda c: (-c['chunked_prefill_size'],))
        self.assertEqual((p['chunked_prefill_size'], q['chunked_prefill_size']), (4096, 256))

    def test_manual_qwen4_graph_uses_effective_devices_without_changing_env(self):
        with tempfile.TemporaryDirectory() as d:
            runtime = MagicMock()
            runtime.model.return_value.get_max_input_len.return_value = 8192
            runtime.model.return_value.get_max_batch.return_value = 1
            for model, options, override, expected in [
                ("qwen4_exp", ["--device", "cuda:0", "--low_gpu_mem"], None, True),
                ("qwen4_exp", ["--tp", "2", "--ngram_device", "disk"], None, True),
                ("qwen4_moe", ["--device", "cudapp=2"], None, True),
                ("qwen4_exp", ["--device", "cuda", "--moe_device", "cpu", "--moe_device_layers", "0"], None, True),
                ("qwen4_exp", ["--tp", "2", "--moe_device", "numa", "--moe_device_layers", "1"], None, False),
                ("qwen4_exp", ["--device", "cuda", "--moe_device", "['cuda:0', 'disk']"], None, False),
                ("qwen4_exp", ["--device", "{'cuda:0': 3, 'cpu': 1}", "--moe_device", "cuda"], None, False),
                ("qwen4_exp", ["--device", "cpu"], None, False),
                ("qwen4_exp", ["--tp", "2"], "0", False),
                ("qwen4_exp", ["--device", "cuda", "--moe_device", "cpu"], "1", True),
                ("llama", ["--device", "cuda"], None, False),
            ]:
                env = {} if override is None else {"FASTLLM_CUDA_GRAPH": override}
                with self.subTest(model=model, options=options, override=override), \
                        patch.dict(os.environ, env, clear=True), redirect_stdout(io.StringIO()), \
                        patch.dict(sys.modules, {"ftllm": types.SimpleNamespace(llm=runtime)}), \
                        patch("fastllm_pytools.util._cuda_device_count", return_value=2):
                    Path(d, "config.json").write_text(json.dumps({"model_type": model}))
                    args = make_normal_parser("test").parse_args([d, "--threads", "1", "--tokens", "8192", *options])
                    runtime.reset_mock()
                    make_normal_llm_model(args)
                    runtime.set_cuda_graph.assert_called_once_with(expected)
                    self.assertEqual(os.environ.get("FASTLLM_CUDA_GRAPH"), override)

    def test_model_integration_and_saved_json_explicit_zero(self):
        self.check_saved_configuration({}, [], {}, True)

    def test_cli_zero_overrides_json_and_graph_environment_wins(self):
        self.check_saved_configuration({'moe_cuda_cache': '1g'}, ['--moe_cuda_cache', '0'],
                                       {'FASTLLM_CUDA_GRAPH': '0'}, False)

    def test_automatic_streaming_configuration_reaches_model_before_warmup(self):
        self.check_saved_configuration({}, [], {}, True, streaming=True)

    def test_per_device_cache_reaches_runtime_without_environment_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'config.json').write_text(json.dumps({'model_type': 'qwen4_exp'}))
            a = make_normal_parser('test').parse_args([d, '--auto'])
            runtime = MagicMock()
            model = runtime.model.return_value
            model.get_max_input_len.return_value = 32768
            model.get_max_batch.return_value = 1
            budgets = {0: 2 * GiB, 1: GiB}
            def resolve(a, query):
                a.device, a.tp, a.moe_device = 'cudapp=2', 'off', 'numa'
                a.threads, a.tokens, a.max_batch = 4, 32768, 1
                a.moe_cuda_cache = 2 * GiB
                return {'automatic': {'cuda_graph': True}, 'moe_cuda_cache_per_device': budgets}
            def load(*unused, **kw):
                runtime.set_moe_cuda_cache.assert_called_once_with(2 * GiB, budgets)
                self.assertFalse(any(k.startswith('FASTLLM_MOE_CUDA_CACHE_BYTES_') for k in os.environ))
                return model
            runtime.model.side_effect = load
            with patch.object(auto, 'resolve', side_effect=resolve), \
                    patch.dict(sys.modules, {'ftllm': types.SimpleNamespace(llm=runtime)}), \
                    patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                self.assertIs(make_normal_llm_model(a), model)

    def test_automatic_cpu_embedding_reaches_runtime_before_model_loading(self):
        self.check_saved_configuration({'mtp': 3}, [], {}, True, cpu_embedding=True)

    def check_saved_configuration(self, settings, cli, environment, graph, streaming=False, cpu_embedding=False):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'config.json').write_text(json.dumps({'model_type': 'qwen4_exp'}))
            cfg = Path(d, 'serve.json')
            cfg.write_text(json.dumps({'path': d, 'auto': True, 'moe_cuda_cache': 0, **settings}))
            a = make_normal_parser('test').parse_args([str(cfg), *cli])
            runtime = MagicMock()
            model = runtime.model.return_value
            model.get_max_input_len.return_value = 32768
            model.get_max_batch.return_value = 1
            kv = {'max_tokens': 131072, 'resident_tokens': 32768, 'host_mib': 4096, 'prefill_tokens': 512}
            if streaming:
                model.warmup.side_effect = lambda: model.set_kvmem.assert_called_once_with(**kv)
            def resolve(a, query):
                self.assertIn('moe_cuda_cache', a._auto_explicit)
                self.assertEqual(a.moe_cuda_cache, 0)
                self.assertEqual(a.path, d)
                a.device, a.tp, a.moe_device = 'cuda:0', 'off', 'numa'
                a.threads, a.tokens, a.max_batch = 4, 32768, 1
                if streaming:
                    a.kvmem = json.dumps(kv)
                if cpu_embedding:
                    a.low_gpu_mem = True
                return {'automatic': {'cuda_graph': graph}}
            if cpu_embedding:
                def load(*unused, **kw):
                    runtime.set_cuda_embedding.assert_called_once_with(False)
                    return model
                runtime.model.side_effect = load
            with patch.object(auto, 'resolve', side_effect=resolve), \
                    patch.dict(sys.modules, {'ftllm': types.SimpleNamespace(llm=runtime)}), \
                    patch.dict(os.environ, environment, clear=True), redirect_stdout(io.StringIO()):
                self.assertIs(make_normal_llm_model(a), model)
            runtime.set_cuda_graph.assert_called_once_with(graph)
            runtime.set_moe_cuda_cache.assert_called_once_with(0)
            self.assertEqual(model.hybrid_auto_plan['automatic']['cuda_graph'], graph)




class NativeQwenMtpEmbeddingTest(unittest.TestCase):
    """Real 48-layer native layout costs, using the actual capacity solver."""
    def resolve(self, *, capacity=22, kind="BF16", options=(), environment=None, gguf_routed=False, workspace_loan=False):
        g = memory.Geometry("qwen4",48,262144,2560,512,10,640,
            [2176 if i%4 == 3 else 0 for i in range(48)]+[2176],
            [0 if i%4 == 3 else 3440640 for i in range(48)]+[0],4,155648,4096,
            streamed_kv=[2048 if i%4 == 3 else 0 for i in range(48)]+[2048])
        if workspace_loan:
            g.prefill_retained_width = 2560 * 4 * 8
        dense = [141769216 if i%4 == 3 else 154793408 for i in range(48)]+[181136896]
        dense[1] = 220473048
        costs = ([1887449088]*48+[5033164800],dense,2182388192,103671889922,3355443200,False)
        embedding = memory.Tensor("model.language_model.embed_tokens.weight",(248320,2560),1271398400,kind)
        def weight_costs(tensors, model, args):
            result = list(costs)
            if args.cuda_embedding and not args.low_gpu_mem: result[2] += embedding.bytes
            return tuple(result)
        tensors = [embedding]
        if gguf_routed:
            tensors.extend([
                memory.Tensor("blk.0.ffn_gate_exps.weight",(512,640,2560),1,"gguf:21"),
                memory.Tensor("blk.0.ffn_up_exps.weight",(512,640,2560),1,"gguf:21"),
                memory.Tensor("blk.0.ffn_down_exps.weight",(512,2560,640),1,"gguf:20")])
        gpu = {0:dict(total=capacity*GiB,free=capacity*GiB-256*(1<<20))}
        info = {0:dict(sm=40,clock_khz=1500000,memory_bandwidth=400e9,link_bandwidth=12e9,capability=75)}
        args = make_normal_parser("test").parse_args([
            "native-model","--auto","--device","cuda:0","--threads","60","--mtp","1",*options])
        with patch.object(memory,"model_inputs",return_value=({},tensors,g)), \
             patch.object(memory,"geometry",return_value=g), \
             patch.object(memory,"weight_costs",side_effect=weight_costs), \
             patch("fastllm_pytools.util._cuda_device_count",return_value=1), \
             patch.dict(os.environ,environment or {},clear=True), redirect_stdout(io.StringIO()):
            result = auto.resolve(args,gpu.__getitem__,hardware=(info,{(0,0):True}),
                                  ram=dict(total=1024*GiB,available=900*GiB),use_numa=True)
        for device, used in result["gpu_estimated_bytes"].items():
            self.assertLessEqual(used,result["gpu_budget_bytes"][device])
        self.assertLessEqual(result["host_estimated_bytes"],result["host_budget_bytes"])
        return args,result

    def test_qwen_vision_policy_respects_explicit_device_and_model_scope(self):
        from types import SimpleNamespace
        args = make_normal_parser("test").parse_args([])
        model = SimpleNamespace(family="qwen4", layers=48, hidden=2560, intermediate=640, experts=512, topk=10)
        tensors = [memory.Tensor("model.visual.blocks.0.attn.qkv.weight", (24,8),384,"F16")]
        hardware = {0: {"capability":75}}
        for device in (None, "auto", "cpu", "cuda", "cuda:0"):
            args.vision_device = device
            self.assertNotIn("FASTLLM_QWEN4_VISION_DEVICE", auto._qwen_hybrid_defaults(args,model,tensors,hardware,True))
        args.vision_device = None
        self.assertNotIn("FASTLLM_QWEN4_VISION_DEVICE", auto._qwen_hybrid_defaults(args,model,[],hardware,True))
        self.assertEqual(auto._qwen_hybrid_defaults(args,model,tensors,{0:{"capability":89}},True),
                         {"FASTLLM_QWEN38_HYBRID_GRAPH": "1"})

    def test_independent_q8_defaults_and_explicit_choices(self):
        config = json.dumps([dict(key=r"^lm_head\.weight$", dtype="ggml_q8_0")])
        for mtp in ("0", "1"):
            args, plan = self.resolve(options=("--dtype_config", config, "--mtp", mtp))
            policy = plan["automatic"]["hybrid_optimizations"]
            self.assertTrue(args.low_gpu_mem)
            self.assertEqual(policy["FASTLLM_QWEN38_PREFILL_DEQUANT"], "1")
            self.assertEqual(policy["FASTLLM_QWEN38_PREFILL_ARENA"], "1")
            gpu, _ = self.resolve(options=("--dtype_config", config, "--mtp", mtp, "--cuda_embedding"))
            self.assertFalse(gpu.low_gpu_mem)
        _, original = self.resolve()
        self.assertNotIn("FASTLLM_QWEN38_PREFILL_DEQUANT", original["automatic"]["hybrid_optimizations"])
        self.assertNotIn("FASTLLM_QWEN38_PREFILL_ARENA", original["automatic"]["hybrid_optimizations"])
        _, large = self.resolve(capacity=48, options=("--dtype_config", config))
        self.assertNotIn("FASTLLM_QWEN38_PREFILL_ARENA", large["automatic"]["hybrid_optimizations"])
        off = {key:"0" for key in ("FASTLLM_QWEN38_PREFILL_DEQUANT", "FASTLLM_QWEN38_PREFILL_ARENA")}
        _, explicit = self.resolve(options=("--dtype_config", config), environment=off)
        for key, value in off.items():
            self.assertEqual(explicit["automatic"]["hybrid_optimizations"][key], value)

    def test_native_mtp_pressure_improves_chunk_and_preserves_cache(self):
        gpu, baseline = self.resolve(options=("--cuda_embedding",))
        cpu, candidate = self.resolve()
        self.assertFalse(gpu.low_gpu_mem)
        self.assertTrue(cpu.low_gpu_mem)
        self.assertFalse(cpu.cuda_embedding)
        self.assertGreaterEqual(candidate["chunked_prefill_size"],2*baseline["chunked_prefill_size"])
        self.assertGreater(candidate["moe_cuda_cache"],baseline["moe_cuda_cache"])
        self.assertTrue(candidate["automatic"]["low_gpu_mem"])

    def test_native_ordinary_pressure_uses_cpu_embedding_without_shrinking_chunk(self):
        gpu, baseline = self.resolve(options=("--mtp", "0", "--cuda_embedding"))
        cpu, candidate = self.resolve(options=("--mtp", "0"))
        self.assertTrue(cpu.low_gpu_mem)
        self.assertGreaterEqual(candidate["chunked_prefill_size"], baseline["chunked_prefill_size"])
        self.assertGreaterEqual(candidate["moe_cuda_cache"] - baseline["moe_cuda_cache"], GiB)

    def test_prefill_loan_does_not_spend_cache_savings_on_native_embedding(self):
        gpu, normal = self.resolve(workspace_loan=True, options=("--mtp", "0", "--cuda_embedding"))
        cpu, hybrid = self.resolve(workspace_loan=True, options=("--mtp", "0"))
        self.assertTrue(cpu.low_gpu_mem)
        self.assertGreater(hybrid.get("prefill_workspace_loan_bytes", 0), 0)
        self.assertGreaterEqual(hybrid["chunked_prefill_size"], normal["chunked_prefill_size"])
        self.assertGreaterEqual(hybrid["moe_cuda_cache"] - normal["moe_cuda_cache"], GiB)

    def test_resident_mtp_experts_do_not_inflate_cache_loan_minimum(self):
        _, result = self.resolve(workspace_loan=True, options=("--mtp", "3"))
        self.assertGreater(result.get("prefill_workspace_loan_bytes", 0), 0)
        self.assertGreater(result["moe_cuda_cache"], result["prefill_workspace_loan_bytes"])
        self.assertTrue(any(result["runtime_bytes_per_device"]["graphs"].values()))

    def test_phase_reuse_default_is_limited_to_small_single_request_gpu(self):
        _, small = self.resolve()
        _, large = self.resolve(capacity=48)
        _, batch = self.resolve(options=("--max_batch", "2", "--max_context_length", "8192"))
        key = "FASTLLM_QWEN38_PREFILL_REUSE"
        self.assertEqual(small["automatic"]["hybrid_optimizations"][key], "1")
        self.assertNotIn(key, large["automatic"]["hybrid_optimizations"])
        self.assertNotIn(key, batch["automatic"]["hybrid_optimizations"])

    def test_qwen_hybrid_weight_slab_preserves_explicit_override(self):
        for flags, expected in [((),64), (("--cuda_slab","0"),0), (("--cuda_slab","32"),32)]:
            with self.subTest(flags=flags):
                args, plan = self.resolve(capacity=24, options=flags)
                self.assertEqual(args.cuda_slab, expected)
                self.assertEqual(plan["cuda_slab"], expected)
        _, slabs = self.resolve(capacity=24)
        _, direct = self.resolve(capacity=24, options=("--cuda_slab", "0"))
        self.assertLessEqual(direct["chunked_prefill_size"], slabs["chunked_prefill_size"])

    def test_native_embedding_policy_preserves_explicit_and_unconstrained_choices(self):
        for settings in (dict(capacity=48),dict(kind="gguf:23"),
                         dict(options=("--cuda_embedding",)),
                         dict(options=("--chunked_prefill_size","256"))):
            with self.subTest(settings=settings):
                args,_ = self.resolve(**settings)
                self.assertFalse(args.low_gpu_mem)
        args,_ = self.resolve(options=("--low_gpu_mem",))
        self.assertTrue(args.low_gpu_mem)



    def test_auto_thread_selection_uses_actual_pair_before_planning(self):
        from fastllm_pytools import cpu_tuning
        with patch.object(cpu_tuning,"select_threads",return_value=(32,{"selected":32,"method":"numa-moe"})) as select:
            args, result = self.resolve(kind="gguf:23",gguf_routed=True,options=("--threads","-1"))
            self.assertEqual(args.threads,32)
            self.assertEqual(select.call_args.args[:3],(2560,640,21))
            self.assertEqual(select.call_args.kwargs,{"numa":True,"rows":2,"topk":10,"down_type":20})
            self.assertEqual(result["automatic"]["cpu_thread_benchmark"]["method"],"numa-moe")
        with patch.object(cpu_tuning,"select_threads") as select:
            self.resolve(kind="gguf:23",gguf_routed=True,options=("--threads","7"))
            select.assert_not_called()

    def test_hybrid_dispatch_respects_explicit_off_and_budgets_gemm(self):
        _, candidate = self.resolve(kind="gguf:23",gguf_routed=True)
        effective = candidate["automatic"]["hybrid_optimizations"]
        self.assertEqual(effective["FASTLLM_QWEN38_HYBRID_GRAPH"],"1")
        off = {key:"0" for key in auto._QWEN_HYBRID_ENV}
        _, baseline = self.resolve(kind="gguf:23",gguf_routed=True,environment=off)
        self.assertTrue(all(value == "0" for value in baseline["automatic"]["hybrid_optimizations"].values()))
        self.assertEqual(candidate["chunked_prefill_size"],baseline["chunked_prefill_size"])
        self.assertEqual(candidate["workspace_bytes_per_device"]-baseline["workspace_bytes_per_device"],96*(1<<20))
        self.assertLess(candidate["moe_cuda_cache"],baseline["moe_cuda_cache"])
        _, decode = self.resolve(kind="gguf:23",gguf_routed=True,options=("--mtp","0"))


class HybridDispatchPolicyTest(unittest.TestCase):
    def test_hybrid_graph_dispatch_is_independent_of_architecture(self):
        g=memory.Geometry("qwen4",48,262144,2560,512,10,640,[0]*48,[0]*48,4,155648,4096)
        a=types.SimpleNamespace(moe_device="numa",mtp=3)
        t=[memory.Tensor("blk.0.ffn_gate_exps.weight",(512,640,2560),1,"gguf:21")]
        gpu={0:{"capability":75}}
        self.assertTrue(auto._qwen_hybrid_defaults(a,g,t,gpu,True))
        for field,value in (("family","deepseek_v41"),("layers",47),("hidden",4096),("intermediate",768),("topk",8)):
            changed=copy.copy(g);object.__setattr__(changed,field,value)
            self.assertEqual(auto._qwen_hybrid_defaults(a,changed,t,gpu,True),{})
        for hw,numa in (({},True),({i:{"capability":75} for i in range(3)},True),(gpu,False)):
            self.assertEqual(auto._qwen_hybrid_defaults(a,g,t,hw,numa),{})
        for sm in (60, 70, 75, 80, 86, 89, 90, 100, 120, 121):
            with self.subTest(sm=sm):
                single = auto._qwen_hybrid_defaults(a,g,t,{0:{"capability":sm}},True)
                self.assertEqual(single["FASTLLM_QWEN38_HYBRID_GRAPH"], "1")
                self.assertNotIn("FASTLLM_QWEN38_OWNED_PP", single)
                native = [memory.Tensor("model.layers.0.mlp.experts.0.gateup_proj.weight",
                                        (1280,2560),1,"nvfp4")]
                native_defaults = auto._qwen_hybrid_defaults(a,g,native,{0:{"capability":sm}},True)
                self.assertEqual(native_defaults["FASTLLM_QWEN38_HYBRID_GRAPH"], "1")
                self.assertNotIn("FASTLLM_QWEN38_OWNED_PP", native_defaults)
        for left, right in ((75,75),(75,89),(80,80),(89,89),(90,90),(120,120),(121,121)):
            for weights in (t,native):
                with self.subTest(architectures=(left,right),kind=weights[0].kind):
                    dual = auto._qwen_hybrid_defaults(a,g,weights,
                        {0:{"capability":left},1:{"capability":right}},True)
                    for key in ("FASTLLM_QWEN38_HYBRID_GRAPH", "FASTLLM_QWEN38_OWNED_PP",
                                "FASTLLM_QWEN38_REMOTE_GRAPH"):
                        self.assertEqual(dual[key], "1")
        dual = auto._qwen_hybrid_defaults(a,g,t,{0:{"capability":75},1:{"capability":75}},True)
        self.assertEqual(dual["FASTLLM_QWEN38_OWNED_PP"], "1")
        self.assertEqual(dual["FASTLLM_QWEN38_REMOTE_GRAPH"], "1")
        self.assertNotIn("FASTLLM_QWEN38_OWNED_PP", auto._qwen_hybrid_defaults(a,g,t,gpu,True))
        for backend in ("cpu","disk"):
            a.moe_device=backend
            self.assertEqual(auto._qwen_hybrid_defaults(a,g,t,gpu,True),{})

    def test_next_model_does_not_inherit_automatic_dispatch(self):
        owned={key: "1" for key in auto._QWEN_HYBRID_ENV}
        with patch.dict(auto._AUTO_QWEN_ENV_APPLIED,owned,clear=True), \
             patch.dict(os.environ,dict(owned,FASTLLM_QWEN38_HYBRID_GRAPH="0"),clear=True), \
             patch.object(auto,"_resolve_impl",return_value={}):
            auto.resolve(None,None)
            self.assertEqual(os.environ["FASTLLM_QWEN38_HYBRID_GRAPH"],"0")
            for key in owned.keys() - {"FASTLLM_QWEN38_HYBRID_GRAPH"}:
                self.assertNotIn(key, os.environ)
            self.assertEqual(auto._AUTO_QWEN_ENV_APPLIED,{})

    def test_failed_planning_restores_dispatch_environment(self):
        def failed(*args,**kwargs):
            os.environ["FASTLLM_QWEN38_HYBRID_GRAPH"]="1"
            os.environ["FASTLLM_QWEN38_PREFILL_DEQUANT"]="1"
            raise ValueError("capacity")
        with patch.dict(os.environ,{"FASTLLM_QWEN38_HYBRID_GRAPH":"0"},clear=True), \
             patch.object(auto,"_resolve_impl",side_effect=failed):
            with self.assertRaisesRegex(ValueError,"capacity"):
                auto.resolve(None,None)
            self.assertEqual(os.environ["FASTLLM_QWEN38_HYBRID_GRAPH"],"0")
            self.assertNotIn("FASTLLM_QWEN38_PREFILL_DEQUANT",os.environ)


if __name__ == '__main__':
    unittest.main()
