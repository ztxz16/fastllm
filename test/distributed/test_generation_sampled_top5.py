"""采样候选与vLLM返回集合比较的纯Python回归；不编译或加载模型。"""

import ast
import copy
import math
import os
from pathlib import Path
import unittest
import warnings

from generation_alignment import (candidate_check, compare_generation_sampled_top5,
                                  _native_sampled_logprobs)
from test_generation_alignment import report
from test_generation_top5 import compact


def sampled(values, token):
    """/** 构造带真实已选Token分数的有界自由生成测试向量。 */"""
    result = compact(report([values], [token]))
    result['request'].update(temperature=0.8, top_k=20, seed=20261130)
    result['steps'][0]['top5']['sampled_token'] = dict(token_id=token, logit=values[token])
    return result


class SampledTop5Tests(unittest.TestCase):
    def test_exact_preserves_skip(self):
        a = sampled([5., 4., 3., 2., 1., 0., -.05], 5)
        r = compare_generation_sampled_top5(a, a)
        self.assertEqual((r['accepted_by'], r['top5_status'], r['top5_near_tie_status']),
                         ('exact', 'SKIP', 'SKIP'))

    def test_mutual_membership(self):
        a, b = (sampled([5., 4., 3., 2., 1., 0., -.05], t) for t in (0, 1))
        r = compare_generation_sampled_top5(a, b)
        self.assertEqual((r['accepted_by'], r['warning_count']), ('top5', 1))

    def test_returned_set_minimum_includes_sampled_token(self):
        a, b = (sampled([5., 4., 3., 2., 1., 0., -.05], t) for t in (5, 6))
        r = compare_generation_sampled_top5(a, b)
        self.assertEqual((r['accepted_by'], r['warning_count']), ('top5_near_tie', 2))
        self.assertEqual(r['near_tie_accepted_directions'], 2)
        check = r['candidate_checks'][0]
        self.assertEqual(check['other_cutoff_logprob'], r['returned_logprobs']['reference'][6])
        self.assertLess(check['other_cutoff_logprob'], r['returned_logprobs']['reference'][4])

    def test_one_failed_direction_fails_case(self):
        a, b = (sampled([5., 4., 3., 2., 1., 0., -.5], t) for t in (5, 6))
        r = compare_generation_sampled_top5(a, b)
        self.assertEqual((r['status'], r['warning_count']), ('FAIL', 3))
        self.assertEqual([c['accepted'] for c in r['candidate_checks']], [True, False])
        self.assertNotIn('numeric', r['comparisons'])

    def test_first_divergence_only(self):
        a, b = (sampled([5., 4., 3., 2., 1., 0., -.05], t) for t in (5, 6))
        for r, token in ((a, 0), (b, 6)):
            tail = sampled([5., 4., 3., 2., 1., 0., -20.], token)
            r['steps'] += tail['steps']
            r['token_ids'] += tail['token_ids']
            r['request']['max_new_tokens'] = 2
            r['text'] = str(r['token_ids'])
        r = compare_generation_sampled_top5(a, b)
        self.assertEqual((r['accepted_by'], r['first_divergence_token_1based'], r['uncompared_steps']),
                         ('top5_near_tie', 1, 1))

    def test_missing_sampled_score_not_accepted(self):
        a = sampled([5., 4., 3., 2., 1., 0.], 5)
        del a['steps'][0]['top5']['sampled_token']
        with self.assertRaisesRegex(ValueError, 'sampled token evidence'):
            compare_generation_sampled_top5(a, a)

    def test_conflicting_duplicate_score_rejected(self):
        a = sampled([5., 4., 3., 2., 1., 0.], 0)
        a['steps'][0]['top5']['sampled_token']['logit'] -= .1
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            compare_generation_sampled_top5(a, a)

    def test_nonfinite_score_rejected(self):
        a = sampled([5., 4., 3., 2., 1., 0.], 5)
        a['steps'][0]['top5']['sampled_token']['logit'] = math.nan
        with self.assertRaisesRegex(ValueError, 'nonfinite sampled'):
            compare_generation_sampled_top5(a, a)

    def test_sampled_identity_rejected(self):
        a = sampled([5., 4., 3., 2., 1., 0.], 5)
        a['steps'][0]['top5']['sampled_token']['token_id'] = 4
        with self.assertRaisesRegex(ValueError, 'sampled token evidence'):
            compare_generation_sampled_top5(a, a)

    def test_truncated_output_rejected(self):
        a = sampled([5., 4., 3., 2., 1., 0.], 5)
        a['request']['max_new_tokens'] = 2
        with self.assertRaisesRegex(ValueError, 'missing output'):
            compare_generation_sampled_top5(a, a)

    def test_sampling_configuration_preserved(self):
        a = sampled([5., 4., 3., 2., 1., 0.], 5)
        b = copy.deepcopy(a)
        b['request']['seed'] += 1
        with self.assertRaisesRegex(ValueError, 'configuration differ'):
            compare_generation_sampled_top5(a, b)

    def test_returned_set_deduplicates_token(self):
        a = sampled([5., 4., 3., 2., 1., 0.], 0)
        self.assertEqual(len(_native_sampled_logprobs(a['steps'][0], 0, 6)), 5)

    def test_missing_dictionary_does_not_pass(self):
        self.assertFalse(candidate_check(5, {5: -.2}, {}, .1)['accepted'])
        self.assertFalse(candidate_check(5, {}, {0: -.2}, .1)['accepted'])

    def _check_upstream(self, offset, tol, level, chosen=(5, 6)):
        path = os.environ.get('VLLM_COMPARE_SOURCE')
        if not path:
            self.skipTest('需提供VLLM_COMPARE_SOURCE以对照已归档官方原文')
        tree = ast.parse(Path(path).read_text())
        names = {'_logprob_value', '_in_topk_or_near_tie', '_topk_token_sets_match', 'check_logprobs_close'}
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        self.assertEqual({n.name for n in functions}, names)
        module = ast.Module(body=[ast.ImportFrom(module='__future__',
            names=[ast.alias(name='annotations')], level=0), *functions], type_ignores=[])
        namespace = dict(warnings=warnings, Logprob=type('Logprob', (), {}))
        exec(compile(ast.fix_missing_locations(module), path, 'exec'), namespace)
        a, b = (sampled([5., 4., 3., 2., 1., 0., -offset], t) for t in chosen)
        result = compare_generation_sampled_top5(a, b)
        records = [(r['token_ids'], r['text'], [_native_sampled_logprobs(
            r['steps'][0], r['token_ids'][0], 7)]) for r in (a, b)]
        accepted = True
        try:
            namespace['check_logprobs_close'](outputs_0_lst=[records[0]], outputs_1_lst=[records[1]],
                name_0='PD', name_1='full', warn_on_mismatch=False, near_tie_tol=tol)
        except AssertionError:
            accepted = False
        self.assertEqual(accepted, result[level + '_status'] == 'PASS')

    def test_upstream_strict_acceptance(self):
        self._check_upstream(.05, 0., 'top5', chosen=(0, 1))

    def test_upstream_strict_far_pair(self):
        self._check_upstream(.5, 0., 'top5')

    def test_upstream_near_tie_acceptance(self):
        self._check_upstream(.05, .1, 'top5_near_tie')

    def test_upstream_near_tie_rejection(self):
        self._check_upstream(.5, .1, 'top5_near_tie')


if __name__ == '__main__':
    unittest.main()
