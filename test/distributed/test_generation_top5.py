"""原生有界Top5证据的纯Python校验；不编译、不加载模型或GPU。"""

import copy
import math
import unittest

from generation_alignment import compare_generation_all, compare_generation_top5, top_logprobs
from test_generation_alignment import report, all_failure


def compact(source):
    """/** 将完整测试向量转换为同一步原生候选证据，保留请求与输出。 */"""
    target = copy.deepcopy(source)
    for step in target['steps']:
        values = step.pop('logits')
        maximum = max(values)
        step['top5'] = dict(format='native_top5_v1', vocab_size=len(values), logits_max=maximum,
                            log_sum_exp=math.log(math.fsum(math.exp(v-maximum) for v in values)),
                            candidates=[dict(token_id=i, logit=values[i]) for i in top_logprobs(values, 5)])
    return target


class NativeTop5Tests(unittest.TestCase):
    def test_exact(self):
        a = report([[5.,4.,3.,2.,1.,0.]])
        self.assertEqual(compare_generation_top5(compact(a),compact(a))['accepted_by'], 'exact')
        self.assertEqual(compare_generation_top5(compact(a),compact(a))['top5_status'], 'SKIP')

    def test_top5_preserves_warning(self):
        a, b = report([[2.,1.,0.,-1.,-2.,-3.]]), report([[1.,2.,0.,-1.,-2.,-3.]])
        result = compare_generation_top5(compact(a),compact(b))
        self.assertEqual((result['accepted_by'],result['exact_status'],result['top5_near_tie_status']),
                         ('top5','WARNING','SKIP'))
        self.assertEqual(result['candidate_checks'], compare_generation_all(a,b)['candidate_checks'])

    def test_near_tie_uses_same_rule(self):
        a, b = report([[10.,0.,-1.,-2.,-3.,-4.]]), report([[-4.,0.,-1.,-2.,-3.,10.]])
        result = compare_generation_top5(compact(a),compact(b))
        self.assertEqual((result['accepted_by'],result['warning_count']),('top5_near_tie',2))
        self.assertEqual(result['candidate_checks'], compare_generation_all(a,b)['candidate_checks'])

    def test_all_three_failed(self):
        a, b = all_failure()
        result = compare_generation_top5(compact(a),compact(b))
        self.assertEqual((result['status'],result['warning_count']),('FAIL',3))
        self.assertEqual(result['candidate_checks'],compare_generation_all(a,b)['candidate_checks'])
        self.assertNotIn('max_abs_error',result)

    def test_first_divergence_only(self):
        a = report([[2.,1.,0.,-1.,-2.,-3.]]*3)
        b = report([[2.,1.,0.,-1.,-2.,-3.],[1.,2.,0.,-1.,-2.,-3.],[-100.,-90.,-80.,-70.,-60.,100.]])
        result = compare_generation_top5(compact(a),compact(b))
        self.assertEqual((result['first_divergence_token_1based'],result['uncompared_steps']), (2,1))
        self.assertEqual(result['accepted_by'],'top5')

    def test_invalid_tail_cannot_hide_behind_exact(self):
        a = compact(report([[5.,4.,3.,2.,1.,0.]]*2))
        a['steps'][1]['top5']['log_sum_exp'] = math.nan
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            compare_generation_top5(a,a)

    def test_missing_candidates_is_functional_error(self):
        a = compact(report([[5.,4.,3.,2.,1.,0.]]))
        a['steps'][0]['top5']['candidates'].pop()
        with self.assertRaisesRegex(ValueError,'five candidates'):
            compare_generation_top5(a,a)

    def test_duplicate_candidates_rejected(self):
        a = compact(report([[5.,4.,3.,2.,1.,0.]]))
        a['steps'][0]['top5']['candidates'][1]['token_id'] = 0
        with self.assertRaisesRegex(ValueError,'duplicate'):
            compare_generation_top5(a,a)

    def test_bad_normalizer_rejected(self):
        a = compact(report([[5.,4.,3.,2.,1.,0.]]))
        a['steps'][0]['top5']['log_sum_exp'] = 0
        with self.assertRaisesRegex(ValueError,'exceed one'):
            compare_generation_top5(a,a)

    def test_request_mismatch_rejected(self):
        a = compact(report([[5.,4.,3.,2.,1.,0.]]))
        b = copy.deepcopy(a); b['request']['seed'] = 99
        with self.assertRaisesRegex(ValueError,'configuration differ'):
            compare_generation_top5(a,b)

    def test_forced_trace_rejected(self):
        a = compact(report([[5.,4.,3.,2.,1.,0.]]))
        a['teacher_forced_tokens'] = []
        with self.assertRaisesRegex(ValueError,'teacher-forced'):
            compare_generation_top5(a,a)

    def test_invalid_token_type_rejected(self):
        a = compact(report([[0.,5.,4.,3.,2.,1.]]))
        a['steps'][0]['token_id'] = True
        with self.assertRaisesRegex(ValueError,'candidate token'):
            compare_generation_top5(a,a)

    def test_tied_candidates_use_lower_token_id(self):
        a = compact(report([[5.,5.,4.,3.,2.,1.]]))
        self.assertEqual(compare_generation_top5(a,a)['accepted_by'], 'exact')
        a['steps'][0]['top5']['candidates'][:2] = reversed(a['steps'][0]['top5']['candidates'][:2])
        with self.assertRaisesRegex(ValueError,'unordered'):
            compare_generation_top5(a,a)

    def test_vocabulary_must_match_each_step(self):
        a = compact(report([[5.,4.,3.,2.,1.,0.]]*2))
        a['steps'][1]['top5']['vocab_size'] += 1
        with self.assertRaisesRegex(ValueError,'vocabulary'):
            compare_generation_top5(a,a)


if __name__ == '__main__':
    unittest.main()
