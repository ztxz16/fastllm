"""正式候选证据与三级判定的纯Python回归；固定人工输入，不加载原生核心。"""

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / 'tools'), str(Path(__file__).parent / 'pd')]
from fastllm_pytools.generation_candidates import SCHEMA, request_digest, validate_candidates, validate_trace
from generation_alignment import compare_candidate_outputs
import check_generation as checker


def evidence(token=1, ids=(1, 2, 3, 4, 5), scores=None):
    scores = scores or [-2.0-i*.01 for i in range(5)]
    return dict(schema=SCHEMA, vocab_size=32, token_id=token,
                selected_logprob=dict(zip(ids, scores)).get(token, -4.0),
                top5=[dict(token_id=t, logprob=p) for t, p in zip(ids, scores)])


def request():
    return dict(token_ids=[7, 8], max_new_tokens=2, temperature=.7, top_k=5,
                top_p=1., seed=20261126, eos_token_ids=[], return_candidates=True)


def output(tokens=(1, 1), candidates=None, payload=None):
    steps = [dict(copy.deepcopy(candidates or evidence(t)), index=i, request_id='a'*32, transfer_id='b'*32)
             for i, t in enumerate(tokens)]
    return dict(token_ids=list(tokens), id='a'*32, transfer_id='b'*32, model='fixture-model',
                request_digest=request_digest(payload or request()), candidate_steps=steps)


class CandidateTests(unittest.TestCase):
    def test_exact_accepts_and_skips_candidates_comparison(self):
        result = compare_candidate_outputs(output(), output(), request(), 2)
        self.assertEqual((result['accepted_by'], result['top5_status']), ('exact', 'SKIP'))
        self.assertNotIn('numeric', result)

    def test_sampling_nonmax_mutual_top5_accepts(self):
        result = compare_candidate_outputs(output((1, 2)), output(), request(), 2)
        self.assertEqual((result['accepted_by'], result['exact_status']), ('top5', 'WARNING'))
        self.assertEqual(result['first_divergence_token_1based'], 2)

    def test_near_tie_accepts_after_two_warnings(self):
        a = output((1, 1), evidence(1, (1, 3, 4, 5, 6)))
        b = output((2, 2), evidence(2, (2, 3, 4, 5, 6)))
        result = compare_candidate_outputs(a, b, request(), 2)
        self.assertEqual((result['accepted_by'], result['warning_count']), ('top5_near_tie', 2))

    def test_all_tiers_unsuccessful_is_fail(self):
        a = output((1, 1), evidence(1, (3, 4, 5, 6, 7)))
        b = output((2, 2), evidence(2, (3, 4, 5, 6, 7)))
        result = compare_candidate_outputs(a, b, request(), 2)
        self.assertEqual((result['status'], result['warning_count']), ('FAIL', 3))

    def test_diverged_tail_is_validated_but_not_compared(self):
        a, b = output((1, 2)), output((2, 3))
        a['candidate_steps'][1] = dict(evidence(2, (2, 4, 5, 6, 7)), index=1, request_id='a'*32, transfer_id='b'*32)
        b['candidate_steps'][1] = dict(evidence(3, (3, 8, 9, 10, 11)), index=1, request_id='a'*32, transfer_id='b'*32)
        result = compare_candidate_outputs(a, b, request(), 2)
        self.assertEqual((result['accepted_by'], result['compared_steps'], result['uncompared_steps']), ('top5', 1, 1))

    def test_request_digest_changes_for_sampling(self):
        self.assertNotEqual(request_digest(request()), request_digest(dict(request(), seed=1)))
        self.assertEqual(request_digest(request()), request_digest(dict(request(), stream=True, session_id='opaque')))

    def test_wrong_prompt_digest_fails_even_exact(self):
        a = output(payload=dict(request(), token_ids=[1]))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            compare_candidate_outputs(a, output(), request(), 2)

    def test_mixed_transfer_fails_even_exact(self):
        a = output()
        a['candidate_steps'][1]['transfer_id'] = 'c'*32
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            compare_candidate_outputs(a, output(), request(), 2)

    def test_missing_candidate_does_not_fallback_to_exact(self):
        a = output()
        a.pop('candidate_steps')
        with self.assertRaisesRegex(ValueError, 'missing or incomplete'):
            compare_candidate_outputs(a, output(), request(), 2)

    def test_duplicate_position_rejected(self):
        a = output()
        a['candidate_steps'][1]['index'] = 0
        with self.assertRaisesRegex(ValueError, 'position'):
            validate_trace(a, request())

    def test_duplicate_top5_token_rejected(self):
        value = evidence()
        value['top5'][1] = dict(value['top5'][0])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            validate_candidates(value, 1)

    def test_nonfinite_score_rejected(self):
        value = evidence()
        value['top5'][2]['logprob'] = math.nan
        with self.assertRaisesRegex(ValueError, 'logprob'):
            validate_candidates(value, 1)

    def test_bad_normalization_rejected(self):
        value = evidence(scores=[-.1]*5)
        with self.assertRaisesRegex(ValueError, 'normalization'):
            validate_candidates(value, 1)

    def test_greedy_nonmax_rejected(self):
        payload = dict(request(), temperature=0.)
        a = output((2, 2), payload=payload)
        with self.assertRaisesRegex(ValueError, 'greedy'):
            compare_candidate_outputs(a, a, payload, 2)

    def test_invalid_raw_evidence_preserved_before_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            a = output()
            a['candidate_steps'][1]['index'] = 0
            with self.assertRaises(ValueError):
                checker.compare_output(Path(temp), 'invalid', request(), a, output(), 2)
            self.assertEqual(json.loads((Path(temp)/'invalid.evidence.json').read_text())['actual'], a)

    def test_model_identity_mismatch_rejected(self):
        a = output()
        a['model'] = 'another-model'
        with self.assertRaisesRegex(ValueError, 'model or vocabulary'):
            compare_candidate_outputs(a, output(), request(), 2)


if __name__ == '__main__':
    unittest.main()
