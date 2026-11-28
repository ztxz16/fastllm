"""模拟协调器验证正式Session的候选观察、异常清理与旧接口兼容。"""

import unittest
import test_qwen3_session as fixture


class CandidateSessionTests(unittest.TestCase):
    setUp = fixture.SessionTests.setUp
    session = fixture.SessionTests.session

    def test_native_final_candidates_without_callback(self):
        with self.session('candidate_normal') as session:
            result = session.generate(dict(self.request, return_candidates=True))
            self.assertEqual(result['steps'][0]['candidates']['token_id'], result['token_ids'][0])

    def test_step_callback_and_token_callback_share_output(self):
        with self.session('candidate_normal') as session:
            tokens, steps = [], []
            result = session.generate(dict(self.request, return_candidates=True), on_token=tokens.append, on_step=steps.append)
            self.assertEqual(tokens, result['token_ids'])
            self.assertEqual(steps[0]['candidates'], result['steps'][0]['candidates'])

    def test_legacy_coordinator_rejected_before_submission(self):
        with self.session() as session:
            with self.assertRaisesRegex(ValueError, 'rebuild'):
                session.generate(dict(self.request, return_candidates=True))
            self.assertEqual(session.generate(self.request)['token_ids'], [1])

    def test_malformed_event_disposes_session(self):
        session = self.session('candidate_bad_token').__enter__()
        with self.assertRaisesRegex(ValueError, 'another token'):
            session.generate(dict(self.request, return_candidates=True), on_step=lambda step: None)
        self.assertEqual(session.state, 'failed')

    def test_final_mismatch_disposes_session(self):
        session = self.session('candidate_final_mismatch').__enter__()
        with self.assertRaisesRegex(RuntimeError, 'differ from final'):
            session.generate(dict(self.request, return_candidates=True), on_step=lambda step: None)
        self.assertEqual(session.state, 'failed')

    def test_missing_final_disposes_session(self):
        session = self.session('candidate_missing_final').__enter__()
        with self.assertRaisesRegex(RuntimeError, 'steps missing'):
            session.generate(dict(self.request, return_candidates=True))
        self.assertEqual(session.state, 'failed')


if __name__ == '__main__':
    unittest.main()
