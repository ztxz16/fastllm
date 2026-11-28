"""实际HTTP/SSE适配回归；只模拟原生生成事件，不运行模型或原生核心。"""

from http.server import ThreadingHTTPServer
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import urllib.error

from test_generation_candidates import request, evidence
from fastllm_pytools.pd import router as adapter
from fastllm_pytools.generation_candidates import validate_trace
import check_generation as checker


class Tokenizer:
    def __len__(self):
        return 32

    def decode(self, ids, **kwargs):
        return ''.join(chr(65+t) for t in ids)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.mode = 'valid'
        self.ready = threading.Event()
        router = SimpleNamespace(token='fixture-secret', model_id='fixture-model', tokenizer=Tokenizer(),
                                 timeout=5, attempts=1, start=lambda: None, close=lambda: None)
        router.prepare = lambda body: adapter.Router.prepare(router, body)

        def generate(payload, budget, **kwargs):
            for index in range(payload['max_new_tokens']):
                row = dict(request='a'*32, transfer='b'*32, index=index, token_ids=[1],
                           finish_reason='length' if index == payload['max_new_tokens']-1 else None)
                if payload.get('return_candidates') and self.mode != 'missing':
                    row['candidates'] = evidence()
                if self.mode == 'identity' and index == 1:
                    row['transfer'] = 'c'*32
                yield row

        router.generate = generate

        def server(address, handler):
            self.server = ThreadingHTTPServer(address, handler)
            self.ready.set()
            return self.server

        patches = [mock.patch.object(adapter, 'ThreadingHTTPServer', side_effect=server),
                   mock.patch.object(adapter, 'RetryBudget', side_effect=lambda *a: SimpleNamespace(cancelled=False))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.thread = threading.Thread(target=adapter.serve, args=(router, '127.0.0.1', 0), daemon=True)
        self.thread.start()
        self.assertTrue(self.ready.wait(5))
        self.addCleanup(self.stop)
        self.url = 'http://127.0.0.1:' + str(self.server.server_port)

    def stop(self):
        self.server.shutdown()
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())

    def fetch(self, streaming=False, **kwargs):
        payload = dict(request(), return_token_ids=True, stream=streaming, **kwargs)
        result = checker.request(self.url, 'fixture-secret', payload)
        return payload, result

    def test_nonstream_transports_all_candidates(self):
        payload, result = self.fetch()
        self.assertEqual(len(validate_trace(result, payload)), 2)

    def test_sse_transports_same_schema(self):
        payload, result = self.fetch(True)
        self.assertEqual(len(validate_trace(result, payload)), 2)
        self.assertEqual(len(result['arrivals_s']), 2)

    def test_default_request_still_works_without_candidate_fields(self):
        payload = dict(request(), return_token_ids=True, return_candidates=False)
        result = checker.request(self.url, 'fixture-secret', payload)
        self.assertEqual(result['token_ids'], [1, 1])
        self.assertNotIn('candidate_steps', result['response'])

    def test_missing_evidence_fails_nonstream(self):
        self.mode = 'missing'
        with self.assertRaises(urllib.error.HTTPError):
            self.fetch()

    def test_identity_change_cannot_finish_sse(self):
        self.mode = 'identity'
        with self.assertRaisesRegex(RuntimeError, 'without token IDs and DONE'):
            self.fetch(True)

    def test_invalid_switch_rejected_before_generation(self):
        with self.assertRaises(urllib.error.HTTPError):
            self.fetch(return_candidates=1)


if __name__ == '__main__':
    unittest.main()
