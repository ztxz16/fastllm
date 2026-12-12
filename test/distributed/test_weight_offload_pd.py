"""检查 CPU 权重卸载的 PD 健康探测。仅替换 HTTP 传输，不加载模型。"""

import io
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from run_weight_offload_pd import probe_health


class HealthProbeTests(unittest.TestCase):
    """通过正式 PD 客户端构造请求，逐项核对认证、可重试状态和错误传播。"""

    def test_authenticated_request(self):
        response = io.BytesIO(b'{"role":"p","healthy":true,"model":"moe"}')
        with patch('urllib.request.urlopen', return_value=response) as send:
            self.assertEqual(probe_health('p', 8888, 'fixture-token')['model'], 'moe')
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, 'http://127.0.0.1:8888/health')
        self.assertEqual(request.get_header('Authorization'), 'Bearer fixture-token')

    def test_fail_fast_on_http_error(self):
        for status in (401, 403, 404, 500):
            error = HTTPError('/health', status, 'error', {}, io.BytesIO())
            with self.subTest(status=status), patch('urllib.request.urlopen', side_effect=error):
                with self.assertRaisesRegex(RuntimeError, f'd: /health HTTP {status}'):
                    probe_health('d', 8888, 'fixture-token')
                self.assertTrue(error.closed)

    def test_retry_while_starting(self):
        for error in (HTTPError('/health', 503, 'starting', {}, io.BytesIO()),
                      URLError('connection refused'), TimeoutError()):
            with self.subTest(error=error), patch('urllib.request.urlopen', side_effect=error):
                self.assertIsNone(probe_health('p', 8888, 'fixture-token'))

    def test_reject_wrong_role_and_invalid_health(self):
        for body in (b'{"role":"d","healthy":true}', b'{"role":"p","healthy":false}'):
            with self.subTest(body=body), patch('urllib.request.urlopen', return_value=io.BytesIO(body)):
                with self.assertRaisesRegex(RuntimeError, 'invalid /health'):
                    probe_health('p', 8888, 'fixture-token')
