import argparse
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from fastllm_pytools.util import _kvmem_arg, _kvmem_options, make_normal_parser


class KvMemCliTest(unittest.TestCase):
    def setUp(self):
        self.parser = make_normal_parser("test")
        self.model = Mock()
        self.model.get_max_input_len.return_value = 1048576
        self.model.get_type.return_value = "qwen4_exp"

    def options(self, value, *extra):
        args = self.parser.parse_args(["model", "--kvmem", value, *extra])
        return _kvmem_options(args, self.model)

    def test_resident_limit_is_per_request(self):
        for batch in ("1", "4"):
            options = self.options("4096", "--tokens", "65536", "--max_batch", batch,
                                   "--chunked_prefill_size", "1024")
            self.assertEqual(options, dict(max_tokens=65536, resident_tokens=4096,
                                           prefill_tokens=1024, host_mib="auto"))
        self.assertEqual(self.options("4096")["max_tokens"], 1048576)
        self.model.get_max_input_len.return_value = 16384
        self.assertEqual(self.options("4096", "--tokens", "65536")["max_tokens"], 16384)

    def test_json_limits_are_preserved(self):
        original = dict(max_tokens=8192, resident_tokens=4096, prefill_tokens=256, host_mib=123)
        self.assertEqual(self.options(json.dumps(original), "--chunked_prefill_size", "1024"), original)
        self.assertEqual(self.options("{}"), {})
        self.assertEqual(self.options('{"enabled":false}'), {"enabled": False})

    def test_invalid_budgets(self):
        for value in ("0", "-1", "2147483648", "4096.0", "true", "null", "[]", "4k"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                _kvmem_arg(value)
        with self.assertRaisesRegex(ValueError, "divisible"):
            self.options("4097")
        with self.assertRaisesRegex(ValueError, "context"):
            self.options("4096", "--tokens", "2048")
        with self.assertRaisesRegex(ValueError, "kv_cache_limit"):
            self.options("4096", "--kv_cache_limit", "1g")

    def test_sparse_retrieval_fits_remaining_pages(self):
        self.model.get_type.return_value = "qwen3_5"
        options = self.options("4096", "--chunked_prefill_size", "1024")
        self.assertEqual(options["retrieval_tokens"], 4096 - 128 - 2048 - 1024 - 128)


if __name__ == "__main__":
    unittest.main()
