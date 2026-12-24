import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import MagicMock, patch


TOOLS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "tools")
)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from fastllm_pytools.util import make_normal_llm_model, make_normal_parser


class SpeculativeDraftCliAliasesTest(unittest.TestCase):
    def test_strict_thinking_preserves_model_default_unless_overridden(self):
        parser = make_normal_parser("test")
        self.assertIsNone(parser.parse_args([]).enable_strict_thinking)
        for flag, expected in (("--enable-strict-thinking", True), ("--no-strict-thinking", False)):
            self.assertIs(parser.parse_args([flag]).enable_strict_thinking, expected)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--enable-strict-thinking", "--no-strict-thinking"])

    def test_dfly2_width_is_scoped_to_the_requested_model(self):
        with tempfile.TemporaryDirectory() as target, tempfile.TemporaryDirectory() as other:
            self.write_draft_config(target, {"model_type": "hy_v4_flash", "architectures": ["HYV4FlashForCausalLM"]})
            self.write_draft_config(other, {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]})
            api = types.ModuleType("ftllm")
            api.llm = MagicMock()
            def load(directory, *options):
                args = make_normal_parser("test").parse_args([directory, "--device", "cuda", *options])
                make_normal_llm_model(args)
                return api.llm.model.call_args.kwargs
            with patch.dict(sys.modules, {"ftllm": api}), patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                self.assertEqual(load(target, "--speculative_algorithm", "dfly2", "--draft_tokens", "5")["dfly2_block_size"], 6)
                self.assertNotIn("dfly2_block_size", load(target))
                self.assertNotIn("dfly2_block_size", load(other))
                with self.assertRaisesRegex(ValueError, "requires a HY4-Flash"):
                    load(other, "--speculative_algorithm", "dfly2")

    def test_dspark_parallel_aliases_and_limits(self):
        parser = make_normal_parser("test")
        for mode in ("tp", "dp"):
            for flag in (f"--dspark_{mode}_size", f"--dspark-{mode}-size"):
                for ranks in (1, 2, 4, 8):
                    args = parser.parse_args([flag, str(ranks)])
                    self.assertEqual(getattr(args, f"dspark_{mode}_size"), ranks)
                for invalid in ("0", "-1", "bad"):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        parser.parse_args([flag, invalid])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--dspark_tp_size", "8", "--dspark_dp_size", "8"])

    def test_mtp_confidence_is_optional_and_validates_probability(self):
        parser = make_normal_parser("test")
        self.assertIsNone(parser.parse_args([]).mtp_min_p)
        for flag in ("--mtp_min_p", "--mtp-min-p", "--draft_min_p", "--draft-min-p"):
            self.assertEqual(parser.parse_args([flag, "auto"]).mtp_min_p, "auto")
            for value in ("0", "0.5", "1"):
                self.assertEqual(parser.parse_args([flag, value]).mtp_min_p, float(value))
            for value in ("-0.1", "1.1", "nan", "inf", "invalid"):
                with self.subTest(flag=flag, value=value), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        parser.parse_args([flag, value])

    def test_muse_dflash2_kvmem_config_and_limits(self):
        with tempfile.TemporaryDirectory() as target, tempfile.TemporaryDirectory() as draft:
            self.write_draft_config(target, {"model_type": "muse_glimmer", "architectures": ["MuseGlimmerForConditionalGeneration"]})
            self.write_draft_config(draft, {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 16}})
            parser = make_normal_parser("test")
            api = types.ModuleType("ftllm")
            api.llm = MagicMock()
            model = api.llm.model.return_value
            model.get_type.return_value = "muse_glimmer"
            model.get_max_input_len.return_value = 131072
            opts = [target, "--draft", draft, "--draft_tokens", "3", "--kvmem", "4096",
                    "--tokens", "65536", "--chunked_prefill_size", "1024", "--max_batch", "4"]
            with patch.dict(sys.modules, {"ftllm": api}), patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                args = parser.parse_args([*opts, "--device", "cuda"])
                make_normal_llm_model(args)
                self.assertEqual((args.speculative_algorithm, args.atype), ("dflash", "bfloat16"))
                self.assertEqual(os.environ["FASTLLM_DFLASH_BLOCK_SIZE"], "4")
                model.set_kvmem.assert_called_once_with(resident_tokens=4096, max_tokens=65536,
                                                         host_mib="auto", prefill_tokens=1024)
                api.llm.set_cuda_graph.assert_called_once_with(True)
                with patch.dict(os.environ, {"FASTLLM_CUDA_GRAPH": "0"}):
                    make_normal_llm_model(parser.parse_args([*opts, "--device", "cuda"]))
                    api.llm.set_cuda_graph.assert_called_with(False)
                self.assertNotIn("FASTLLM_DFLASH_ADAPTIVE", os.environ)
                make_normal_llm_model(parser.parse_args([*opts, "--device", "cuda", "--draft_min_p", "auto"]))
                self.assertEqual(os.environ["FASTLLM_DFLASH_ADAPTIVE"], "1")
                self.assertNotIn("FASTLLM_QWEN4_MTP_MIN_P", os.environ)
                make_normal_llm_model(parser.parse_args([*opts, "--device", "cuda", "--draft_min_p", "0"]))
                self.assertEqual(os.environ["FASTLLM_DFLASH_ADAPTIVE"], "0")
                make_normal_llm_model(parser.parse_args([*opts, "--device", "cuda"]))
                self.assertNotIn("FASTLLM_DFLASH_ADAPTIVE", os.environ)
                with self.assertRaisesRegex(ValueError, "--draft_min_p requires"):
                    make_normal_llm_model(parser.parse_args([*opts, "--device", "cuda", "--draft_min_p", "0.5"]))
                for extra, message in ((["--device", "cpu"], "single CUDA"),
                                       (["--device", "cuda", "--tp", "cuda:0,1"], "single CUDA"),
                                       (["--device", "cuda", "--atype", "float16"], "BF16"),
                                       (["--device", "cuda", "--kv_cache_dtype", "fp8_e4m3"], "BF16")):
                    with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                        make_normal_llm_model(parser.parse_args([*opts, *extra]))

    def test_qwen4_dflash_passes_threshold_to_loader(self):
        with tempfile.TemporaryDirectory() as target, tempfile.TemporaryDirectory() as draft:
            self.write_draft_config(target, {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]})
            self.write_draft_config(draft, {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}})
            api = types.ModuleType("ftllm")
            api.llm = MagicMock()
            parser = make_normal_parser("test")
            with patch.dict(sys.modules, {"ftllm": api}), patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                make_normal_llm_model(parser.parse_args([target, "--device", "cuda", "--draft", draft]))
                self.assertNotIn("FASTLLM_QWEN4_MTP_MIN_P", os.environ)
                args = parser.parse_args([target, "--device", "cuda", "--draft", draft, "--draft_min_p", "0.5"])
                make_normal_llm_model(args)
                self.assertEqual(args.speculative_algorithm, "dflash")
                self.assertEqual(os.environ["FASTLLM_QWEN4_MTP_MIN_P"], "0.5")
                make_normal_llm_model(parser.parse_args([target, "--device", "cuda", "--draft", draft, "--draft_min_p", "auto"]))
                self.assertEqual(os.environ["FASTLLM_QWEN4_MTP_MIN_P"], "auto")
                # Omitting --draft_min_p on a later model load must not inherit stale auto/threshold state.
                make_normal_llm_model(parser.parse_args([target, "--device", "cuda", "--draft", draft]))
                self.assertNotIn("FASTLLM_QWEN4_MTP_MIN_P", os.environ)
                make_normal_llm_model(parser.parse_args([target, "--device", "cuda", "--mtp", "3", "--draft_min_p", "auto"]))
                self.assertEqual(os.environ["FASTLLM_QWEN4_MTP_MIN_P"], "auto")
                make_normal_llm_model(parser.parse_args([target, "--device", "cuda", "--draft", draft, "--draft_min_p", "0"]))
                self.assertEqual(float(os.environ["FASTLLM_QWEN4_MTP_MIN_P"]), 0.0)
                make_normal_llm_model(parser.parse_args([target, "--device", "cuda", "--speculative_algorithm", "off", "--draft_min_p", "auto"]))
                self.assertNotIn("FASTLLM_QWEN4_MTP_MIN_P", os.environ)
                with self.assertRaisesRegex(ValueError, "--draft_min_p auto requires"):
                    make_normal_llm_model(parser.parse_args([target, "--device", "cuda", "--draft_min_p", "auto"]))
                with self.assertRaisesRegex(ValueError, "--draft_min_p requires"):
                    make_normal_llm_model(parser.parse_args([target, "--device", "cuda", "--draft_min_p", "0.5"]))

    def test_draft_threshold_preserves_caller_environment(self):
        with tempfile.TemporaryDirectory() as target:
            self.write_draft_config(target, {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]})
            api = types.ModuleType("ftllm")
            api.llm = MagicMock()
            parser = make_normal_parser("test")
            key = "FASTLLM_QWEN4_MTP_MIN_P"
            glm_key = "FASTLLM_GLM5_NEXT_MTP_MIN_P"

            def load(*options):
                make_normal_llm_model(parser.parse_args([target, "--device", "cuda", "--mtp", "3", *options]))
                return os.environ.get(key)

            with patch.dict(sys.modules, {"ftllm": api}), \
                    patch.dict(os.environ, {key: "0.4", glm_key: "0.7"}, clear=True), \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(load(), "0.4")
                self.assertEqual(load("--draft_min_p", "auto"), "auto")
                self.assertEqual(load(), "0.4")
                self.assertEqual(float(load("--draft_min_p", "0")), 0.0)
                os.environ[key] = "0.6"
                self.assertEqual(load(), "0.6")
                self.assertEqual(os.environ[glm_key], "0.7")

    def configure_without_target(self, argv):
        args = make_normal_parser("test").parse_args(argv)
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as error:
            make_normal_llm_model(args)
        self.assertEqual(error.exception.code, 0)
        return args

    def write_draft_config(self, directory, config):
        with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as file:
            json.dump(config, file)

    def write_mtp_checkpoint(self, directory):
        self.write_draft_config(directory, {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "mtp_num_hidden_layers": 1,
        })
        path = os.path.join(directory, "mtp.safetensors")
        with open(path, "wb") as file:
            file.write(b"")
        return path

    def test_short_draft_aliases(self):
        draft_path = "/models/qwen-dflash2"

        for option in ("--draft", "--draft_model_path"):
            with self.subTest(option=option):
                args = make_normal_parser("test").parse_args(
                    [option, draft_path]
                )
                self.assertEqual(
                    args.speculative_draft_model_path,
                    draft_path,
                )

    def test_draft_tokens_is_positive(self):
        args = make_normal_parser("test").parse_args(
            ["--draft_tokens", "5"]
        )
        self.assertEqual(args.draft_tokens, 5)

    def test_explicit_off_overrides_stale_draft_options_and_environment(self):
        stale_env = {
            "FASTLLM_DSPARK_MODEL_PATH": "/stale/dspark",
            "FASTLLM_DSPARK_TOKENS": "4",
            "FASTLLM_DSPARK_CONFIDENCE_THRESHOLD": "0.5",
            "FASTLLM_DFLASH_MODEL_PATH": "/stale/dflash",
            "FASTLLM_DFLASH_BLOCK_SIZE": "8",
        }
        for flag in ("--speculative_algorithm", "--speculative-algorithm"):
            with self.subTest(flag=flag), patch.dict(os.environ, stale_env, clear=True):
                args = self.configure_without_target([
                    flag, "off", "--mtp", "3", "--dspark", "5",
                    "--draft", "/missing/draft", "--draft_tokens", "7", "--draft_min_p", "auto",
                ])
                self.assertEqual(args.mtp, 0)
                self.assertEqual(args.dspark, 0)
                self.assertEqual(args.draft_tokens, -1)
                self.assertIsNone(args.mtp_min_p)
                self.assertEqual(args.speculative_algorithm, "")
                self.assertEqual(args.speculative_draft_model_path, "")
                for name in stale_env:
                    self.assertNotIn(name, os.environ)

    def test_dflash_uses_checkpoint_default_when_unspecified(self):
        with tempfile.TemporaryDirectory() as draft_path:
            self.write_draft_config(draft_path, {
                "architectures": ["DFlash2DraftModel"],
                "dflash_config": {"block_size": 8},
            })
            with patch.dict(os.environ, {}, clear=True):
                self.configure_without_target(["--draft", draft_path])
                self.assertEqual(os.environ["FASTLLM_DFLASH_BLOCK_SIZE"], "8")

    def test_dflash_converts_actual_draft_tokens_to_block_size(self):
        with tempfile.TemporaryDirectory() as draft_path:
            self.write_draft_config(draft_path, {
                "architectures": ["DFlash2DraftModel"],
                "dflash_config": {"block_size": 8},
            })
            with patch.dict(os.environ, {}, clear=True):
                self.configure_without_target([
                    "--draft", draft_path,
                    "--draft_tokens", "5",
                ])
                self.assertEqual(os.environ["FASTLLM_DFLASH_BLOCK_SIZE"], "6")

    def test_external_dspark_preserves_trained_block_for_candidate_prefix(self):
        with tempfile.TemporaryDirectory() as draft_path:
            for block in (7, 8):
                self.write_draft_config(draft_path, {
                    "architectures": ["DSparkDraftModel"], "block_size": block,
                })
                config_path = os.path.join(draft_path, "config.json")
                with open(config_path, "rb") as file:
                    original = file.read()
                for flag in ("--draft_tokens", "--dspark"):
                    for tokens in (1, 3, 5, block):
                        with self.subTest(block=block, flag=flag, tokens=tokens), \
                                patch.dict(os.environ, {}, clear=True):
                            args = self.configure_without_target([
                                "--draft", draft_path, flag, str(tokens),
                                "--speculative_dspark_block_size", str(block),
                                "--speculative_dspark_confidence_threshold", "0",
                            ])
                            self.assertEqual(os.environ["FASTLLM_DSPARK_CONFIDENCE_THRESHOLD"], "0.0")
                            self.assertEqual(args.draft_tokens, tokens)
                            self.assertEqual(os.environ["FASTLLM_DSPARK_TOKENS"], str(tokens))
                            self.assertEqual(os.environ["FASTLLM_DSPARK_MODEL_PATH"], draft_path)
                            with open(config_path, "rb") as file:
                                self.assertEqual(file.read(), original)

    def test_external_dspark_rejects_block_override_and_invalid_candidate_counts(self):
        with tempfile.TemporaryDirectory() as draft_path:
            self.write_draft_config(draft_path, {
                "architectures": ["DSparkDraftModel"], "block_size": 7,
            })
            cases = [
                (["--draft_tokens", "10"], "checkpoint block_size"),
                (["--dspark", "10"], "checkpoint block_size"),
                (["--dspark", "3", "--draft_tokens", "5"], "different token counts"),
                (["--dspark", "3", "--speculative_dspark_block_size", "3"], "match the checkpoint"),
                (["--speculative_dspark_confidence_threshold", "nan"], "confidence_threshold"),
            ]
            for options, message in cases:
                with self.subTest(options=options), patch.dict(os.environ, {}, clear=True):
                    args = make_normal_parser("test").parse_args(["--draft", draft_path, *options])
                    with self.assertRaisesRegex(ValueError, message):
                        make_normal_llm_model(args)

    def test_external_dspark_extrapolation_requires_naive_target(self):
        with tempfile.TemporaryDirectory() as draft, tempfile.TemporaryDirectory() as target:
            self.write_draft_config(draft, {"architectures": ["DSparkDraftModel"], "block_size": 7})
            api = types.ModuleType("ftllm")
            api.llm = MagicMock()
            for model_type, width, allowed in (
                ("naive_n05_flash", 11, True), ("naive_n05_flash", 15, True),
                ("naive_n05_flash", 16, False), ("kimi_k3", 11, False),
            ):
                with self.subTest(target=model_type, width=width), patch.dict(sys.modules, {"ftllm": api}), \
                        patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
                    self.write_draft_config(target, {"model_type": model_type})
                    args = make_normal_parser("test").parse_args([
                        target, "--device", "cuda", "--draft", draft, "--dspark", str(width),
                    ])
                    if allowed:
                        make_normal_llm_model(args)
                        self.assertEqual(os.environ["FASTLLM_DSPARK_TOKENS"], str(width))
                        self.assertEqual(os.environ["FASTLLM_DSPARK_MODEL_PATH"], draft)
                    else:
                        with self.assertRaisesRegex(ValueError, "checkpoint block_size"):
                            make_normal_llm_model(args)

    def test_external_dspark_uses_checkpoint_default_when_unspecified(self):
        with tempfile.TemporaryDirectory() as draft_path:
            self.write_draft_config(draft_path, {
                "architectures": ["DSparkDraftModel"],
                "block_size": 7,
            })
            with patch.dict(os.environ, {}, clear=True):
                self.configure_without_target(["--draft", draft_path])
                self.assertNotIn("FASTLLM_DSPARK_TOKENS", os.environ)
                self.assertEqual(os.environ["FASTLLM_DSPARK_CONFIDENCE_THRESHOLD"], "0.5")

    def test_embedded_dspark_accepts_draft_tokens(self):
        with patch.dict(os.environ, {}, clear=True):
            args = self.configure_without_target([
                "--draft_tokens", "9",
            ])
            self.assertEqual(args.speculative_algorithm, "dspark")
            self.assertEqual(os.environ["FASTLLM_DSPARK_TOKENS"], "9")

    def test_mtp_directory_is_auto_detected(self):
        with tempfile.TemporaryDirectory() as draft_path:
            self.write_mtp_checkpoint(draft_path)
            stale_speculative_env = {
                "FASTLLM_DSPARK_MODEL_PATH": "/stale/dspark",
                "FASTLLM_DSPARK_TOKENS": "4",
                "FASTLLM_DSPARK_CONFIDENCE_THRESHOLD": "0.5",
                "FASTLLM_DFLASH_MODEL_PATH": "/stale/dflash",
                "FASTLLM_DFLASH_BLOCK_SIZE": "8",
            }
            for options in ([], ["--auto"]):
                with self.subTest(options=options), patch.dict(os.environ, stale_speculative_env, clear=True):
                    args = self.configure_without_target(["--draft", draft_path, *options])
                    self.assertEqual(args.speculative_algorithm, "mtp")
                    self.assertEqual(args.mtp, 5)
                    self.assertEqual(args.speculative_draft_model_path,
                                     os.path.abspath(draft_path))
                    for env_name in stale_speculative_env:
                        self.assertNotIn(env_name, os.environ)

    def test_mtp_file_is_auto_detected_and_uses_draft_tokens(self):
        with tempfile.TemporaryDirectory() as draft_path:
            mtp_path = self.write_mtp_checkpoint(draft_path)
            with patch.dict(os.environ, {}, clear=True):
                args = self.configure_without_target([
                    "--draft", mtp_path,
                    "--draft_tokens", "7",
                ])
                self.assertEqual(args.speculative_algorithm, "mtp")
                self.assertEqual(args.mtp, 7)
                self.assertEqual(args.speculative_draft_model_path,
                                 os.path.abspath(mtp_path))

    def test_mtp_rejects_conflicting_token_counts(self):
        with tempfile.TemporaryDirectory() as draft_path:
            self.write_mtp_checkpoint(draft_path)
            args = make_normal_parser("test").parse_args([
                "--draft", draft_path,
                "--mtp", "4",
                "--draft_tokens", "5",
            ])
            with self.assertRaisesRegex(ValueError, "different MTP draft counts"):
                make_normal_llm_model(args)

    def test_qwen4_mtp_gguf_without_adjacent_config(self):
        def string(value):
            data = value.encode()
            return struct.pack("<Q", len(data)) + data
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "mtp.gguf")
            def write(architecture, name, fields=()):
                with open(path, "wb") as file:
                    file.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 1 + len(fields)))
                    file.write(string("general.architecture") + struct.pack("<I", 8) + string(architecture))
                    for key, value in fields:
                        file.write(string(key) + struct.pack("<II", 4, value))
                    file.write(string(name) + struct.pack("<IQQIQ", 2, 256, 256, 1, 0))
            write("qwen4exp-mtp", "mtp.fc_hidden.weight")
            for options, expected in [
                ([], 5),
                (["--mtp", "3"], 3),
                (["--auto"], 3),
                (["--auto", "--mtp", "5"], 5),
                (["--auto", "--draft_tokens", "7"], 7),
            ]:
                with self.subTest(options=options), patch.dict(os.environ, {}, clear=True):
                    args = self.configure_without_target(["--draft", path, *options])
                    self.assertEqual(args.speculative_algorithm, "mtp")
                    self.assertEqual(args.mtp, expected)
                    self.assertEqual(args.speculative_draft_model_path, path)
            fields = [("qwen4exp.block_count", 41), ("qwen4exp.nextn_predict_layers", 1)]
            write("qwen4exp", "blk.40.nextn.eh_proj.weight", fields)
            self.assertEqual(self.configure_without_target(["--draft", path, "--mtp", "2"]).mtp, 2)
            write("qwen4exp", "blk.0.nextn.eh_proj.weight", fields)
            with self.assertRaisesRegex(ValueError, "next-token prediction layer"):
                self.configure_without_target(["--draft", path, "--mtp", "2"])
            for architecture, name, message in [
                ("qwen4exp", "mtp.fc_hidden.weight", "qwen4exp-mtp architecture"),
                ("qwen4exp-mtp", "output.weight", "only mtp"),
            ]:
                write(architecture, name)
                args = make_normal_parser("test").parse_args(["--draft", path, "--mtp", "3"])
                with self.assertRaisesRegex(ValueError, message):
                    make_normal_llm_model(args)

    def test_external_mtp_requires_qwen35_config(self):
        with tempfile.TemporaryDirectory() as draft_path:
            self.write_draft_config(draft_path, {
                "model_type": "llama",
                "mtp_num_hidden_layers": 1,
            })
            with open(os.path.join(draft_path, "mtp.safetensors"), "wb") as file:
                file.write(b"")
            args = make_normal_parser("test").parse_args([
                "--draft", draft_path,
            ])
            with self.assertRaisesRegex(ValueError,
                                        "must be Qwen3.5"):
                make_normal_llm_model(args)

    def test_glm53_embedded_mtp_reaches_model_loader(self):
        with tempfile.TemporaryDirectory() as model_path:
            self.write_draft_config(model_path, {
                "architectures": ["Glm5NextForConditionalGeneration"],
                "model_type": "glm5_next",
                "text_config": {"model_type": "glm5_next_text", "num_nextn_predict_layers": 1},
            })
            for options, expected in [
                (["--mtp", "3"], 3),
                (["--mtp", "3", "--mtp_min_p", "0.5"], 3),
                (["--mtp", "3", "--mtp-min-p", "0"], 3),
                (["--mtp", "3", "--draft_min_p", "auto"], None),
                (["--speculative_algorithm", "mtp", "--draft_tokens", "5"], 5),
                (["--speculative_algorithm", "off", "--mtp", "3"], 0),
            ]:
                with self.subTest(options=options):
                    args = make_normal_parser("test").parse_args([
                        model_path, "--device", "cuda", "--moe_device", "numa", *options,
                    ])
                    fake_model = MagicMock()
                    fake_model.get_max_input_len.return_value = 4096
                    fake_model.get_max_batch.return_value = 1
                    fake_ftllm = types.ModuleType("ftllm")
                    fake_ftllm.llm = MagicMock()
                    fake_ftllm.llm.model.return_value = fake_model
                    with patch.dict(os.environ, {}, clear=True), \
                            patch.dict(sys.modules, {"ftllm": fake_ftllm}), \
                            redirect_stdout(io.StringIO()):
                        if expected is None:
                            with self.assertRaisesRegex(ValueError, "--draft_min_p auto requires"):
                                make_normal_llm_model(args)
                            continue
                        self.assertIs(make_normal_llm_model(args), fake_model)
                        self.assertEqual(fake_ftllm.llm.model.call_args.kwargs["external_mtp_path"], "")
                        self.assertEqual(os.environ["FASTLLM_GLM5_NEXT_ENABLE_MTP"], str(expected))
                        self.assertEqual(args.mtp, expected)
                        if args.mtp_min_p is not None:
                            self.assertEqual(os.environ["FASTLLM_GLM5_NEXT_MTP_MIN_P"], str(args.mtp_min_p))
                            self.assertNotIn("FASTLLM_QWEN4_MTP_MIN_P", os.environ)
                            make_normal_llm_model(make_normal_parser("test").parse_args([
                                model_path, "--device", "cuda", "--moe_device", "numa", "--mtp", "3",
                            ]))
                        self.assertNotIn("FASTLLM_GLM5_NEXT_MTP_MIN_P", os.environ)

    def test_glm53_mtp_rejects_external_draft(self):
        with tempfile.TemporaryDirectory() as model_path, tempfile.TemporaryDirectory() as draft_path:
            self.write_draft_config(model_path, {
                "architectures": ["Glm5NextForConditionalGeneration"],
                "model_type": "glm5_next",
            })
            self.write_mtp_checkpoint(draft_path)
            args = make_normal_parser("test").parse_args([
                model_path, "--mtp", "3", "--draft", draft_path,
            ])
            with patch.dict(os.environ, {}, clear=True), \
                    self.assertRaisesRegex(ValueError, "GLM-5.3 MTP uses the checkpoint's embedded"):
                make_normal_llm_model(args)

    def test_deepseek_v4_mtp_uses_embedded_dspark(self):
        with tempfile.TemporaryDirectory() as model_path:
            self.write_draft_config(model_path, {
                "architectures": ["DeepseekV4ForCausalLM"],
                "model_type": "deepseek_v4",
                "dspark_block_size": 5,
                "dspark_target_layer_ids": [40, 41, 42],
                "dspark_noise_token_id": 128799,
            })
            args = make_normal_parser("test").parse_args([
                model_path,
                "--device", "cuda",
                "--moe_device", "numa",
                "--mtp", "5",
                "-t", "4",
            ])
            fake_model = MagicMock()
            fake_model.get_max_input_len.return_value = 4096
            fake_model.get_max_batch.return_value = 1
            fake_llm = MagicMock()
            fake_llm.model.return_value = fake_model
            fake_ftllm = types.ModuleType("ftllm")
            fake_ftllm.llm = fake_llm
            with patch.dict(os.environ, {}, clear=True), \
                    patch.dict(sys.modules, {"ftllm": fake_ftllm}):
                with redirect_stdout(io.StringIO()) as output:
                    result = make_normal_llm_model(args)
                self.assertIs(result, fake_model)
                self.assertEqual(args.speculative_algorithm, "dspark")
                self.assertEqual(args.dspark, 5)
                self.assertEqual(os.environ["FASTLLM_DSPARK_TOKENS"], "5")
                self.assertIn("embedded DSpark draft weights",
                              output.getvalue())
                self.assertEqual(
                    fake_llm.model.call_args.kwargs["external_mtp_path"], "")

    def test_naive_external_dspark_accepts_full_anchor_first_block(self):
        with tempfile.TemporaryDirectory() as model_path, tempfile.TemporaryDirectory() as draft_path:
            self.write_draft_config(model_path, {
                "architectures": ["NaiveN05FlashForCausalLM"],
                "model_type": "naive_n05_flash",
            })
            self.write_draft_config(draft_path, {
                "architectures": ["DSparkDraftModel"], "block_size": 7,
            })
            args = make_normal_parser("test").parse_args([
                model_path, "--device", "cuda", "--moe_device", "numa",
                "--draft", draft_path, "--draft_tokens", "7", "-t", "4",
            ])
            fake_model = MagicMock()
            fake_model.get_max_input_len.return_value = 4096
            fake_model.get_max_batch.return_value = 1
            fake_ftllm = types.ModuleType("ftllm")
            fake_ftllm.llm = MagicMock()
            fake_ftllm.llm.model.return_value = fake_model
            with patch.dict(os.environ, {}, clear=True), \
                    patch.dict(sys.modules, {"ftllm": fake_ftllm}), redirect_stdout(io.StringIO()):
                self.assertIs(make_normal_llm_model(args), fake_model)
                self.assertEqual(args.speculative_algorithm, "dspark")
                self.assertEqual(os.environ["FASTLLM_DSPARK_MODEL_PATH"], draft_path)
                self.assertEqual(os.environ["FASTLLM_DSPARK_TOKENS"], "7")

    def test_deepseek_v41_dspark_accepts_shorter_and_longer_blocks(self):
        with tempfile.TemporaryDirectory() as model_path:
            self.write_draft_config(model_path, {
                "architectures": ["DeepseekV41ForCausalLM"],
                "model_type": "deepseek_v41",
                "text_config": {
                    "dspark_block_size": 5,
                    "dspark_target_layer_ids": [40, 41, 42],
                    "dspark_noise_token_id": 128799,
                },
            })
            for tokens in (3, 5, 7):
                with self.subTest(tokens=tokens):
                    args = make_normal_parser("test").parse_args([
                        model_path, "--device", "cuda", "--dspark", str(tokens),
                    ])
                    fake_model = MagicMock()
                    fake_model.get_max_input_len.return_value = 4096
                    fake_model.get_max_batch.return_value = 1
                    fake_ftllm = types.ModuleType("ftllm")
                    fake_ftllm.llm = MagicMock()
                    fake_ftllm.llm.model.return_value = fake_model
                    with patch.dict(os.environ, {}, clear=True), \
                            patch.dict(sys.modules, {"ftllm": fake_ftllm}), \
                            redirect_stdout(io.StringIO()):
                        self.assertIs(make_normal_llm_model(args), fake_model)
                        self.assertEqual(os.environ["FASTLLM_DSPARK_TOKENS"], str(tokens))
                        self.assertEqual(args.speculative_algorithm, "dspark")

    def test_deepseek_v4_mtp_rejects_shorter_than_trained_block(self):
        with tempfile.TemporaryDirectory() as model_path:
            self.write_draft_config(model_path, {
                "architectures": ["DeepseekV4ForCausalLM"],
                "model_type": "deepseek_v4",
                "dspark_block_size": 5,
                "dspark_target_layer_ids": [40, 41, 42],
                "dspark_noise_token_id": 128799,
            })
            args = make_normal_parser("test").parse_args([
                model_path, "--mtp", "4",
            ])
            with self.assertRaisesRegex(ValueError,
                                        "checkpoint training block size"):
                make_normal_llm_model(args)


if __name__ == "__main__":
    unittest.main()
