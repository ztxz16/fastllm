"""ATEM framing, tool schema conversion and prompt handling without a checkpoint."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from tools.fastllm_pytools.chat_template import apply_hf_chat_template, normalize_conversation
from tools.fastllm_pytools.muse_glimmer import MuseTokenizer, MuseVision, _grid, _sample_indices
from tools.fastllm_pytools.openai_server.muse_messages import consume
from tools.fastllm_pytools.openai_server.tool_parsers.abstract_tool_parser import ToolParserManager


class MuseGlimmerTest(unittest.TestCase):
    def test_routing_and_typed_tool_calls(self):
        block = ('<atem:function_calls>\n<atem:invoke name="lookup">\n'
                 '<atem:parameter name="text"> a < b </atem:parameter>\n'
                 '<atem:parameter name="count">2</atem:parameter>\n'
                 '<atem:parameter name="valid">false</atem:parameter>\n'
                 '<atem:parameter name="tags">["雪",3]</atem:parameter>\n'
                 '</atem:invoke>\n</atem:function_calls>')
        types = dict(text="string", count="integer", valid="boolean", tags="array")
        schema = {"properties": {k: {"type": v} for k, v in types.items()}}
        request = {"tools": [{"type": "function", "function": {"name": "lookup", "parameters": schema}}]}
        raw = (" to=self<|message|>check 3 < 4<|eom|>"
               "<|start|>assistant to=user<|message|>Example " + block + "<|eom|>" +
               "<|start|>assistant to=commentary<|message|>Checking.<|eom|>" +
               ("<|start|>assistant to=lookup<|message|>" + block + "<|eom|>") * 2)
        for step in (1, 3, 13, len(raw)):
            state, wire, content, thoughts, calls = {}, [], [], [], []
            parser = ToolParserManager.get_tool_parser_auto("muse_glimmer", "")(None)
            for offset in range(0, len(raw), step):
                parts = list(consume(raw[offset:offset+step], state))
                thoughts.extend(s for k, s in parts if k == "reasoning")
                text = "".join(s for k, s in parts if k in ("tool", "content"))
                wire.append(text)
                delta = parser.extract_tool_calls_streaming("", "", text, [], [], [], request)
                if delta:
                    content.append(delta.content or "")
                    calls.extend(delta.tool_calls or [])
            self.assertEqual(state["buffer"], "")
            self.assertEqual("".join(thoughts), "check 3 < 4")
            self.assertEqual("".join(content), "Example " + block + "Checking.")
            self.assertEqual([x.index for x in calls], [0, 1])
            self.assertNotEqual(calls[0].id, calls[1].id)
            full = parser.extract_tool_calls("".join(wire), request)
            self.assertEqual(full.content, "".join(content))
            self.assertEqual(len(full.tool_calls), 2)
            for call in [*calls, *full.tool_calls]:
                self.assertEqual(call.function.name, "lookup")
                self.assertEqual(json.loads(call.function.arguments),
                                 dict(text=" a < b ", count=2, valid=False, tags=["雪", 3]))

    def test_commentary_before_tool_call(self):
        raw = (' to=commentary<|message|>Checking Paris.<|eom|>'
               '<|start|>assistant to=get_weather<|message|><atem:function_calls>'
               '<atem:invoke name="get_weather"><atem:parameter name="city">Paris</atem:parameter>'
               '</atem:invoke></atem:function_calls>')
        request = {"tools": [{"function": {"name": "get_weather"}}]}
        parser = ToolParserManager.get_tool_parser_auto("muse_glimmer", "")(None)
        full = parser.extract_tool_calls("".join(s for _, s in consume(raw, {})), request)
        self.assertEqual(full.content, "Checking Paris.")
        self.assertEqual(len(full.tool_calls), 1)
        self.assertEqual(full.tool_calls[0].function.name, "get_weather")
        self.assertEqual(json.loads(full.tool_calls[0].function.arguments), {"city": "Paris"})

    def test_invalid_or_incomplete_tool(self):
        parser = ToolParserManager.get_tool_parser_auto("muse_glimmer", "")(None)
        start = "<|start|>assistant to=lookup<|message|><atem:function_calls>"
        for body in ('<atem:invoke name="lookup">', '<atem:invoke name="other"></atem:invoke></atem:function_calls>',
                     '<atem:invoke name="lookup">invalid</atem:invoke></atem:function_calls>'):
            result = parser.extract_tool_calls(start + body, {})
            self.assertFalse(result.tools_called)
            self.assertFalse(result.content)
            self.assertEqual(parser.incomplete_tool_call, not body.endswith("</atem:function_calls>"))

    def test_history_is_copied_and_decoded(self):
        fn = dict(name="lookup", arguments='{"a": 5}')
        history = [dict(role="assistant", tool_calls=[dict(function=fn)])]
        chat = normalize_conversation("muse_glimmer", history)
        self.assertEqual(chat[0]["tool_calls"][0]["function"]["arguments"], {"a": 5})
        self.assertIsInstance(fn["arguments"], str)
        fn["arguments"] = "[]"
        with self.assertRaises(ValueError):
            normalize_conversation("muse_glimmer", history)

    def test_muse_15_generation_spans_and_effort(self):
        tokenizer = MuseTokenizer.__new__(MuseTokenizer)
        tokenizer.bos_token = tokenizer.eos_token = ""
        tokenizer._fastllm_muse = True
        tokenizer.chat_template = (
            "{% set reasoning_effort_map = {'low': 8, 'xhigh': 512} %}"
            "{{ reasoning_effort_map[reasoning_effort | default('xhigh')] }}"
            "{% for m in messages %}{% generation %}{% if m.content %}{{ m.content }}{% endif %}"
            "{% endgeneration %}{% endfor %}<|start|>assistant")
        history = [{"content": " answer "}]
        expected = "8 answer <|start|>assistant"
        self.assertEqual(apply_hf_chat_template(tokenizer, history, thinking_effort="low"), expected)
        self.assertEqual(apply_hf_chat_template(tokenizer, history, thinking_effort="none"),
                         expected + " to=user<|message|>")
        self.assertEqual(apply_hf_chat_template(tokenizer, history), "512 answer <|start|>assistant")

    def test_direct_answer_does_not_force_tool_recipient_or_duplicate_bos(self):
        tokenizer = Mock(_fastllm_muse=True)
        prompt = "<|begin_of_text|><|start|>assistant"
        tokenizer.apply_chat_template.return_value = prompt
        tokenizer.encode.return_value = [200000, 42]
        direct = prompt + " to=user<|message|>"
        self.assertEqual(apply_hf_chat_template(tokenizer, [], enable_thinking=False), direct)
        self.assertEqual(apply_hf_chat_template(tokenizer, [], tokenize=True, thinking_effort="none"), [200000, 42])
        tokenizer.encode.assert_called_once_with(direct, add_special_tokens=False)
        self.assertEqual(apply_hf_chat_template(tokenizer, [], enable_thinking=False, tools=[{}]), prompt)
        self.assertEqual(apply_hf_chat_template(tokenizer, [], thinking_effort="low"), prompt)
        self.assertEqual(tokenizer.apply_chat_template.call_args.kwargs["reasoning_strength"], "low")
        self.assertEqual(list(consume("4", {})), [("content", "4")])


class MuseMediaTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        base = dict(patch_size=2, merge_size=2, temporal_patch_size=2)
        config = dict(image_processor=dict(**base, max_image_tokens=4),
                      video_processor=dict(**base, fps=2, num_frames=4, max_video_frame_tokens=1))
        (self.path / "processor_config.json").write_text(json.dumps(config), encoding="utf-8")
        self.tokenizer = Mock()
        self.tokenizer.encode.side_effect = lambda text, **kwargs: list(text)
        self.processor = MuseVision(self.path, self.tokenizer)

    def test_local_tokenizer_and_template(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, processors

        vocab = {"[UNK]": 0, "[BOS]": 1, "[EOS]": 2, "hello": 3}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.add_special_tokens(["[BOS]", "[EOS]"])
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer.post_processor = processors.TemplateProcessing(single="[BOS] $A", special_tokens=[("[BOS]", 1)])
        tokenizer.save(str(self.path / "tokenizer.json"))
        config = {"bos_token": "[BOS]", "eos_token": "[EOS]"}
        (self.path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
        template = "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}"
        (self.path / "chat_template.jinja").write_text(template, encoding="utf-8")
        local = MuseTokenizer(self.path)
        chat = [{"role": "user", "content": "hello"}]
        self.assertEqual(local.apply_chat_template(chat, tokenize=False), "[BOS]hello[EOS]")
        self.assertEqual(local.apply_chat_template(chat), [1, 3, 2])
        self.assertEqual(local.encode("hello"), [1, 3])
        self.assertEqual(local.decode(3), "hello")

    def test_muse_gguf_matches_inkling_split_direct_bpe_and_bos(self):
        from unittest.mock import patch
        from tools.fastllm_pytools import gguf_metadata
        tokens = ["1", "2", "3", "4", "123", "1234", "<|begin|>", "<|end|>", "<|patch|>"]
        meta = {"general.architecture": "muse-glimmer", "tokenizer.ggml.model": "gpt2",
                "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": [1] * 6 + [3] * 3,
                "tokenizer.ggml.bos_token_id": 6, "tokenizer.ggml.eos_token_id": 7,
                "tokenizer.chat_template": "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}"}
        for preset in ("llama4", "inkling2"):
            meta["tokenizer.ggml.pre"] = preset
            with patch.object(gguf_metadata, "read_gguf_metadata", return_value=meta):
                tokenizer = gguf_metadata.try_load_gguf_tokenizer("muse.gguf")
            self.assertIsInstance(tokenizer, MuseTokenizer)
            self.assertEqual(tokenizer.encode("1234<|patch|>"), [6, 4, 3, 8])
            self.assertEqual(tokenizer.apply_chat_template([dict(content="1234")]), [6, 4, 3, 7])

    def test_gguf_requires_a_compatible_projector_before_decoding_media(self):
        from unittest.mock import patch
        from tools.fastllm_pytools import gguf_metadata
        text_only = MuseVision(self.path, self.tokenizer, projector="")
        with self.assertRaisesRegex(ValueError, "--mmproj"):
            text_only.prepare("<|patch|>", [object()], [])
        image_only = MuseVision(self.path, self.tokenizer, projector="mmproj.gguf")
        with patch.object(gguf_metadata, "read_gguf_tensor_names", return_value={"v.patch_embd.weight"}):
            with self.assertRaisesRegex(ValueError, "Image-only"):
                image_only.prepare("<|video|>", [], [object()])

    def test_video_then_image_packing_and_count(self):
        import numpy as np
        from PIL import Image

        red = Image.new("RGB", (4, 4), "red")
        blue = Image.new("RGB", (4, 4), "blue")
        video = dict(frames=[red, blue, blue, red], fps=2)
        args = ("<|video|> then <|patch|>", [red], [video])
        ids, config, payload = self.processor.prepare(*args)
        expected = ("<|vid_start|>Time: 0.0s<|video|><|vid_frame_separator|>"
                    "Time: 1.0s<|video|><|vid_end|> then <|image_start|><|patch|><|image_end|>")
        self.tokenizer.encode.assert_called_once_with(expected, add_special_tokens=True)
        self.assertEqual(len(ids), self.processor.prepare(*args, count_only=True))
        device, *pixels = config["tensors"]
        self.assertEqual(device["name"], "vision_device")
        self.assertEqual(len(pixels), 3)
        for spec, colors in zip(pixels, [(0, 2), (2, 0), (0, 0)]):
            self.assertEqual(spec["shape"], [2, 2, 24])
            data = np.frombuffer(payload, np.uint8, spec["nbytes"], spec["offset_bytes"])
            data = data.reshape(2, 2, 2, 3, 2, 2)
            for t, channel in enumerate(colors):
                self.assertTrue(np.all(data[:, :, t, channel] == 255))
                self.assertEqual(data[:, :, t].sum(), 16 * 255)

    def test_media_limits(self):
        cfg = dict(temporal_patch_size=2, num_frames=96, fps=2)
        self.assertEqual(_sample_indices(16, 8, cfg), [0, 5, 10, 15])
        self.assertEqual(_sample_indices(1, 24, cfg), [0])
        self.assertEqual(_grid(336, 560, 28, 4096), (12, 20))
        h, w = _grid(2160, 3840, 28, 144)
        self.assertLessEqual(h * w, 144)
        with self.assertRaisesRegex(ValueError, "placeholders"):
            self.processor.prepare("<|video|>", [], [])
