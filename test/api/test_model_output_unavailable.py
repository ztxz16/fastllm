import ctypes
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path

from test_qwen35_reasoning import FakeQwen35Model, RawRequest, completion, request
from tools.fastllm_pytools.async_output import ModelOutputUnavailable
from tools.fastllm_pytools.openai_server.protocal.anthropic_protocol import AnthropicMessageRequest
from tools.fastllm_pytools.openai_server.protocal.openai_protocol import ResponsesRequest


class InterruptedModel(FakeQwen35Model):
    async def stream_response_handle_async(self, handle):
        yield "partial"
        raise ModelOutputUnavailable("model output stopped")


class ModelOutputAPITest(unittest.IsolatedAsyncioTestCase):
    async def test_unavailable_model_is_rejected_before_input_preparation(self):
        model = FakeQwen35Model()
        def unavailable():
            raise ModelOutputUnavailable("Model has been released")
        model.check_output_available = unavailable
        result = await completion(model).create_chat_completion(request(stream=True), RawRequest())
        self.assertEqual(result.code, 503)
        self.assertIsNone(model.input_kwargs)
        self.assertIsNone(model.launch_kwargs)

    async def test_output_failure_terminates_each_api(self):
        for api in ("chat", "responses", "anthropic"):
            for stream in (True, False):
                with self.subTest(api=api, stream=stream):
                    server = completion(InterruptedModel())
                    if api == "chat":
                        result = await server.create_chat_completion(request(stream=stream), RawRequest())
                    elif api == "responses":
                        result = await server.create_response(
                            ResponsesRequest(model="qwen3.5", input="hello", stream=stream), RawRequest())
                    else:
                        result = await server.create_anthropic_message(
                            AnthropicMessageRequest(model="qwen3.5", max_tokens=16, stream=stream,
                                                    messages=[{"role": "user", "content": "hello"}]),
                            RawRequest())
                    if stream:
                        generator, background = result
                        data = [line[6:] async for chunk in generator for line in chunk.splitlines()
                                if line.startswith("data: ")]
                        if api == "chat":
                            self.assertEqual(data[-1], "[DONE]")
                            self.assertEqual(json.loads(data[-2])["error"]["code"], 503)
                        elif api == "responses":
                            self.assertEqual(json.loads(data[-1])["type"], "response.failed")
                        else:
                            self.assertEqual(json.loads(data[-1])["error"]["type"], "api_error")
                        await background()
                    else:
                        self.assertEqual(result.code, 503)
                    self.assertEqual(server.conversation_handles, {})


class NativeOutputLifetimeTest(unittest.TestCase):
    def test_release_wakes_blocked_output_reader(self):
        package = Path(__file__).resolve().parents[2] / "tools/fastllm_pytools"
        if not any(p.suffix in (".so", ".dll", ".dylib") for p in package.glob("*fastllm_tools*")):
            self.skipTest("FastLLM native library is not available")
        from tools.fastllm_pytools import async_output, llm
        lib = llm.fastllm_lib
        self.assertTrue(async_output._configure(lib))
        model = lib.create_empty_llm_model(b"llama")
        self.addCleanup(lib.release_memory, model)
        version = ctypes.c_uint64()

        def fetch(timeout):
            return lib.fetch_responses_llm_model(model, None, None, 0, 1, None, 0, None, 0,
                                                 timeout, ctypes.byref(version))

        self.assertEqual(fetch(0), 0)
        entered = threading.Event()

        def read():
            entered.set()
            return fetch(10000)

        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(read)
            self.assertTrue(entered.wait(2))
            with self.assertRaises(FutureTimeout):
                pending.result(timeout=0.1)
            start = time.monotonic()
            lib.release_memory(model)
            self.assertEqual(pending.result(timeout=2), 0)
            self.assertLess(time.monotonic() - start, 3)
        self.assertEqual(fetch(0), -1)


if __name__ == "__main__":
    unittest.main()
