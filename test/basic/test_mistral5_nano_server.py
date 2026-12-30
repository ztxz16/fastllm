"""End-to-end smoke test for a local ftllm server running Nano with --max_batch 4."""
import argparse
import asyncio
import threading
import base64
import concurrent.futures
import io
import json
import unittest
import urllib.error
import urllib.request


class QueueTest(unittest.IsolatedAsyncioTestCase):
    class Engine:
        max_batch = decode_width = 16
        elastic = False

        def __init__(self):
            self.groups = []

        def prefill_batch(self, lanes, prompts, params, *, return_reused):
            self.groups.append(tuple(lanes))
            assert return_reused
            return [(p[-1], lane * 64) for lane, p in zip(lanes, prompts)]

        def _advance(self, lanes, remaining, sampling):
            self.groups.append(tuple(lanes))
            return [[lane, remaining] for lane in lanes]

    async def test_prompt_groups_and_wide_decode(self):
        from ftllm.mistral5_scheduler import DecodeQueue
        engine = self.Engine()
        prefill = DecodeQueue(engine, {engine: 16}, prefill=True)
        decode = DecodeQueue(engine, {engine: 16})
        lanes = list(reversed(range(16)))
        values = await asyncio.gather(*(prefill.next(i, [1, i + 10], (0., 1, 1.)) for i in lanes))
        self.assertEqual(values, [(i + 10, i * 64) for i in lanes])
        self.assertEqual(engine.groups, [tuple(lanes[i:i+4]) for i in range(0, 16, 4)])
        values = await asyncio.gather(*(decode.next(i, i + 5, (0., 1, 1.)) for i in lanes))
        self.assertEqual(values, [[i, 5] for i in lanes])
        self.assertEqual(engine.groups[-1], tuple(lanes))

    async def test_cancelled_waiter_preserves_sibling(self):
        from ftllm.mistral5_scheduler import DecodeQueue
        engine = self.Engine()
        queue = DecodeQueue(engine, {engine: 2}, prefill=True)
        first, second = (asyncio.create_task(queue.next(i, [1, 10 + i], (0., 1, 1.))) for i in range(2))
        await asyncio.sleep(0)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(await second, (11, 64))
        self.assertEqual(await queue.next(0, [1, 12], (0., 1, 1.)), (12, 0))

    async def test_failed_lane_stays_unavailable(self):
        from ftllm.mistral5_scheduler import NanoScheduler
        from types import SimpleNamespace
        engine = self.Engine()
        engine.max_batch = 2
        service = NanoScheduler()
        service.model = SimpleNamespace(engines=[engine], options={})
        service.init_fast_llm_model()
        loop = asyncio.get_running_loop()
        reports = []
        previous = loop.get_exception_handler()
        loop.set_exception_handler(lambda _, context: reports.append(context["message"]))
        self.addCleanup(loop.set_exception_handler, previous)
        lanes = [await service.acquire([1], None) for _ in range(2)]
        waiting = asyncio.create_task(service.acquire([1], None))
        await asyncio.sleep(0)
        for _, lane, _ in lanes:
            failed = loop.create_future()
            failed.set_exception(RuntimeError("release failed"))
            service._recycle(engine, lane, failed)
            self.assertNotIn((engine, lane), service.free)
        with self.assertRaisesRegex(RuntimeError, "release failed"):
            await asyncio.wait_for(waiting, timeout=2)
        self.assertEqual(len(reports), 2)

    async def test_release_precedes_lane_reuse(self):
        from ftllm.mistral5_scheduler import NanoScheduler
        from types import SimpleNamespace
        engine = self.Engine()
        service = NanoScheduler()
        service.model = SimpleNamespace(engines=[engine], options={})
        service.init_fast_llm_model()
        _, lane, _ = await service.acquire([1], None)
        release = threading.Event()
        done = asyncio.Event()
        loop = asyncio.get_running_loop()

        def retire(i):
            release.wait(5)
            loop.call_soon_threadsafe(done.set)

        engine.release_lane = retire
        try:
            service.release(engine, lane)
            await asyncio.sleep(0)
            self.assertNotIn((engine, lane), service.free)
        finally:
            release.set()
        await asyncio.wait_for(done.wait(), timeout=5)
        for _ in range(100):
            if (engine, lane) in service.free:
                break
            await asyncio.sleep(.001)
        self.assertIn((engine, lane), service.free)
        self.assertEqual(service.active[engine], 0)


def check_server(url, model, images, concurrency=4):
    test = unittest.TestCase()
    url = url.rstrip("/") + "/"
    with urllib.request.urlopen(url + "models", timeout=30) as response:
        test.assertIn(model, [m["id"] for m in json.load(response)["data"]])

    def ask(endpoint="chat/completions", **params):
        data = json.dumps(dict(model=model, **params)).encode()
        request = urllib.request.Request(url + endpoint, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            if not params.get("stream"):
                return json.load(response)
            events = []
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    return events
                item = json.loads(payload)
                test.assertNotIn("error", item)
                events.append(item)
            test.assertEqual(endpoint, "responses", "missing stream terminator")
            return events

    def question(i):
        text = f"What is {i}+19? Only return the number."
        reply = ask(messages=[dict(role="user", content=text)], max_tokens=256)
        test.assertEqual(reply["choices"][0]["message"]["content"].strip(), str(i + 19))

    def cancel_stream(i):
        text = f"Explain the number {i} and nearby prime numbers in detail."
        data = json.dumps(dict(model=model, messages=[dict(role="user", content=text)],
                               stream=True, max_tokens=128)).encode()
        request = urllib.request.Request(url + "chat/completions", data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            for line in response:
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    msg = json.loads(line[5:])
                    test.assertNotIn("error", msg)
                    if msg["choices"] and any(k in msg["choices"][0]["delta"]
                                              for k in ("content", "reasoning_content")):
                        return
        test.fail("stream ended without a generated delta")

    if not 1 <= concurrency <= 64:
        raise ValueError("concurrency must be between 1 and 64")
    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        list(pool.map(question, [23, 21, 22, 25]))
        # Disconnect during decode, then submit a new wave before delayed
        # lane reclamation completes. The next requests must not reuse stale KV.
        list(pool.map(cancel_stream, range(concurrency)))
        list(pool.map(question, (20 + i % 10 for i in range(concurrency))))
    print("PASS models, concurrent chat and stream cancellation", concurrency)

    def sampled(i):
        temperature, top_k, top_p, limit = [(0, 0, 1, 19), (.85, 1, .8, 17),
                                            (.7, 20, .95, 21), (1., 0, .9, 28)][i]
        events = ask(messages=[dict(role="user", content="Explain how to implement a B-tree.")],
                     stream=True, max_tokens=limit, temperature=temperature, top_k=top_k, top_p=top_p)
        test.assertEqual(events[-1]["usage"]["completion_tokens"], limit)
        test.assertEqual(events[-1]["choices"][0]["finish_reason"], "length")
        return [e["choices"][0]["delta"] for e in events[:-1]]

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        streams = list(pool.map(sampled, range(4)))
    test.assertEqual(streams[0][:len(streams[1])], streams[1])
    print("PASS mixed greedy and sampled streams with independent limits")
    result = ask("responses", input="Answer 123", max_output_tokens=128)
    test.assertEqual(result["status"], "completed")
    events = ask("responses", input="Answer 123", max_output_tokens=128, stream=True)
    test.assertIn("response.completed", [event["type"] for event in events])
    print("PASS Responses and streaming")

    tools = [dict(type="function", function=dict(
        name="weather", description="Look up current weather",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}))]
    messages = [dict(role="user", content="Call weather for Paris.")]

    def check_call(call):
        test.assertEqual(call["function"]["name"], "weather")
        test.assertEqual(json.loads(call["function"]["arguments"])["city"], "Paris")
        test.assertTrue(call["id"])

    for choice in ("auto", "required"):
        reply = ask(messages=messages, tools=tools, tool_choice=choice, max_tokens=256)["choices"][0]
        test.assertEqual(reply["finish_reason"], "tool_calls")
        message = reply["message"]
        call = message["tool_calls"][0]
        check_call(call)
    history = messages + [message, dict(role="tool", tool_call_id=call["id"], content="Sunny, 25 C")]
    result = ask(messages=history, tools=tools, max_tokens=256)["choices"][0]
    test.assertIn("25", result["message"]["content"])
    named = dict(type="function", function={"name": "weather"})
    events = ask(messages=messages, tools=tools, tool_choice=named, max_tokens=128, stream=True)
    parts = [e["choices"][0] for e in events]
    test.assertEqual(parts[-1]["finish_reason"], "tool_calls")
    calls = [c for item in parts for c in item["delta"].get("tool_calls", [])]
    test.assertEqual(len(calls), 1)
    check_call(calls[0])
    # A truncated JSON argument must never be emitted as an executable call.
    truncated = ask(messages=messages, tools=tools, tool_choice=named, max_tokens=1)["choices"][0]
    test.assertEqual(truncated["finish_reason"], "length")
    test.assertFalse(truncated["message"].get("tool_calls"))
    with test.assertRaises(urllib.error.HTTPError) as exc:
        ask(messages=messages, tool_choice="required")
    test.assertEqual(exc.exception.code, 400)
    print("PASS automatic, required and named tools, history, truncation and invalid input")

    inputs = [dict(role="user", type="message", content="Call weather for Paris.")]
    functions = [dict(type="function", **tools[0]["function"])]
    reply = ask("responses", input=inputs, tools=functions, tool_choice="required", max_output_tokens=128)
    item = next(i for i in reply["output"] if i["type"] == "function_call")
    test.assertEqual(item["name"], "weather")
    test.assertEqual(json.loads(item["arguments"])["city"], "Paris")
    result = dict(type="function_call_output", call_id=item["call_id"], output="Sunny, 25 C")
    reply = ask("responses", input=inputs + [item, result], tools=functions, max_output_tokens=256)
    text = "".join(part["text"] for msg in reply["output"] if msg["type"] == "message"
                   for part in msg["content"] if part["type"] == "output_text")
    test.assertIn("25", text)
    print("PASS Responses tool call and result")

    if images:
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (112, 84), "red").save(buf, format="PNG")
        data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        content = [dict(type="image_url", image_url=dict(url=data)),
                   dict(type="text", text="What is the main color? Just one word.")]
        reply = ask(messages=[dict(role="user", content=content)], max_tokens=128)
        test.assertIn("red", reply["choices"][0]["message"]["content"].lower())
        test.assertEqual(reply["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        print("PASS inline Pixtral image and cache isolation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="nano")
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    check_server(args.url, args.model, args.images, args.concurrency)
