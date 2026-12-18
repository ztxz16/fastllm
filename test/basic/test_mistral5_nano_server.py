"""End-to-end smoke test for a local ftllm server running Nano with --max_batch 4."""
import argparse
import base64
import concurrent.futures
import io
import json
import unittest
import urllib.error
import urllib.request


def check_server(url, model, images):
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

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(question, [23, 21, 22, 25]))
    print("PASS models and concurrent chat")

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
    args = parser.parse_args()
    check_server(args.url, args.model, args.images)
