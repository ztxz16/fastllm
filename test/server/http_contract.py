"""Exercise a running native GPU or CPU generation replica; pass a second URL for vector parity."""

import argparse
import asyncio
import json
import aiohttp


async def check(args):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:

        async def post(url, path, body):
            async with session.post(url + path, json=body) as response:
                data = await response.read()
                return response.status, data

        if args.vectors:
            cases = [("/v1/embed", {"inputs": "Thé cat 中文", "normalize": v}) for v in (True, False)] + [
                (
                    "/v1/rerank",
                    {"query": "the cat", "texts": ["dog", "green", "the cat", "中文"], "return_text": True},
                )
            ]
            cases.append(("/v1/embed", {"inputs": "the red cat " * 100, "normalize": True}))
            for path, body in cases:
                if args.embedding_only and path != "/v1/embed":
                    continue
                native, reference = await asyncio.gather(
                    *(post(url, path, body) for url in (args.url, args.vectors))
                )
                assert native[0] == reference[0] == 200, (path, native, reference)
                a, b = json.loads(native[1]), json.loads(reference[1])
                assert len(a) == len(b) > 0
                if args.embedding_only:
                    assert len(a) == 32
                for x, y in zip(a, b):
                    if isinstance(x, dict):
                        assert x["index"] == y["index"] and x["text"] == y["text"]
                        x, y = x["score"], y["score"]
                    assert abs(x - y) < 1e-5, (path, x, y)
            if args.embedding_only:
                words = ["the red cat", "a green dog"]
                status, raw = await post(args.url, "/v1/embeddings", {"model": "rank", "input": words})
                result = json.loads(raw)
                assert status == 200 and result["usage"]["total_tokens"] > 0
                for i, item in enumerate(result["data"]):
                    status, ref = await post(
                        args.vectors, "/v1/embed", {"inputs": words[i], "normalize": True}
                    )
                    assert (
                        status == 200
                        and item["index"] == i
                        and all(abs(x - y) < 1e-5 for x, y in zip(item["embedding"], json.loads(ref)))
                    )
            print("Vector endpoint parity passed, including context truncation.")
            return

        base = dict(model=args.model, max_tokens=8, temperature=0, enable_thinking=False)
        for path, kind, first, last in [
            ("/v1/chat/completions", "messages", None, "[DONE]"),
            ("/v1/messages", "messages", "message_start", "message_stop"),
            ("/v1/responses", "input", "response.created", "response.incomplete"),
        ]:
            request = dict(base, tool_choice=None, stop=None, text=None)
            request[kind] = [{"role": "user", "content": "Name one color."}]
            status, raw = await post(args.url, path, request)
            assert status == 200, (path, status, raw[:300])
            result = json.loads(raw)
            if path == "/v1/messages":
                count_status, count_body = await post(args.url, path + "/count_tokens", request)
                usage = result["usage"]
                assert count_status == 200, count_body
                assert json.loads(count_body)["input_tokens"] == (
                    usage["input_tokens"] + usage.get("cache_read_input_tokens", 0)
                    + usage.get("cache_creation_input_tokens", 0)
                )
            request["stream"] = True
            request["stream_options"] = {"include_usage": True}
            status, raw = await post(args.url, path, request)
            events = [s[6:] for s in raw.decode().splitlines() if s.startswith("data: ")]
            assert status == 200 and events
            if last == "[DONE]":
                assert events[-1] == last
                chunks = [json.loads(e) for e in events[:-1]]
                for k in ("completion_tokens", "prompt_tokens", "total_tokens"):
                    assert chunks[-1]["usage"][k] == result["usage"][k]
                for usage in (chunks[-1]["usage"], result["usage"]):
                    details = usage["prompt_tokens_details"]
                    assert details["cached_tokens"] + details["missed_tokens"] == usage["prompt_tokens"]
                delta = [x["delta"] for e in chunks for x in e["choices"]]
                message = result["choices"][0]["message"]
                for key in ("content", "reasoning_content"):
                    assert "".join(x.get(key, "") for x in delta) == (message.get(key) or "")
            else:
                chunks = list(map(json.loads, events))
                assert chunks[0]["type"] == first
                if first == "response.created":
                    assert chunks[-1]["type"] in (last, "response.completed")
                    assert chunks[-1]["response"]["usage"] == result["usage"]
                    assert [x["sequence_number"] for x in chunks] == list(range(len(chunks)))
                    for item, ref in zip(chunks[-1]["response"]["output"], result["output"]):
                        assert item.get("content", item.get("summary")) == ref.get(
                            "content", ref.get("summary")
                        )
                else:
                    assert chunks[-1]["type"] == last
                    assert chunks[-2]["usage"]["output_tokens"] == result["usage"]["output_tokens"]
                    assert "".join(
                        c["delta"].get("text", "") for c in chunks if c["type"] == "content_block_delta"
                    ) == "".join(x.get("text", "") for x in result["content"])
            print(path, "stream and JSON matched", flush=True)
        status, _ = await post(args.url, "/v1/chat/completions", dict(base, messages=[]))
        assert status == 400
        status, _ = await post(
            args.url,
            "/v1/chat/completions",
            dict(base, model="missing", messages=[{"role": "user", "content": "?"}]),
        )
        assert status == 404
        print("Invalid input and unknown model returned expected status")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--model", default="vision")
    p.add_argument("--vectors")
    p.add_argument("--embedding-only", action="store_true")
    asyncio.run(check(p.parse_args()))
