"""Real HTTP SSE load. Reuse the identical corpus and token budget on both services."""

import argparse, asyncio, json, time
from pathlib import Path
import aiohttp


async def run(args):
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=600)
    ) as client:

        async def request(i):
            messages = [
                {"role": "user", "content": f"Case {i}. " + "Write down six prime numbers. " * args.repeat}
            ]
            body = dict(
                model=args.model,
                messages=messages,
                stream=True,
                temperature=0,
                max_tokens=args.tokens,
                stream_options={"include_usage": True},
            )
            start = time.perf_counter()
            first = None
            result = []
            usage = {}
            times = []
            async with client.post(args.url + "/v1/chat/completions", json=body) as response:
                if response.status != 200:
                    raise RuntimeError((response.status, await response.text()))
                done = False
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise RuntimeError(event)
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {})
                        value = delta.get("content") or delta.get("reasoning_content")
                        if value:
                            now = time.perf_counter()
                            if first is None:
                                first = now
                            result.append(value)
                            times.append(now)
                if not done or first is None or not usage.get("completion_tokens"):
                    raise ValueError(("incomplete stream", done, first, usage, result[:2]))
            return dict(
                ttft_ms=(first - start) * 1000,
                elapsed_ms=(time.perf_counter() - start) * 1000,
                text="".join(result),
                usage=usage,
                gaps_ms=[1000 * (b - a) for a, b in zip(times, times[1:])],
            )

        for _ in range(args.warmup):
            await request(0)
        for concurrency in args.concurrency:
            start = time.perf_counter()
            values = await asyncio.gather(*(request(i) for i in range(concurrency)))
            elapsed = time.perf_counter() - start
            row = dict(
                concurrency=concurrency,
                elapsed_s=elapsed,
                tok_s=sum(x["usage"]["completion_tokens"] for x in values) / elapsed,
                requests=values,
            )
            with args.output.open("a") as out:
                print(json.dumps(row, ensure_ascii=False), file=out)
            print(concurrency, elapsed, row["tok_s"], flush=True)


p = argparse.ArgumentParser()
p.add_argument("url")
p.add_argument("output", type=Path)
p.add_argument("--model", default="naive")
p.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64, 128])
p.add_argument("--tokens", type=int, default=32)
p.add_argument("--repeat", type=int, default=10)
p.add_argument("--warmup", type=int, default=1)
if __name__ == "__main__":
    asyncio.run(run(p.parse_args()))
