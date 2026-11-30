"""Check cancellation, capacity, slow readers and slot reuse on a dev-mode two-decoder gateway."""

import asyncio
import json
import sys
import aiohttp


async def run(url):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as session:
        request = dict(model="vision", max_tokens=512, temperature=0, enable_thinking=False, stream=True)

        async def generation(i):
            body = dict(
                request,
                conversation_id=f"lifecycle-{i}",
                messages=[dict(role="user", content=f"Write a long story about person {i}.")],
            )
            return await session.post(url + "/v1/chat/completions", json=body)

        async def active():
            async with session.get(url + "/v1/active_conversations") as response:
                value = await response.json()
                assert response.status == 200, (response.status, value)
                return {x["conversation_id"] for x in value["active_conversations"]}

        async def wait_for(check):
            for _ in range(100):
                if check(await active()):
                    return
                await asyncio.sleep(0.04)
            raise AssertionError(await active())

        pending = [asyncio.create_task(generation(i)) for i in range(4)]
        await wait_for(lambda a: "lifecycle-0" in a and len(a) >= 4)
        async with await generation(9) as overloaded:
            assert overloaded.status == 503, overloaded.status
        async with session.post(url + "/v1/cancel", json={"conversation_id": "lifecycle-0"}) as cancel:
            assert cancel.status == 200, (cancel.status, await cancel.text())
        streams = await asyncio.gather(*pending)
        cancelled = await streams[0].text()
        assert "cancelled" in cancelled, cancelled[-500:]
        for response in streams:
            response.close()
        await wait_for(lambda a: not a)
        async with session.post(url + "/v1/cancel", json={"conversation_id": "missing-active-id"}) as stale:
            assert stale.status == 404
        # A connected client that does not read its body must not delay another request.
        slow = await generation(12)
        body = dict(request, stream=False, max_tokens=2, messages=[dict(role="user", content="What color?")])
        async with session.post(url + "/v1/chat/completions", json=body) as fast:
            assert fast.status == 200 and (await fast.json())["usage"]["completion_tokens"] > 0
        slow.close()
        await wait_for(lambda a: not a)
        print(
            "4 slots filled, overflow 503, cancel and disconnect released all slots, other replica kept serving"
        )


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))
