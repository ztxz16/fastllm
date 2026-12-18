"""OpenAI chat adapter for Tekken controls and FastLLM's Nano CUDA sessions."""
import asyncio
import codecs
import hashlib
import json
import secrets
import time
import uuid
from array import array
from contextlib import aclosing
from copy import deepcopy
from http import HTTPStatus

from .mistral5 import sampling_params
from .openai_server.fastllm_completion import FastLLmCompletion
from .openai_server.protocal.openai_protocol import ChatCompletionResponse


def normalize_messages(messages, supports_images):
    # Responses clients may use arbitrary IDs. Remap both sides of each call
    # consistently within the turn, without modifying the caller's messages.
    refs = {}
    result = deepcopy(messages)
    for message in result:
        if message.get("role") == "developer":
            message["role"] = "system"
        message.pop("reasoning_content", None)
        for tool in message.get("tool_calls") or []:
            key = tool.get("id")
            if not key or key in refs:
                raise ValueError("Missing or duplicate tool call ID")
            refs[key] = tool["id"] = f"{len(refs):09d}"
        if message.get("role") == "tool":
            key = message.get("tool_call_id")
            if key not in refs:
                raise ValueError("Tool result has no matching call")
            message["tool_call_id"] = refs[key]
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") == "text":
                continue
            if item.get("type") != "image_url" or not supports_images:
                raise ValueError("Expected text or a supported Pixtral image")
            url = item.get("image_url")
            url = url.get("url") if isinstance(url, dict) else url
            if not isinstance(url, str) or not url.startswith("data:image/") or ";base64," not in url:
                raise ValueError("Nano accepts inline base64 image data URLs")
            item["image_url"] = {"url": url}
    return result


class Output:
    """Parse control IDs before decoding UTF-8 so quoted tags stay literal."""

    def __init__(self, tokenizer, tools, parallel):
        self.tokenizer = tokenizer
        self.tools = {tool["function"]["name"] for tool in tools}
        self.parallel = parallel
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.field = "content"
        self.name = ""
        self.args = ""
        self.calls = []

    def finish_tool(self):
        if self.field not in ("name", "arguments"):
            return {}
        if self.name not in self.tools or (self.calls and not self.parallel):
            raise ValueError("Unexpected generated tool call")
        if not isinstance(json.loads(self.args), dict):
            raise ValueError("Expected JSON object as tool arguments")
        call = dict(id=secrets.token_hex(5)[:9], type="function", function=dict(name=self.name, arguments=self.args))
        self.calls.append(call)
        self.name = self.args = ""
        self.field = "content"
        return {"tool_calls": [dict(call, index=len(self.calls) - 1)]}

    def feed(self, token):
        if token in (34, 35) and self.field in ("content", "reasoning_content"):
            self.field = "reasoning_content" if token == 34 else "content"
            return {}
        if token == 9 and self.tools and self.field != "reasoning_content":
            delta = self.finish_tool()
            self.field = "name"
            return delta
        if token == 32 and self.field == "name":
            self.field = "arguments"
            return {}
        data = self.tokenizer.id_to_byte_piece(token)
        text = self.decoder.decode(data)
        if self.field == "name":
            self.name += text
        elif self.field == "arguments":
            self.args += text
        elif text:
            return {self.field: text}
        return {}


class DecodeQueue:
    """Coalesce ready streams without waiting indefinitely for a slow client."""

    def __init__(self, engine, active):
        self.engine = engine
        self.waiting = []
        self.runner = None
        self.width = min(4, engine.max_batch, engine.stats["base_slots"] // (20 if engine.mtp else 10))
        self.active = active
        self.ready = asyncio.Event()

    async def next(self, lane, remaining, sampling):
        if self.width == 1:
            result = await asyncio.to_thread(self.engine._advance, [lane], remaining, [sampling])
            return result[0]
        future = asyncio.get_running_loop().create_future()
        self.waiting.append((lane, remaining, sampling, future))
        self.ready.set()
        if self.runner is None:
            self.runner = asyncio.create_task(self._run())
        return await future

    async def _run(self):
        try:
            while self.waiting:
                deadline = asyncio.get_running_loop().time() + 0.0015
                while len(self.waiting) < min(self.width, self.active[self.engine]):
                    self.ready.clear()
                    try:
                        await asyncio.wait_for(self.ready.wait(), deadline - asyncio.get_running_loop().time())
                    except asyncio.TimeoutError:
                        break
                batch = self.waiting[:self.width]
                del self.waiting[:self.width]
                lanes, remaining, sampling, futures = zip(*batch)
                try:
                    values = await asyncio.to_thread(self.engine._advance, lanes, min(remaining), sampling)
                    for future, value in zip(futures, values):
                        if not future.done():
                            future.set_result(value)
                except Exception as exc:
                    for future in futures:
                        if not future.done():
                            future.set_exception(exc)
        finally:
            self.runner = None


class NanoCompletion(FastLLmCompletion):
    def init_fast_llm_model(self):
        self.available = asyncio.Event()
        self.available.set()
        self.free = []
        self.prefixes = {}
        self.active = {engine: 0 for engine in self.model.engines}
        for lane in range(max(e.max_batch for e in self.model.engines)):
            for engine in self.model.engines:
                if lane < engine.max_batch:
                    self.free.append((engine, lane))
        self.cancelled = set()
        self.batches = {e: DecodeQueue(e, self.active) for e in self.model.engines}

    async def acquire(self, ids, images):
        while not self.free:
            await self.available.wait()
        # Hash only for placement. Native code checks every token before
        # restoring state. Keep no prompt text in the HTTP scheduler.
        key = None
        n = (len(ids) - 1) // 64 * 64
        if n and not images and self.model.options.get("prefix_cache"):
            tokens = memoryview(array("i", ids))
            digests = {}

            def digest(size):
                if size not in digests:
                    digests[size] = hashlib.blake2b(tokens[:size], digest_size=16).digest()
                return digests[size]

            key = (n, digest(n + bool(self.model.engines[0].mtp)))

        def priority(slot):
            engine, _ = slot
            size, tag = self.prefixes.get(slot, (0, None))
            hit = size if key and 0 < size <= n and digest(size + bool(engine.mtp)) == tag else 0
            return self.active[engine], -hit

        slot = min(self.free, key=priority)
        self.free.remove(slot)
        if not self.free:
            self.available.clear()
        self.prefixes.pop(slot, None)
        engine, lane = slot
        self.active[engine] += 1
        return engine, lane, key

    def release(self, engine, lane):
        if engine.elastic:
            # Wait for reclamation off the event loop. A new owner must never
            # race a delayed release of the preceding request on this lane.
            task = asyncio.get_running_loop().run_in_executor(None, engine.release_lane, lane)
            task.add_done_callback(lambda done: self._recycle(engine, lane, done))
        else:
            self._recycle(engine, lane)

    def _recycle(self, engine, lane, done=None):
        self.active[engine] -= 1
        self.batches[engine].ready.set()
        self.free.append((engine, lane))
        self.available.set()
        if done is not None:
            done.result()

    def abort_conversation(self, conversation_id):
        if conversation_id not in self.conversation_handles:
            return False
        self.cancelled.add(conversation_id)
        return True

    async def create_anthropic_message(self, request, raw_request):
        return self.create_error_response("Use the OpenAI chat or responses endpoint with Nano")

    def prepare(self, request):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        if not request.messages or not isinstance(request.messages, list) or request.n != 1:
            raise ValueError("Expected a nonempty list of messages and n=1")
        messages = normalize_messages(request.messages, self.model.supports_images)
        tools = [tool.model_dump(exclude_none=True) for tool in request.tools or []]
        choice = request.tool_choice or "auto"
        named = None
        if choice == "none":
            tools = []
        elif not isinstance(choice, str):
            named = choice.function.name
            tools = [tool for tool in tools if tool["function"]["name"] == named]
            choice = "required"
        if choice == "required" and not tools:
            raise ValueError("Required tool missing from tools")
        if request.response_format and request.response_format.get("type") != "text":
            raise ValueError("Nano does not support constrained response formats")
        if request.presence_penalty or request.frequency_penalty or request.min_tokens or request.repetition_penalty not in (None, 1):
            raise ValueError("Unsupported Nano sampling constraint")
        if request.reasoning_effort is not None and request.reasoning_effort not in self.model.reasoning_efforts:
            raise ValueError("Expected low, high or max reasoning effort")
        chat = ChatCompletionRequest.from_openai(
            messages=messages, tools=tools or None, tool_choice=choice,
            parallel_tool_calls=request.parallel_tool_calls, reasoning_effort=request.reasoning_effort or "low")
        encoded = self.model.tokenizer.encode_chat_completion(chat)
        forced = []
        if choice == "required":
            forced = [9]
            if named or len(tools) == 1:
                name = tools[0]["function"]["name"]
                forced += self.model.tokenizer.instruct_tokenizer.tokenizer.encode(name, bos=False, eos=False) + [32]
        ids = encoded.tokens + forced
        remaining = self.model.max_context - len(ids) + 1
        limit = request.max_tokens if request.max_tokens is not None else min(2048, remaining)
        if not 1 <= limit <= remaining:
            raise ValueError("Input and output exceed the configured context")
        defaults = self.model.default_generation_config
        temp = defaults["temperature"] if request.temperature is None else request.temperature
        top_p = defaults["top_p"] if request.top_p is None else request.top_p
        top_k = defaults["top_k"] if request.top_k is None else request.top_k
        sampling = sampling_params(temp, max(0, top_k), top_p)
        if request.do_sample is False:
            sampling = (0, 0, 1)
        return ids, encoded.images, tools, forced, limit, sampling

    async def generate(self, request, raw, key, prepared):
        ids, images, tools, forced, limit, sampling = prepared
        parser = Output(self.model.tokenizer.instruct_tokenizer.tokenizer, tools,
                        request.parallel_tool_calls is not False)
        for token in forced:
            parser.feed(token)
        stops = self._normalize_stop_strings(request.stop)
        state = {}
        engine, lane, prefix = await self.acquire(ids, images)
        self.conversation_handles[key] = f"{engine.device}/{lane}"

        def prefill():
            with engine._lock:
                token = engine._step(ids, True, lane=lane, images=images, sampling=sampling)
                return token, engine.stats["reused_tokens"]

        pending = None
        try:
            yield {"role": "assistant"}, None, None
            verified = []
            reason = "length"
            for step in range(limit):
                if key in self.cancelled or (not request.stream and await raw.is_disconnected()):
                    raise asyncio.CancelledError()
                if not step:
                    pending = asyncio.create_task(asyncio.to_thread(prefill))
                    token, cached = await asyncio.shield(pending)
                    if prefix:
                        self.prefixes[engine, lane] = prefix
                else:
                    if not verified:
                        pending = asyncio.create_task(self.batches[engine].next(lane, limit - step, sampling))
                        verified = await asyncio.shield(pending)
                    token = verified.pop(0)
                if token == parser.tokenizer.eos_id:
                    reason = "stop"
                    delta = parser.finish_tool()
                    if delta:
                        yield delta, None, None
                    break
                delta = parser.feed(token)
                if "content" in delta:
                    text, stopped = self._filter_stop_delta(delta["content"], stops, state)
                    if text:
                        yield {"content": text}, None, None
                    if stopped:
                        reason = "stop"
                        break
                elif delta:
                    yield delta, None, None
            tail = self._flush_stop_buffer(stops, state)
            if tail:
                yield {"content": tail}, None, None
            if parser.calls and reason == "stop":
                reason = "tool_calls"
            usage = dict(prompt_tokens=len(ids), completion_tokens=step+1, total_tokens=len(ids)+step+1,
                         prompt_tokens_details=dict(cached_tokens=cached, missed_tokens=len(ids)-cached))
            yield {}, reason, usage
        finally:
            self.conversation_handles.pop(key, None)
            self.cancelled.discard(key)
            # A cancelled coroutine cannot reuse a lane while CUDA is still running.
            if pending and not pending.done():
                pending.add_done_callback(lambda _: self.release(engine, lane))
            else:
                self.release(engine, lane)

    async def create_chat_completion(self, request, raw_request):
        error = await self._check_model(request)
        if error is not None:
            return error
        try:
            prepared = await asyncio.to_thread(self.prepare, request)
        except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            return self.create_error_response(str(exc))
        key = "chatcmpl-" + uuid.uuid4().hex
        meta = dict(model=self.model_name, id=key, created=int(time.time()))
        events = self.generate(request, raw_request, key, prepared)

        async def stream():
            async with aclosing(events):
                try:
                    async for delta, reason, usage in events:
                        body = dict(meta, object="chat.completion.chunk",
                                    choices=[dict(index=0, delta=delta, finish_reason=reason)])
                        if usage:
                            body["usage"] = usage
                        yield "data: " + json.dumps(body, ensure_ascii=False) + "\n\n"
                except (ValueError, RuntimeError) as exc:
                    yield "data: " + json.dumps({"error": {"message": str(exc)}}) + "\n\n"
                yield "data: [DONE]\n\n"

        if request.stream:
            return stream(), None
        message = {"role": "assistant"}
        parser_calls = []
        try:
            async with aclosing(events):
                async for delta, reason, usage in events:
                    for field in ("content", "reasoning_content"):
                        if field in delta:
                            message[field] = message.get(field, "") + delta[field]
                    parser_calls.extend(delta.get("tool_calls", []))
                    if reason:
                        if parser_calls:
                            message["tool_calls"] = parser_calls
                        return ChatCompletionResponse(**meta, usage=usage, choices=[
                            dict(index=0, message=message, finish_reason=reason)])
        except (RuntimeError, ValueError) as exc:
            return self.create_error_response(str(exc), "server_error", HTTPStatus.INTERNAL_SERVER_ERROR)
