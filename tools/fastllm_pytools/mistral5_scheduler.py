"""Async request scheduling for Mistral 5 Nano, independent of the API protocol."""
import asyncio
import hashlib
from array import array


class DecodeQueue:
    """Coalesce ready streams without waiting indefinitely for a slow client."""

    def __init__(self, engine, active, *, prefill=False):
        self.engine = engine
        self.prefill = prefill
        self.waiting = []
        self.runner = None
        self.width = getattr(engine, "decode_width", None)
        if self.width is None:
            self.width = min(4, engine.max_batch, engine.stats["base_slots"] // (20 if engine.mtp else 10))
        if prefill:
            self.width = min(4, engine.max_batch)
        self.active = active
        self.ready = asyncio.Event()

    def _forward(self, lanes, inputs, sampling):
        if self.prefill:
            return self.engine.prefill_batch(lanes, inputs, sampling, return_reused=True)
        return self.engine._advance(lanes, min(inputs), sampling)

    async def next(self, lane, value, sampling):
        if self.width == 1:
            result = await asyncio.to_thread(self._forward, [lane], [value], [sampling])
            return result[0]
        future = asyncio.get_running_loop().create_future()
        self.waiting.append((lane, value, sampling, future))
        self.ready.set()
        if self.runner is None:
            self.runner = asyncio.create_task(self._run())
        return await future

    async def _run(self):
        try:
            while self.waiting:
                deadline = asyncio.get_running_loop().time() + 0.0015
                # Only merge prompts already queued by the event loop. Streams
                # decoding their next tokens will never join this prefill.
                while not self.prefill and len(self.waiting) < min(self.width, self.active[self.engine]):
                    self.ready.clear()
                    try:
                        await asyncio.wait_for(self.ready.wait(), deadline - asyncio.get_running_loop().time())
                    except asyncio.TimeoutError:
                        break
                batch = self.waiting[:self.width]
                del self.waiting[:self.width]
                lanes, inputs, sampling, futures = zip(*batch)
                try:
                    values = await asyncio.to_thread(self._forward, lanes, inputs, sampling)
                    if len(values) != len(futures):
                        raise RuntimeError("Incomplete Nano batch")
                    for future, value in zip(futures, values):
                        if not future.done():
                            future.set_result(value)
                except Exception as exc:
                    for future in futures:
                        if not future.done():
                            future.set_exception(exc)
        finally:
            self.runner = None


class NanoScheduler:
    """Assign lanes to a FastLLM completion service and batch their CUDA work."""

    def init_fast_llm_model(self):
        self.available = asyncio.Event()
        self.available.set()
        self.free = []
        self.release_error = None
        self.prefixes = {}
        self.active = {engine: 0 for engine in self.model.engines}
        for lane in range(max(e.max_batch for e in self.model.engines)):
            for engine in self.model.engines:
                if lane < engine.max_batch:
                    self.free.append((engine, lane))
        self.cancelled = set()
        self.batches = {e: DecodeQueue(e, self.active) for e in self.model.engines}
        self.prefills = {e: DecodeQueue(e, self.active, prefill=True) for e in self.model.engines}

    async def acquire(self, ids, images):
        while not self.free:
            if self.release_error and not any(self.active.values()):
                raise RuntimeError("No usable Nano lanes after release failure: " + self.release_error)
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
        if engine.elastic or engine.max_batch > 1:
            # Native batched prefill only accepts idle lanes.
            # Wait for reclamation off the event loop. A new owner must never
            # race a delayed release of the preceding request on this lane.
            task = asyncio.get_running_loop().run_in_executor(None, engine.release_lane, lane)
            task.add_done_callback(lambda done: self._recycle(engine, lane, done))
        else:
            self._recycle(engine, lane)

    def _recycle(self, engine, lane, done=None):
        self.active[engine] -= 1
        self.batches[engine].ready.set()
        if done is not None:
            try:
                done.result()
            except (Exception, asyncio.CancelledError) as exc:
                # Do not let a subsequent request inherit a partially retired
                # KV cache. Wake waiters if the last usable lane failed.
                self.prefixes.pop((engine, lane), None)
                self.release_error = str(exc) or type(exc).__name__
                asyncio.get_running_loop().call_exception_handler({
                    "message": f"Nano failed to release lane {lane}", "exception": exc})
                if not any(self.active.values()):
                    self.available.set()
                return
        self.free.append((engine, lane))
        self.available.set()
