"""Router 模型名 HTTP 适配回归；真实 HTTP/正式入口，替身分词与生成，不加载原生库。"""

import argparse
from contextlib import contextmanager
import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from fastllm_pytools.pd import router as router_module
from report import run_cases

MODEL = "test-qwen3-version-1"
OMITTED = object()


class Tokenizer:
    """仅提供可观测的分词/解码边界，不模拟模型计算。"""
    chat_template = "test"
    eos_token_id = 0

    def __init__(self):
        self.preparations = 0

    def __len__(self):
        self.preparations += 1
        return 32

    def encode(self, text, **_):
        self.preparations += 1
        assert text == "hello"
        return [1, 2]

    def apply_chat_template(self, messages, **_):
        self.preparations += 1
        assert messages == [dict(role="user", content="hello")]
        return [1, 2]

    def decode(self, ids, **_):
        assert ids == [7]
        return "answer"


class AdapterRouter(router_module.Router):
    """继承正式 prepare；仅替换原生初始化、探活及生成边界。"""

    def __init__(self, model_path):
        self.model_id, self.model_path = MODEL, model_path
        self.tokenizer = Tokenizer()
        self.token, self.timeout, self.attempts = "test", 10, 1
        self.generated = 0
        self.started = self.closed = False

    def start(self):
        self.started = True

    def close(self):
        self.closed = True

    def generate(self, request, budget, *, session=None, live=True):
        self.generated += 1
        assert request["token_ids"] == [1, 2]
        yield dict(request="test-request", token_ids=[7], finish_reason="length")


@contextmanager
def endpoint():
    """/** 启动正式 HTTP 入口；退出时关闭本次服务器，并禁止意外进入原生实现。 */"""
    ready = threading.Event()
    servers, failures = [], []

    class Server(ThreadingHTTPServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            servers.append(self)

        def serve_forever(self):
            ready.set()
            super().serve_forever(poll_interval=0.02)

    def budget(deadline, attempts):
        return SimpleNamespace(deadline=deadline, attempts=attempts, responded=False, cancelled=False)

    with tempfile.TemporaryDirectory(prefix="pd-router-model-") as directory:
        model_path = Path(directory)
        (model_path / "config.json").write_text(json.dumps(dict(model_type="qwen3", vocab_size=32)))
        router = AdapterRouter(model_path)

        def serve():
            try:
                router_module.serve(router, "127.0.0.1", 0)
            except BaseException as error:
                failures.append(error)
                ready.set()

        with patch.object(router_module, "ThreadingHTTPServer", Server), \
                patch.object(router_module, "RetryBudget", budget), \
                patch.object(router_module._core, "invoke", side_effect=AssertionError("unexpected native call")), \
                patch.object(router_module._core, "stream", side_effect=AssertionError("unexpected native stream")):
            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            try:
                if not ready.wait(5) or failures or not servers:
                    raise RuntimeError(f"HTTP adapter failed to start: {failures}")
                yield router, f"http://127.0.0.1:{servers[0].server_port}"
            finally:
                if servers:
                    servers[0].shutdown()
                thread.join(5)
            assert not thread.is_alive() and not failures and router.closed, "HTTP adapter cleanup failed"


def case(router, url, path, streaming, model, expected, *, token_ids=False):
    """/** 核验 HTTP 错误或实际响应，拒绝路径必须零分词、零生成调用。 */"""
    body = dict(stream=streaming, return_token_ids=True, max_tokens=2)
    if token_ids:
        body.update(token_ids=[1, 2], max_new_tokens=2)
    elif path == "/v1/chat/completions":
        body["messages"] = [dict(role="user", content="hello")]
    else:
        body["prompt"] = "hello"
    if model is not OMITTED:
        body["model"] = model
    prepared, generated = router.tokenizer.preparations, router.generated
    request = urllib.request.Request(url + path, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer test", "Content-Type": "application/json"})
    try:
        response = urllib.request.urlopen(request, timeout=5)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        status, content_type, raw = response.status, response.headers["Content-Type"], response.read().decode()
    assert status == expected, (status, expected, raw)
    prepared = router.tokenizer.preparations - prepared
    generated = router.generated - generated

    if expected != 200:
        assert content_type == "application/json", "invalid streaming request started SSE"
        error = json.loads(raw)["error"]
        assert error["param"] == "model" and error["message"]
        assert error["type"] == ("NotFoundError" if expected == 404 else "InvalidRequestError")
        assert error["code"] == ("model_not_found" if expected == 404 else "invalid_model")
        assert prepared == generated == 0, "rejected model entered tokenization or generation"
    else:
        assert prepared > 0 and generated == 1
        if streaming:
            assert content_type == "text/event-stream"
            frames = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
            assert frames[-1] == "[DONE]"
            chunks = [json.loads(frame) for frame in frames[:-1]]
            assert chunks[0]["model"] == MODEL and chunks[0]["token_ids"] == [7]
            assert chunks[-1]["choices"][0]["finish_reason"] == "length"
            choices = [chunk["choices"][0] for chunk in chunks]
            text = "".join(choice["delta"]["content"] if path == "/v1/chat/completions"
                           else choice["text"] for choice in choices)
        else:
            assert content_type == "application/json"
            result = json.loads(raw)
            assert result["model"] == MODEL and result["token_ids"] == [7]
            assert result["usage"] == dict(prompt_tokens=2, completion_tokens=1, total_tokens=3)
            choice = result["choices"][0]
            assert choice["finish_reason"] == "length"
            text = choice["message"]["content"] if path == "/v1/chat/completions" else choice["text"]
        assert text == "answer"
    return dict(http_status=status, preparations=prepared, generation_calls=generated,
                request=body, response=raw, content_type=content_type)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    variants = [("matching", MODEL, 200), ("omitted", OMITTED, 200), ("null", None, 200),
                ("unknown", "different-model", 404), ("empty", "", 400), ("number", 7, 400),
                ("boolean", True, 400), ("array", [MODEL], 400), ("object", {"name": MODEL}, 400)]
    with endpoint() as (router, url):
        cases = []
        for name, path in (("chat", "/v1/chat/completions"), ("completion", "/v1/completions")):
            for streaming in (False, True):
                for variant, model, status in variants:
                    cases.append((f"{name}_stream{int(streaming)}_{variant}",
                        lambda p=path, s=streaming, m=model, e=status: case(router, url, p, s, m, e)))
        for variant, model, status in variants[:4]:
            cases.append((f"token_ids_{variant}",
                lambda m=model, e=status: case(router, url, "/v1/completions", False, m, e, token_ids=True)))
        source = Path(router_module.__file__)
        metadata = dict(command=shlex.join([sys.executable, *sys.argv]), pid=os.getpid(),
            git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            python=sys.version, architecture=platform.machine(), gpu="not used", cuda="not used",
            backend="production Python HTTP adapter; stub tokenizer/generator/retry budget",
            native_core="not loaded; C++ routing and GPU execution not tested",
            source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            seed="deterministic fixtures", warmup=0, iterations=1, repeats=1)
        return run_cases(cases, args.output, metadata=metadata,
            scope="Router 模型名 HTTP 适配 40 项；真实 HTTP、正式 prepare/serve；分词、生成和重试预算为替身，不含 C++ 路由或 GPU 模型验收")


if __name__ == "__main__":
    raise SystemExit(main())
