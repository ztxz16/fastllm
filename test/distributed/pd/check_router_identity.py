"""PD-34：正式 C++ Router/Registry 与真实 HTTP 身份切换桩；不执行模型或 GPU。"""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from fastllm_pytools.pd.router import Router
from fastllm_pytools.pd.routing import Registry
from fastllm_pytools.pd.retry import RetryBudget
from report import run


def require(ok, message):
    """/** 保留具体失败原因，不把控制状态异常当作数值告警。 */"""
    if not ok:
        raise AssertionError(message)


@contextmanager
def endpoint(role, name):
    """/** 提供可更换身份及延迟一次响应的 HTTP 健康端点，不替代模型服务。 */"""
    state = dict(role=role, model="model", healthy=True, load=0, cache_version=1,
                 peer=dict(instance=name, boot=name + "boot", host="host"),
                 cache_snapshot={"old_cache": [1, 2]})
    lock = threading.Lock()
    entered, release = threading.Event(), threading.Event()
    finishing, finish_release = threading.Event(), threading.Event()
    pending = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            with lock:
                value = deepcopy(state)
                delayed = bool(pending)
                if delayed:
                    pending.pop()
            if delayed:
                entered.set()
                if not release.wait(5):
                    self.send_error(504)
                    return
            payload = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            if self.path == "/internal/generate":
                identity = body["identity"]
                value = dict(request=identity["request"], transfer=identity["transfer"])
                self.wfile.write(json.dumps(dict(value, event="token_delta", index=0,
                    token_ids=[7], finish_reason="length")).encode() + b"\n")
                self.wfile.flush()
                finishing.set()
                if not finish_release.wait(5):
                    return
                self.wfile.write(json.dumps(dict(value, event="finished", history=dict(
                    peer=identity["target"], expires_at=time.time() + 60))).encode() + b"\n")
            else:
                self.wfile.write(json.dumps(dict(pair=dict(source={}, target={}))).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield dict(url=f"http://127.0.0.1:{server.server_port}", state=state,
                   lock=lock, entered=entered, release=release, pending=pending,
                   finishing=finishing, finish_release=finish_release)
    finally:
        release.set()
        finish_release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def change(server, name, boot, **extra):
    """/** 原子替换后续 HTTP 响应，已取出的延迟响应仍保留旧身份。 */"""
    with server["lock"]:
        server["state"].update(peer=dict(instance=name, boot=boot, host="host"),
                               cache_snapshot={"new_cache": [3, 4]}, **extra)


def exercise(role, kind):
    """/** 验证旧登记清理、健康门槛和租约隔离；另一 URL 的状态必须保留。 */"""
    with endpoint(role, "old") as first, endpoint(role, "other") as other:
        url = first["url"]
        registry = Registry(policy="sticky_least_loaded")
        services = [(role, url), (role, other["url"]),
                    ("d" if role == "p" else "p", "http://127.0.0.1:1")]
        router = Router(registry, services, token="test-token", model_id="model",
                        tokenizer=None, model_path=None, health_timeout=6)
        for _ in range(2):
            router._probe(role, url)
            router._probe(role, other["url"])
        lease = registry.select(role, "model", [1, 2], session="bound")
        require(lease.worker == "old", "未形成旧实例绑定")
        other_lease = registry.select(role, "model", [5], session="other_session")
        require(other_lease.worker == "other", "未覆盖另一 URL")
        registry.release(other_lease)
        untouched = registry._workers["other"]
        binding = registry._bindings[(role, "model", "other_session")]
        router.histories.update(old_session=dict(url=url, expires_at=time.time() + 60),
                                other_session=dict(url=other["url"], expires_at=time.time() + 60))
        before = registry.snapshot()
        delayed = None
        errors = []
        try:
            if kind == "repeat":
                old_worker = registry.worker(lease)
                router._probe(role, url)
                require(registry.worker(lease) is old_worker, "相同身份探测重建了 Worker")
                require((role, "model", "bound") in registry._bindings, "重复探测清除了绑定")
                require("old_session" in router.histories and old_worker.cached, "重复探测清除了缓存")
                return dict(before=before, after=registry.snapshot(), scope="重复探测不丢状态")

            if kind == "conflict":
                change(first, "other", "replacement_boot")
                try:
                    router._probe(role, url)
                except ValueError:
                    pass
                else:
                    raise AssertionError("另一 URL 的同名实例没有被拒绝")
                require(registry.snapshot() == before and router.peers[url].instance == "old",
                        "冲突响应改变了原登记")
                require("old_session" in router.histories, "冲突响应清除了原历史")
                return dict(before=before, after=registry.snapshot(), scope="跨 URL 同名拒绝")

            if kind in ("late_probe", "unregister_during_probe"):
                first["pending"].append(True)
                def probe():
                    try:
                        router._probe(role, url)
                    except BaseException as error:
                        errors.append(repr(error))
                delayed = threading.Thread(target=probe, daemon=True)
                delayed.start()
                require(first["entered"].wait(3), "未截获旧实例响应")
                if kind == "unregister_during_probe":
                    router.unregister(url)
                    first["release"].set()
                    delayed.join(7)
                    require(not delayed.is_alive() and not errors, "延迟探测未结束")
                    require(set(registry._workers) == {"other"} and url not in router.peers,
                            "注销后的旧响应恢复了登记")
                    return dict(after=registry.snapshot(), scope="注销后迟到响应不得重新注册")

            name = "old" if kind == "reboot" else "new"
            change(first, name, "replacement_boot")
            if kind == "invalid_snapshot":
                first["state"]["cache_snapshot"] = {"bad": [-1]}
                try:
                    router._probe(role, url)
                except ValueError:
                    pass
                else:
                    raise AssertionError("非法缓存快照未被拒绝")
                require(not registry._workers[name].healthy and registry._workers[name].successes == 0,
                        "非法快照给新实例累计了健康成功")
                change(first, name, "replacement_boot")
            router._probe(role, url)
            require(not registry._workers[name].healthy, "新实例绕过了连续两次成功门槛")
            require(set(registry._workers) == {name, "other"}, "旧实例登记仍存在")
            require(("old", "oldboot") not in router.cache_versions, "旧 boot 缓存版本残留")
            require((role, "model", "bound") not in registry._bindings, "旧会话绑定残留")
            require("old_session" not in router.histories and "other_session" in router.histories,
                    "回传历史清理范围错误")
            require(not registry._workers[name].history and registry._workers[name].cached == {"new_cache": (3, 4)},
                    "新实例继承了旧历史/缓存，或未载入新快照")
            router._probe(role, url)
            if delayed:
                first["release"].set()
                delayed.join(7)
                require(not delayed.is_alive() and not errors, "延迟探测未结束")
            require(router.peers[url].instance == name and router.peers[url].boot == "replacement_boot",
                    "迟到响应恢复了旧 peer")
            require(set(registry._workers) == {name, "other"}, "迟到响应恢复了旧登记")
            require(registry._workers["other"] is untouched and
                    registry._bindings[(role, "model", "other_session")] == binding,
                    "替换影响了另一 URL 的 Worker 或会话绑定")
            require(("other", "otherboot") in router.cache_versions, "另一 URL 缓存版本丢失")
            try:
                registry.worker(lease)
            except LookupError:
                pass
            else:
                raise AssertionError("旧租约仍能取得当前服务")
            fresh = registry.select(role, "model", [3, 4], session="bound")
            try:
                require(fresh.worker == name and fresh.boot == "replacement_boot", "未选中新实例")
                registry.release(lease)
                registry.release(lease)
                require(registry.worker(fresh).inflight == 1, "旧租约释放影响了新实例")
            finally:
                registry.release(fresh)
            return dict(before=before, after=registry.snapshot(), selected=fresh.worker,
                        boot=fresh.boot, scope="正式探测/选择/释放；不执行模型或 KV")
        finally:
            first["release"].set()
            if delayed:
                delayed.join(7)
            registry.release(lease)
            require(not registry._leases and all(w["inflight"] == 0 for w in registry.snapshot()),
                    "控制回归结束时租约未释放")


def late_history():
    """/** 用正式生成控制流程检查旧 D 的迟到完成事件不会恢复回传历史。 */"""
    with endpoint("p", "p0") as p, endpoint("d", "d0") as d:
        registry = Registry()
        services = [("p", p["url"]), ("d", d["url"])]
        router = Router(registry, services, token="test-token", model_id="model",
                        tokenizer=None, model_path=None, return_kv=True, timeout=8)
        for _ in range(2):
            for role, url in services:
                router._probe(role, url)
        tokens, errors = [], []

        def generate():
            try:
                budget = RetryBudget(time.monotonic() + 8, attempts=1)
                for event in router.generate(dict(token_ids=[1, 2], max_new_tokens=1,
                        eos_token_ids=[]), budget, session="session", live=False):
                    tokens.extend(event["token_ids"])
            except BaseException as error:
                errors.append(repr(error))

        thread = threading.Thread(target=generate, daemon=True)
        thread.start()
        try:
            require(d["finishing"].wait(3), "未取得旧 D 的生成响应")
            change(d, "dnew", "newboot")
            router._probe("d", d["url"])
            router._probe("d", d["url"])
        finally:
            d["finish_release"].set()
            thread.join(10)
        require(not thread.is_alive() and not errors and tokens == [7], "生成控制流程失败：" + str(errors))
        require("session" not in router.histories, "旧实例完成事件重新写入回传历史")
        require(not registry._leases and all(w["inflight"] == 0 for w in registry.snapshot()), "生成租约残留")
        return dict(token_ids=tokens, scope="HTTP 输出桩，不代表模型生成")


def main():
    """/** 展开 P/D 七种身份场景及一次迟到完成事件，共 15 项四格式报告。 */"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    kinds = ("rename", "reboot", "repeat", "conflict", "late_probe", "unregister_during_probe", "invalid_snapshot")
    cases = [(f"identity_{role}_{kind}", lambda r=role, k=kind: exercise(r, k))
             for role in ("p", "d") for kind in kinds]
    cases.append(("identity_d_late_history", late_history))
    return run(cases, args.output, backend="production C++ Router/Registry + HTTP identity stub",
               scope="PD-34 的 15 项控制回归；不代表 C06 真实模型服务复验通过")


if __name__ == "__main__":
    raise SystemExit(main())
