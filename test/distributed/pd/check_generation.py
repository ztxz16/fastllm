"""正式Router生成三级验收；按需采集同请求Top5，证据缺失仍失败，不运行numeric。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[3] / "tools")]
from generation_alignment import compare_token_ids, compare_candidate_outputs
from fastllm_pytools.generation_candidates import validate_trace
from report import run
from generation_reference import ReferenceArchive


def request(url, token, payload):
    data = json.dumps(payload, allow_nan=False).encode()
    query = urllib.request.Request(url.rstrip("/") + "/v1/completions", data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + token})
    began = time.perf_counter()
    with urllib.request.urlopen(query, timeout=300) as response:
        if not payload.get("stream"):
            body = json.load(response)
            ids = body["token_ids"]
            result = dict(token_ids=ids, response=body, elapsed_s=time.perf_counter() - began)
            if payload.get('return_candidates'):
                result.update({k: body.get(k) for k in ('id','model','transfer_id','request_digest','candidate_steps')})
                try:
                    validate_trace(result, payload)
                except ValueError as error:
                    result['candidate_error'] = str(error)
            return result
        ids, deltas, times, done = [], [], [], False
        traced = dict(candidate_steps=[])
        for line in response:
            if not line.startswith(b"data: "):
                continue
            value = line[6:].strip()
            if value == b"[DONE]":
                done = True
                break
            body = json.loads(value)
            if "error" in body:
                raise RuntimeError(body["error"])
            new_ids = body.get("token_ids", [])
            if payload.get('return_candidates') and not new_ids and body.get('candidate_steps'):
                traced['candidate_error'] = 'candidate SSE evidence without output tokens'
            if payload.get('return_candidates') and new_ids:
                for key in ('id','model','transfer_id','request_digest'):
                    if key in traced and traced[key] != body.get(key):
                        traced['candidate_error'] = 'candidate SSE identity changed: ' + key
                    traced.setdefault(key, body.get(key))
                steps = body.get('candidate_steps')
                if not isinstance(steps, list) or len(steps) != len(new_ids):
                    traced['candidate_error'] = 'candidate SSE evidence missing'
                if isinstance(steps, list):
                    traced['candidate_steps'].extend(steps)
            ids.extend(new_ids)
            if new_ids:
                times.append(time.perf_counter() - began)
            deltas.append(body)
        if not done or not ids:
            raise RuntimeError("stream ended without token IDs and DONE")
        result = dict(token_ids=ids, deltas=deltas, arrivals_s=times, elapsed_s=time.perf_counter() - began)
        if payload.get('return_candidates'):
            result.update(traced)
            try:
                validate_trace(result, payload)
            except ValueError as error:
                result['candidate_error'] = str(error)
        return result


def compare_output(output, name, payload, actual, reference, generated):
    """/** 保存正式输出与三级判定；候选必须来自本请求的实际生成，缺证据仍失败。 */"""
    evidence = dict(request=payload, actual=actual, reference=reference,
                    candidate_comparison='raw_logits_top5_v1' if actual.get('candidate_steps') else 'candidate evidence not recorded')
    path = output / (name + '.evidence.json')
    path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False))
    if payload.get('return_candidates') or actual.get('candidate_steps') or reference.get('candidate_steps'):
        result = compare_candidate_outputs(actual, reference, payload, generated)
    else:
        result = compare_token_ids(actual['token_ids'], reference['token_ids'], generated)
    evidence['comparison'] = result
    first = result['first_divergence_token_1based']
    evidence['first_divergence'] = None if first is None else first - 1
    path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False))
    for warning in result['warnings']:
        print(f'WARNING: {name}: {warning}', flush=True)
    if result['status'] != 'PASS':
        raise AssertionError(result['reason'] + f'; first divergence={first}; evidence retained')
    return result


def compare(args, output, name, tokens, *, generated=8, streaming=False, sampling=False, session=None):
    payload = dict(token_ids=tokens, max_new_tokens=generated, top_k=5 if sampling else 0,
        temperature=0.7 if sampling else 0.0, top_p=1.0, seed=20261126, eos_token_ids=[],
        return_token_ids=True, stream=streaming)
    if getattr(args, "candidates", False):
        payload["return_candidates"] = True
    if session:
        payload["session_id"] = session
    reference = (args.archive.obtain(name, payload, request) if args.archive is not None
                 else request(args.reference, args.token, payload))
    if args.record_reference:
        (output / (name + ".evidence.json")).write_text(json.dumps(
            dict(request=payload, reference=reference, comparison="reference recording only"), indent=2))
        if payload.get('return_candidates'):
            validate_trace(reference, payload)
        return dict(prompt_tokens=len(tokens), output_tokens=len(reference["token_ids"]),
                    scope="reference recording; no PD comparison")
    actual = request(args.router, args.token, payload)
    result = compare_output(output, name, payload, actual, reference, generated)
    return dict(prompt_tokens=len(tokens), output_tokens=generated, exact=result['exact_status'],
                accepted_by=result['accepted_by'], top5=result['top5_status'], top5_near_tie=result['top5_near_tie_status'],
                latency_s=actual['elapsed_s'], comparison_scope='actual output token IDs; first divergence candidates')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--router", help="待比较的 PD Router URL；仅录制基线时不需要")
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--reference", help="同模型同配置完整服务的 Router URL")
    reference.add_argument("--reference-record", type=Path, help="已完成录制的 reference.json")
    parser.add_argument("--record-reference", action="store_true", help="仅运行完整服务并录制离线基线")
    parser.add_argument("--candidates", action="store_true", help="采集正式生成Top5；两侧均须支持并提供完整候选")
    parser.add_argument("--profile", required=True, help="如 pull_p_tp2_d_tp1_graph0_cache0")
    parser.add_argument("--prompt-token-ids", required=True, type=Path, help="固定 Token ID 数组 JSON")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.record_reference and (not args.reference or args.router):
        parser.error("recording requires --reference and must not specify --router")
    if not args.record_reference and not args.router:
        parser.error("comparison requires --router")
    args.token = os.environ.get("FT_PD_TOKEN", "")
    if not args.token:
        parser.error("FT_PD_TOKEN must be set")
    ids = json.loads(args.prompt_token_ids.read_text())
    if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
        parser.error("prompt token file must be a nonempty uint32 array")
    args.output.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,compute_cap",
        "--format=csv,noheader"], text=True).strip()
    args.archive, setup_error = None, None
    if args.record_reference or args.reference_record:
        try:
            args.archive = ReferenceArchive(args)
        except Exception as error:
            setup_error = f"{type(error).__name__}: {error}"
            (args.output / "reference.setup_error.txt").write_text(setup_error + "\n")
    cases = []
    for length in (1, 128, 511, 512, 513):
        tokens = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
        for streaming in (False, True):
            name = f"{args.profile}_prompt{length}_stream{int(streaming)}"
            cases.append((name, lambda n=name, t=tokens, s=streaming: compare(args, args.output, n, t, streaming=s)))
    name = args.profile + "_first_token_only"
    cases.append((name, lambda n=name: compare(args, args.output, n, ids[:128], generated=1)))
    name = args.profile + "_sampling_fixed_seed"
    cases.append((name, lambda n=name: compare(args, args.output, n, ids[:128], sampling=True)))
    for concurrency in (2, 4):
        name = f"{args.profile}_concurrent{concurrency}"
        def concurrent_case(n=name, count=concurrency):
            with ThreadPoolExecutor(max_workers=count) as pool:
                futures = [pool.submit(compare, args, args.output, n + f"_request{i}",
                    (ids * (514 // len(ids) + 1))[i:i + 512], streaming=True) for i in range(count)]
                details = [future.result() for future in futures]
            return (dict(concurrency=count, scope="reference recording; no PD comparison")
                    if args.record_reference else dict(concurrency=count,
                        exact="PASS" if all(r['exact']=='PASS' for r in details) else "WARNING",
                        accepted_by=','.join(sorted({r['accepted_by'] for r in details}))))
        cases.append((name, concurrent_case))
    name = args.profile + "_multi_turn"
    def multi_turn():
        session = uuid.uuid4().hex
        tokens = ids[:128]
        comparisons = []
        for turn in range(3):
            payload = dict(token_ids=tokens, max_new_tokens=8, temperature=0.0, top_k=0, top_p=1.0,
                seed=20261126, eos_token_ids=[], return_token_ids=True, stream=True, session_id=session)
            if args.candidates:
                payload["return_candidates"] = True
            turn_name = name + f"_turn{turn}"
            reference = (args.archive.obtain(turn_name, payload, request) if args.archive is not None
                         else request(args.reference, args.token, payload))
            actual = None if args.record_reference else request(args.router, args.token, payload)
            if actual is None:
                (args.output / (turn_name + '.evidence.json')).write_text(json.dumps(
                    dict(request=payload, actual=actual, reference=reference, comparison='reference recording only'), indent=2))
            else:
                comparisons.append(compare_output(args.output, turn_name, payload, actual, reference, 8))
            tokens = tokens + (reference if actual is None else actual)["token_ids"] + ids[:4]
        if args.record_reference:
            return dict(turns=3, scope="complete history reference recording; no PD comparison")
        return dict(turns=3, exact="PASS" if all(r['exact_status']=='PASS' for r in comparisons) else "WARNING",
                    accepted_by=','.join(sorted({r['accepted_by'] for r in comparisons})),
                    scope="complete history supplied; enable return-KV to exercise reuse")
    cases.append((name, multi_turn))

    if args.record_reference or args.reference_record:
        def guarded(name, case):
            def execute():
                if setup_error is not None:
                    raise RuntimeError("offline reference preflight failed: " + setup_error)
                result = case()
                args.archive.check_deployment(name)
                return result
            return execute
        cases = [(name, guarded(name, case)) for name, case in cases]
    code = run(cases, args.output, backend="formal HTTP Router -> native workers",
        metadata_extra=dict(gpu=gpu, cuda="recorded by deployed worker command and build logs", profile=args.profile,
                            reference=args.reference, router=args.router,
                            reference_record=str(args.reference_record) if args.reference_record else None,
                            recording=args.record_reference, architecture="see GPU compute_cap above"),
        scope=("15 个正式完整服务用例的离线基线录制，含并发与多轮；不是 PD exact 验收"
               if args.record_reference else
               "单个部署组合的 15 个正式入口生成用例（三级接受；请求候选时必须两侧提供完整证据），含并发与多轮；不含故障注入或性能验收"))
    if args.archive is not None:
        args.archive.finalize(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
