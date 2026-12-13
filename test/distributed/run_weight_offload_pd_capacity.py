#!/usr/bin/env python3
"""通过正式 P/D 服务和 Router 检验单端显存不足时的权重分配、生成及资源回收。"""

import argparse
from contextlib import ExitStack
import ctypes as ct
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import signal
import sys
import traceback
import urllib.error
import uuid

import run_weight_offload_pd_forward as pd
from fastllm_pytools.pd.cli import fingerprint
from fastllm_pytools.pd.http import rpc
from generation_alignment import compare_generation_top5
from run_process_tp import ROOT, capture, save_report
from run_weight_offload_capacity import (
    MIB, SEED, TARGET, cuda_call, flags_for, model_config, pressure, rank_sizes, require, save_tokenizer, write_model)
from run_weight_offload_multi import CASES, verify_oom, verify_rank
from run_weight_offload_pd import service

REQUEST = dict(pd.GENERATION, token_ids=[2, 3, 4, 5])
# D 端交接后还要建立 Decode 工作区。同步扩大单槽与预算，仍使双槽超过可用显存。
TARGET_FREE = {'module': 576 * MIB, 'pool': 2112 * MIB}


def matrix(directions, families, roles):
    """/** 每种传输方向和模型先跑全显存，再分别对 P 和 D 做同后端空闲校准及施压。 */"""
    for family in families:
        for direction in directions:
            for mode, step, tight in CASES[family]:
                for role in (['none'] if mode == 'baseline' else roles):
                    variant = f'prefetch{step}' if step else mode
                    case = f'{direction}_{family}_{role}_{variant}_{"tight" if tight else "idle"}'
                    yield dict(case=case, backend='P/D CUDA Eager', topology='pd', family=family,
                               direction=direction, role=role, mode=mode, variant=variant, step=step,
                               constrained=tight, expect_oom=tight and (mode == 'copy' or step == 2),
                               requests=[], status='FAIL', reason='')


def fixture_config(family):
    """/** 单 KV 头由 P 转交 D，普通组一层，预取组两层，每层 Gate/Up 占 768 MiB。 */"""
    return dict(model_config(1, family), num_key_value_heads=1, intermediate_size=49152)


def execute(stack, folder, build, devices, model, cfg, sizes, row, reference):
    """/**
     * 启动对照端、被测端和 Router，提交单条生成请求。负例只在预期阶段允许异常。
     * @param stack 统一按反序关闭本用例启动的服务。
     * @param folder 独立日志目录。
     * @param build 服务器已有原生产物目录。
     * @param devices P、D 的物理 GPU UUID，均将计算卡映射到逻辑卡 0。
     * @param model,cfg 固定种子的本地 FP16 模型及配置。
     * @param sizes 各融合权重的实际布局字节数，用于指定检查列表。
     * @param row 记录启动阶段与原始输出的用例。
     * @param reference 同方向同模型基线，自检时为空。
     * @return 无。调用方在所有进程退出后独立复查原生证据。
     */"""
    token = uuid.uuid4().hex
    endpoints = {}
    steps = folder / 'd' / 'steps.jsonl'
    env = dict(FT_PD_TOKEN=token, FASTLLM_WEIGHT_OFFLOAD_CHECK_WEIGHTS=','.join(sorted(sizes)))
    for role in ('dp' if row['role'] == 'p' else 'pd'):
        row['stage'] = 'startup_' + role
        prefix = [sys.executable, str(Path(pd.__file__).resolve()), '--trace-decode', str(steps)]
        flags = ['--pd-model-id', row['model_id']]
        if role == row['role']:
            flags += flags_for(row['mode'], row['step'])
        health = service(stack, folder, model, build, role, devices if role == 'p' else devices[::-1],
                         1, flags, '', 180, extra_env=env, prefix=prefix if role == 'd' else None)
        require(health['model'] == row['model_id'], f'{role} wrong model')
        endpoints[role] = (folder / role / 'endpoint.txt').read_text()

    row['stage'] = 'router'
    router = pd.start_router(stack, folder, model, endpoints, row['direction'], token, model_id=row['model_id'])
    before = pd.evidence(endpoints, token, 0, folder / 'before.json')
    pd.save(folder / 'input.json', REQUEST)
    row['stage'] = 'request'
    try:
        response = rpc(router, '/v1/completions', dict(REQUEST, stream=False, return_token_ids=True),
                       token=token, timeout=135)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        (folder / 'error.txt').write_bytes(raw)
        row['http_status'] = exc.code
        if row['expect_oom'] and row['mode'] == 'copy':
            try:
                rpc(endpoints[row['role']], '/health', token=token, timeout=5)
            except urllib.error.HTTPError as unavailable:
                if unavailable.code == 503:
                    row['failed_health'] = json.loads(unavailable.read())
                    pd.save(folder / 'failed_health.json', row['failed_health'])
        raise RuntimeError(f'HTTP {exc.code} {raw.decode(errors="replace")[:400]}') from exc

    row['stage'] = 'response'
    pd.save(folder / 'response.json', response)
    require(response['model'] == row['model_id'], 'router selected wrong model')
    after = pd.evidence(endpoints, token, 1, folder / 'after.json')
    info = pd.handoff(before, after, row['direction'], devices, 1, cfg, len(REQUEST['token_ids']))
    outputs = [json.loads(line) for line in steps.read_text().splitlines()]
    actual = pd.output_report(REQUEST, response, outputs, info['transfer'])
    pd.save(folder / 'actual.json', actual)
    row['actual'] = actual
    info.update(compare_generation_top5(actual, actual if reference is None else reference['actual']))
    row['requests'].append(info)
    pd.save(folder / 'comparison.json', info)
    require(info['status'] == 'PASS', 'generation mismatch')
    row['stage'] = 'shutdown'


def inspect_case(folder, row, sizes, reference, error):
    """/**
     * 核查指定端的 worker 错误、各端权重位置、内容摘要、前向事件、退出状态和实际容量。
     * @param folder 当前用例目录。服务已退出，日志不会再追加。
     * @param row 本次期望的角色、策略、失败点和运行结果。
     * @param sizes 本地融合后的 FP16 权重大小。
     * @param reference 全显存基线记录，基线自身传 None。
     * @param error 正式服务的异常，不能用单纯断连或超时替代分配失败。
     * @return 无。任何证据缺失或生命周期异常都会导致该项失败。
     */"""
    if error is not None and not row['expect_oom']:
        raise error
    if row['expect_oom']:
        phase = 'request' if row['mode'] == 'copy' else 'startup_' + row['role']
        require(row['stage'] == phase and error is not None, f'expected OOM during {phase}, got {row["stage"]}')
        steps = folder / 'd' / 'steps.jsonl'
        require(not steps.exists() or not steps.stat().st_size, 'D returned tokens after failure')
        row['service_error'] = str(error)[:500]
    else:
        require(row['stage'] == 'shutdown' and len(row['requests']) == 1, 'missing completion')

    workers = []
    for role in 'pd':
        path = folder / role
        native, = path.rglob('native.stderr.log')
        log = native.read_text()
        code = int((path / 'exit_code').read_text())
        ready = native.parent / 'ready.json'
        target = role == row['role']
        fault = target and row['expect_oom']
        local = row if target else dict(row, mode='baseline', expect_oom=False)
        if fault:
            verify_oom(row, error, row['requests'], log, ready.exists())
            if row['mode'] == 'prefetch':
                require(code == 1, f'unexpected startup exit {code}')
                workers.append(row['fault_pid'])
            else:
                health = row.get('failed_health', {})
                require(row.get('http_status') == 503 and health.get('healthy') is False
                        and health.get('role') == role and health.get('load') == 0,
                        f'failed service still active or missing HTTP evidence {health}')
                require(code in (0, 143), f'abnormal target exit {code}')
        else:
            require(code in (0, 143) and json.loads((native.parent / 'shutdown.json').read_text())['shutdown_complete'],
                    f'{role} failed to shut down, exit={code}')
        if not fault or row['mode'] == 'copy':
            state = json.loads(ready.read_text())
            require(state['execution'] == 'eager' and len(state['workers']) == 1, f'{role} backend')
            pid = state['workers'][0]['pid']
            require(not fault or pid == row['fault_pid'], 'wrong worker failed')
            workers.append(pid)

        hashes = reference[role]['hashes'] if reference else None
        calls = 1 if role == 'p' else REQUEST['max_new_tokens']
        info = verify_rank(local, 0, sizes, log, None, hashes, forwards=calls)
        if hashes and 'hashes' in info:
            require(hashes == info['hashes'], f'{role} differs from baseline')
        row[role] = info
        pd.save(path / 'weights.json', info)
        if target:
            check_capacity(row, sizes, info['free'])

    if (folder / 'router').exists():
        code = int((folder / 'router' / 'exit_code').read_text())
        require(code in (0, 143, -signal.SIGTERM), f'router failed, exit={code}')
    require(len(set(workers)) == 2 and all(not Path(f'/proc/{p}').exists() for p in workers),
            f'worker leak or duplicate {workers}')
    row['workers_reaped'] = True


def check_capacity(row, sizes, samples):
    """/** 按首次读取或建池时的实际余量复核压力，所有 UVA 读取都必须低于单个副本大小。 */"""
    row.update(free_bytes=samples[0], weight_bytes=sizes[TARGET])
    if row['family'] == 'pool':
        row['slot_bytes'] = sum(v for k, v in sizes.items() if k.startswith('model.layers.0.'))
    if row['constrained']:
        require(abs(samples[0] - row['target_free_bytes']) <= 64 * MIB, f'pressure drift {samples}')
        if row['family'] == 'module':
            require(max(samples) < sizes[TARGET], f'module fits in VRAM {samples}')
        else:
            require(row['slot_bytes'] < samples[0] < 2 * row['slot_bytes'], f'wrong pool boundary {samples}')


def run_cases(cuda, build, output, devices, cases, rows, meta):
    """/** 各模型只生成一次，基线按方向隔离，显存开销按角色、策略和步长分别校准。 */"""
    baselines, overheads = {}, {}
    for row in cases:
        family, role = row['family'], row['role']
        key = (family, row['direction'])
        calibration = (*key, role, row['variant'])
        folder = output / row['case']
        folder.mkdir()
        rows.append(row)
        print(row['case'], 'START', flush=True)
        try:
            model = output / family
            if family not in meta['models']:
                cfg = fixture_config(family)
                write_model(model, cfg)
                save_tokenizer(model, cfg)
                meta['models'][family] = dict(config=cfg, fingerprint=fingerprint(model))
            source = meta['models'][family]
            cfg = source['config']
            sizes = rank_sizes(cfg, 1)
            row.update(model=family, model_id=source['fingerprint'], dtype='FP16')
            if row['mode'] != 'baseline':
                require(key in baselines, 'no successful matching P/D baseline')
            if row['constrained']:
                require(calibration in overheads, 'no successful idle calibration')
                row['target_free_bytes'] = TARGET_FREE[family]
            pd.save(folder / 'case.json', row)

            cuda_call(cuda.cudaSetDevice, int(role == 'd'))
            with pressure(cuda, row, overheads[calibration] if row['constrained'] else None):
                error = None
                with ExitStack() as stack:
                    try:
                        execute(stack, folder, build, devices, model, cfg, sizes, row, baselines.get(key))
                    except Exception as exc:
                        error = exc
                        (folder / 'exception.txt').write_text(traceback.format_exc())
                inspect_case(folder, row, sizes, baselines.get(key), error)
            if row['mode'] == 'baseline':
                baselines[key] = row
            elif not row['constrained']:
                overheads[calibration] = row['idle_bytes'] - row['free_bytes']
            row['status'] = 'PASS'
        except Exception as exc:
            row.update(reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        print(row['case'], row['status'], row['reason'][:320], flush=True)
        save_report(output, rows, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    parser.add_argument('--direction', action='append', choices=['pull', 'push'])
    parser.add_argument('--family', action='append', choices=['module', 'pool'])
    parser.add_argument('--role', action='append', choices=['p', 'd'])
    parser.add_argument('--devices', help='按物理 UUID 指定 P、D，默认使用前两张卡')
    args = parser.parse_args()
    cases = list(matrix(dict.fromkeys(args.direction or ('pull', 'push')),
                        dict.fromkeys(args.family or ('module', 'pool')), dict.fromkeys(args.role or ('p', 'd'))))
    build = args.build.resolve()
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                      '_offload_pd_capacity_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    print(output, flush=True)
    meta = dict(expected_case_count=len(cases), command=shlex.join([sys.executable, *sys.argv]),
                git=capture(['git', 'rev-parse', 'HEAD']), warmup=0, iterations=1, repeats=1,
                report_title='P/D 单端显存边界与跨卡生成', request=REQUEST, models={}, seed=SEED,
                report_description='以全显存推理为对照。预期 OOM 仅接受指定端的整块副本或双槽分配失败。',
                gpu=capture(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version', '--format=csv']),
                cuda=capture(['nvcc', '--version']), execution_complete=False)
    rows = []
    try:
        cache = (build / 'CMakeCache.txt').read_text()
        meta['arch'] = re.search(r'^CUDA_ARCH:[^=]+=(.+)$', cache, re.M)[1]
        os.environ['FT_PD_CORE_LIBRARY'] = str(build / '_pd_core.so')
        os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'tools'), os.environ.get('PYTHONPATH', '')])
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        os.environ.pop('FASTLLM_WEIGHT_OFFLOAD_REFERENCE_DIR', None)
        available = capture(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader']).splitlines()
        devices = args.devices.split(',') if args.devices else available[:2]
        require(len(devices) == len(set(devices)) == 2 and set(devices) <= set(available), 'expected 2 distinct GPUs')
        meta['devices'] = devices
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(devices)
        cuda = ct.CDLL(str(Path(os.environ['CUDA_HOME']) / 'lib64/libcudart.so'))
        for device in (0, 1):
            cuda_call(cuda.cudaSetDevice, device)
            cuda_call(cuda.cudaFree, None)
        run_cases(cuda, build, output, devices, cases, rows, meta)
        meta['execution_complete'] = True
    except Exception:
        meta['exception'] = traceback.format_exc()
        print(meta['exception'], file=sys.stderr)
    status = save_report(output, rows, meta)
    print(f'{status} {sum(r["status"] == "PASS" for r in rows)}/{len(cases)}', flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
