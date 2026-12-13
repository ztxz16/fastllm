#!/usr/bin/env python3
"""五个 P/D 初始化用例。相同模型同时启动两端，在各自进程内采集两个实际权重的放置与内容。"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import socket
import signal
import sys
import time
import urllib.error
import uuid

from run_process_tp import ROOT, capture, case_process, save_report, wait_case
from run_weight_offload import ENABLE, PAGE, routed_fixture
from run_qwen3_shards import partition, save_fixture
from fastllm_pytools.pd.http import rpc

EXPERT = 'model.layers.0.mlp.experts.0.down_proj.weight'
ATTENTION = 'model.layers.3.self_attn.o_proj.weight'


def expected_bytes(tensor, rank, world):
    rows, columns = tensor['shape']
    begin, end = partition(columns, world)[rank]
    data = tensor['data']
    return b''.join(data[2*(r*columns + begin):2*(r*columns + end)] for r in range(rows))


def verify_service(role, log, tensors, places, world):
    records = re.findall(r'\[weight-check\] rank=(\d+) name=(\S+) place=(\w+) bytes=(\d+) fnv1a=(\w+)', log)
    expected = set()
    for rank in range(world):
        for name, place in zip((EXPERT, ATTENTION), places):
            payload = expected_bytes(tensors[name], rank, world)
            digest = 14695981039346656037
            for byte in payload:
                digest = ((digest ^ byte) * 1099511628211) % 2**64
            expected.add((str(rank), name, place, str(len(payload)), f'{digest:016x}'))
    if len(records) != len(expected) or set(records) != expected:
        raise AssertionError(f'{role}: wrong rank/placement/content, expected={expected} observed={records}')


def probe_health(role, port, token):
    """/**
     * 使用正式 PD 控制接口检查启动状态。鉴权失败或响应不符时立即报错。
     * @param role 预期的服务角色 p 或 d。
     * @param port 本机服务的监听端口。
     * @param token 启动该服务时传入的认证令牌。
     * @return 健康响应。连接尚未建立、超时或 HTTP 503 时返回 None 供调用方重试。
     */"""
    try:
        health = rpc(f'http://127.0.0.1:{port}', '/health', token=token, timeout=1)
    except urllib.error.HTTPError as error:
        error.close()
        if error.code != 503:
            raise RuntimeError(f'{role}: /health HTTP {error.code}') from error
        return None
    except (urllib.error.URLError, TimeoutError):
        return None

    if health.get('role') != role or health.get('healthy') is not True:
        raise RuntimeError(f'{role}: invalid /health response')
    return health


def local_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def start_process(stack, path, cmd, env):
    (path / 'command.txt').write_text(shlex.join(cmd))
    stdout = stack.enter_context((path / 'stdout.log').open('wb'))
    stderr = stack.enter_context((path / 'stderr.log').open('wb'))
    process = stack.enter_context(case_process(cmd, stdout=stdout, stderr=stderr, env=env))
    (path / 'pid').write_text(str(process.pid))
    def stop_service():
        # 先让服务关闭独立会话内的原生协调器，保留组长直至 case_process 收尾。
        exited = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if exited is None:
            os.kill(process.pid, signal.SIGTERM)
        (path / 'exit_code').write_text(str(wait_case(process, 60)))

    stack.callback(stop_service)
    return process


def service(stack, root, model, build, role, devices, tp, flags, expected_error, timeout,
            *, extra_env=None, prefix=None):
    path = root / role
    path.mkdir(parents=True)
    port = local_port()
    (path / 'endpoint.txt').write_text(f'http://127.0.0.1:{port}')
    prefix = prefix or [sys.executable, '-m', 'fastllm_pytools.cli']
    cmd = [*prefix, 'serve', str(model), '--role', role,
           '--host', '127.0.0.1', '--port', str(port), '--tp-backend', 'process', '--tp', str(tp),
           '--moe-parallel-mode', 'tp', '--tp-binary', str(build / 'fastllm_tp_generate'),
           '--tp-worker', str(build / 'fastllm_tp_worker'), '--tp-output', str(path),
           '--instance', role, *flags]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(devices), FT_PD_TOKEN='offload-fixture',
               FASTLLM_WEIGHT_OFFLOAD_TRACE='1', FASTLLM_WEIGHT_OFFLOAD_CHECK_WEIGHTS=EXPERT+','+ATTENTION)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'tools'), env.get('PYTHONPATH', '')])
    env.update(extra_env or {})
    process = start_process(stack, path, cmd, env)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        exited = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if exited is not None:
            code = wait_case(process, 1)
            (path / 'exit_code').write_text(str(code))
            logs = (path / 'stderr.log').read_text()
            if expected_error and code != 0 and expected_error in logs and 'D service configuration' in logs:
                if list(path.rglob('ready.json')) or '[weight-read]' in logs or list(path.rglob('native.stderr.log')):
                    raise AssertionError('D opened a worker before rejecting its configuration')
                return None
            raise RuntimeError(f'{role}: exit={code}, see {path}')
        health = probe_health(role, port, env['FT_PD_TOKEN'])
        if health is not None:
            if expected_error:
                raise AssertionError(f'{role} unexpectedly became ready')
            (path / 'health.json').write_text(json.dumps(health))
            return health
        time.sleep(.2)
    raise TimeoutError(f'{role} startup exceeded {timeout} seconds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--devices', default=None, help='三个互异 GPU 的物理编号或 UUID，P 用首卡')
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    args = parser.parse_args()
    devices = (args.devices or os.getenv('CUDA_VISIBLE_DEVICES') or '0,1,2').split(',')[:3]
    if len(set(devices)) != 3:
        parser.error('three distinct GPUs are required')
    build = args.build.resolve()
    out = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                   + '_offload_pd_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    model = out / 'moe'
    config, tensors = routed_fixture(model)
    for layer in range(2, 6):
        for name, tensor in list(tensors.items()):
            if name.startswith('model.layers.1.'):
                tensors[name.replace('layers.1.', f'layers.{layer}.', 1)] = tensor
    config['num_hidden_layers'] = 6
    save_fixture(model, config, tensors, indexed=True)
    group = ['--offload-group-size', '4', '--offload-num-in-group', '1']
    budget = [ENABLE, '--cpu-offload-gb', '20']
    page = [ENABLE, PAGE, '--paged-experts-num-resident', '2']
    gpu = ('gpu', 'gpu')
    cases = [
        ('p_paging', page, [], 2, ('paged', 'gpu'), gpu, ''),
        ('d_group', [], [ENABLE, *group], 1, gpu, ('gpu', 'cpu'), ''),
        ('independent_modes', budget + ['--cpu-offload-params', 'experts'], [ENABLE, *group], 1,
         ('cpu', 'gpu'), ('gpu', 'cpu'), ''),
        ('d_missing_switch', budget, group, 1, ('cpu', 'cpu'), (), ENABLE),
        ('d_paging_tp2', page, page, 2, ('paged', 'gpu'), (), 'TP=1'),
    ]
    metadata = dict(expected_case_count=len(cases), command=shlex.join([sys.executable, *sys.argv]),
                    git=capture(['git', 'rev-parse', 'HEAD']), cuda=capture(['nvcc', '--version']),
                    gpu=capture(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader']),
                    build_cache=(build / 'CMakeCache.txt').read_text() if (build / 'CMakeCache.txt').exists() else None,
                    warmup=0, iterations=1, repeats=1, report_title='P/D 独立权重放置')
    rows = []
    for label, pflags, dflags, world, pplaces, dplaces, failure in cases:
        row = dict(case=label, backend='P/D CUDA Eager', reason='', status='FAIL')
        rows.append(row)
        try:
            root = out / label
            with ExitStack() as stack:
                p = service(stack, root, model, build, 'p', devices, 1, pflags, '', 180)
                d = service(stack, root, model, build, 'd', devices[1:] + devices[:1], world, dflags, failure, 180)
                if d and p['model'] != d['model']:
                    raise AssertionError('P/D model mismatch')
                for role, places, size in [('p', pplaces, 1), ('d', dplaces, world)]:
                    if places:
                        logs = '\n'.join(f.read_text() for f in (root / role).rglob('native.stderr.log'))
                        verify_service(role, logs, tensors, places, size)
            row['status'] = 'PASS'
        except Exception as error:
            row['reason'] = f'{type(error).__name__}: {error}'
        save_report(out, rows, metadata)
    return int(any(r['status'] != 'PASS' for r in rows))


if __name__ == '__main__':
    sys.exit(main())
