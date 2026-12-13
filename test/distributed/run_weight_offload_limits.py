#!/usr/bin/env python3
"""第五轮。单卡专家分页容量、KV 显存不足、跨卡全显存基线和独立 CPU 预算边界。"""

import argparse
from contextlib import nullcontext
import ctypes as ct
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import sys
import traceback
import uuid

import numpy as np

from fastllm_pytools.weight_offload import worker_environment
from generation_alignment import compare_generation_all
from run_process_tp import ROOT, capture, case_process, save_report, wait_case
from run_weight_offload import ENABLE, PAGE, args_for, expected_expert_file, infer, moe_fixture
from run_weight_offload_capacity import MIB, cuda_call, pressure, require
from run_weight_offload_paging import (BIG, HOST_ERROR, ROW, SLOT_ERROR, check_start, check_steps,
                                       digest, large_fixture, one, records, reject_worker, select)

GIB = 1024 * MIB
# 三个等大 FP16 矩阵的行字节数必须是 6 的倍数，保留 8 对齐的矩阵维度。
HIDDEN, INTERMEDIATE = 5464, 32752
EXPERT = 6 * HIDDEN * INTERMEDIATE
KV = 384 * MIB
KV_OOM = f'MoE KV allocation bytes={KV}: out of memory'
MISSING = 'set --paged-experts-host-memory-gb: missing '
HOST_CASES = [(False, 16, None), (False, 10, HOST_ERROR), (False, 8, HOST_ERROR), (False, 4, HOST_ERROR),
              (True, 16, None), (True, 10, None), (True, 8, None), (True, 4, SLOT_ERROR)]


def matrix():
    """/**
     * 预算组使用精确的 1 GiB 逻辑行。GPU 组另行计数，只有超出单卡的模型使用 EP4 基线。
     * @return 按独立模型和边界类型分组的用例列表。
     */"""
    planner = [
        dict(name='auto_16', available=16 * GIB, rows=4, root=True),
        dict(name='auto_below_16', available=16 * GIB - 1, error=SLOT_ERROR),
        dict(name='auto_14_reject_two', available=14 * GIB, error=SLOT_ERROR),
        dict(name='auto_14_one', available=14 * GIB, k=1, rows=1),
        dict(name='auto_below_14', available=14 * GIB - 1, k=1, error=SLOT_ERROR),
        dict(name='auto_reserve_all', available=10 * GIB, k=1, error=SLOT_ERROR),
        dict(name='auto_parent_limit', available=14 * GIB, k=1, parent=True, rows=1),
        dict(name='auto_host_limit', available=14 * GIB, k=1, host=True, rows=1),
        dict(name='auto_v1', available=14 * GIB, k=1, v1=True, rows=1),
        dict(name='auto_no_meminfo', missing='meminfo', error=MISSING + 'MemAvailable'),
        dict(name='auto_no_usage', missing='usage', error=MISSING + 'cgroup usage')]
    small = [
        dict(name='eight_baseline', baseline=True), dict(name='eight_exact', budget_bytes=8 * ROW),
        dict(name='seven_reject', budget_bytes=7 * ROW, error=HOST_ERROR)]
    vram = [
        dict(name='top2_baseline', baseline=True), dict(name='top2_idle_auto', k='auto'),
        dict(name='top2_idle_four', k=4), dict(name='top2_tight_default', k=None, tight=True),
        dict(name='top2_tight_auto', k='auto', tight=True), dict(name='top2_tight_two', k=2, tight=True),
        dict(name='top2_manual_kv_oom', tight=True, k=2, error=KV_OOM)]
    for case in vram:
        case['tokens'] = KV // (4 * 4 * 64)
    host = [dict(name='large_ep4_baseline', baseline=True)]
    for disk, gb, error in HOST_CASES:
        name = ('disk' if disk else 'ram') + f'_{gb}g'
        entry = dict(disk=disk, budget_bytes=gb * GIB, error=error)
        planner.append(dict(name='plan_' + name, rows=min(4, gb // 4), **entry))
        host.append(dict(name='large_' + name, **entry))
    host.append(dict(name='large_auto_live', disk=True))
    return dict(planner=planner, small=small, vram=vram, host=host)


def snapshot(folder, case):
    """/**
     * 写入隔离的 proc 和 cgroup 文件快照，仅供独立 C++ 预算程序读取。
     * @param folder 单项输出目录，推理进程始终读取实际系统路径。
     * @param case 宿主或容器可用量、层级及缺失信息场景。
     */"""
    proc = folder / 'proc'
    (proc / 'self').mkdir(parents=True)
    available = case.get('available', 16 * GIB)
    if case.get('missing') != 'meminfo':
        host = available if case.get('host') else 64 * GIB
        (proc / 'meminfo').write_text(f'MemAvailable: {host // 1024} kB\n')
    root = folder / 'sys/fs/cgroup'
    v1 = case.get('v1')
    if v1:
        root = root / 'memory'
    current = root if case.get('root') else root / 'worker'
    current.mkdir(parents=True)
    group = '/' if current == root else '/worker'
    (proc / 'self/cgroup').write_text(('2:memory:' if v1 else '0::') + group + '\n')
    for path in ([root] if current == root else [root, current]):
        limited = not case.get('host') and path == (root if case.get('parent') else current)
        limit = (available if limited else 48 * GIB) + GIB
        (path / ('memory.limit_in_bytes' if v1 else 'memory.max')).write_text(str(limit))
        if case.get('missing') != 'usage':
            (path / ('memory.usage_in_bytes' if v1 else 'memory.current')).write_text(str(GIB))


def probe(build, folder, case, row):
    """/**
     * 以真实 C++ 容量函数计算完整行数，核对自动预算和拒绝原因。
     * @param build 服务器构建目录。
     * @param folder 该项独占的文件快照及进程日志目录。
     * @param case 逻辑模型每个专家精确占 1 GiB 的用例。
     * @param row 保存进程结果及预算证据。
     */"""
    folder.mkdir()
    snapshot(folder, case)
    cmd = [str(build / 'fastllm_paged_budget_check'), str(folder), str(case.get('budget_bytes', 'auto')),
           str(int(case.get('disk', True))), str(case.get('k', 2))]
    row.update(backend='C++ CPU budget snapshot', slot_bytes=GIB, command=shlex.join(cmd))
    (folder / 'command.txt').write_text(row['command'])
    with (folder / 'stdout').open('wb') as out, (folder / 'stderr').open('wb') as err:
        with case_process(cmd, stdout=out, stderr=err) as proc:
            (folder / 'pid').write_text(str(proc.pid))
            rc = row['exit_code'] = wait_case(proc, 20)
    (folder / 'exit_code').write_text(str(rc))
    stdout = (folder / 'stdout').read_text()
    stderr = (folder / 'stderr').read_text()
    values = {key: int(v) for key, v in re.findall(r'(\w+)=(\d+)', stdout)}
    row['observed'] = values
    if not case.get('missing'):
        if 'available' in case:
            limits = row['cgroups'] = select(records(stderr), 'cgroup')
            require(len(limits) == (1 if case.get('root') else 2), f'wrong cgroup depth {limits}')
        available = case.get('available', 0)
        budget = case.get('budget_bytes', 16 * GIB if available >= 16 * GIB else max(0, available - 10 * GIB))
        require(values.get('budget') == budget, f'{values} expected budget {budget} {stderr}')
    if case.get('error'):
        require(rc == 1 and case['error'] in stderr and 'rows' not in values, f'{rc} {stdout} {stderr}')
        row['diagnostic'] = stderr.splitlines()[-1]
    else:
        require(rc == 0 and values.get('rows') == case['rows'] and
                values.get('used') == case['rows'] * GIB * 4, f'{rc} {stdout} {stderr}')


def verify_cache(source, cache):
    """/**
     * 分块逐字节核对磁盘缓存与原始 FP16 权重，最多同时保留两块 8 MiB 缓冲。
     * @param source 大模型单分片 safetensors。
     * @param cache 已发布的全部专家文件，逻辑顺序是层、专家、Down、Gate、Up。
     */"""
    with source.open('rb') as src, cache.open('rb') as dst:
        length, = struct.unpack('<Q', src.read(8))
        header = json.loads(src.read(length))
        for layer in range(4):
            for expert in range(4):
                for part in ('down', 'gate', 'up'):
                    key = f'model.layers.{layer}.mlp.experts.{expert}.{part}_proj.weight'
                    start, end = header[key]['data_offsets']
                    require(end - start == EXPERT // 3, f'invalid source layout {key}')
                    src.seek(8 + length + start)
                    for off in range(start, end, 8 * MIB):
                        size = min(end - off, 8 * MIB)
                        data = src.read(size)
                        require(len(data) == size and dst.read(size) == data, f'disk mismatch {key} offset {off-start}')
        require(dst.tell() == EXPERT * 16 and not dst.read(1), 'expert file length')


def fixture(model, family):
    """/** 各组独立生成模型，权重摘要由 FP16 源矩阵计算。 */"""
    if family == 'small':
        cfg, tensors = moe_fixture(model, experts=4, topk=2, indexed=True)
        data = expected_expert_file(cfg, tensors)
        require(len(data) == 8 * ROW, 'expected 8 expert rows')
        return cfg, {divmod(i, 4): digest([(data[i*ROW:(i+1)*ROW], ROW)]) for i in range(8)}
    if family == 'vram':
        return large_fixture(model, topk=2)
    data = large_fixture(model, h=HIDDEN, m=INTERMEDIATE, layers=4)
    require(shutil.disk_usage(model).free >= 17 * GIB, 'need 17 GiB free after writing sparse model')
    return data


def flags_for(case):
    """/** 每项从正式参数解析器生成私有配置，省略 K 时验证缺省自动模式。 */"""
    if case.get('baseline'):
        return []
    flags = [ENABLE, PAGE]
    k = case.get('k', 2)
    if k is not None:
        flags.extend(['--paged-experts-num-resident', str(k)])
    if case.get('disk'):
        flags.append('--paged-experts-enable-disk')
    if 'budget_bytes' in case:
        flags.extend(['--paged-experts-host-memory-gb', str(case['budget_bytes'] / GIB)])
    if 'tokens' in case:
        flags.extend(['--tokens', str(case['tokens'])])
    return flags


def check_oom(folder, row, hashes):
    """/**
     * 手动 K 的 KV 失败必须发生在两行 GPU 权重已经真实装入后。
     * @param folder 子进程证据目录。
     * @param row 记录发生故障前的显存和专家槽。
     * @param hashes 由源数据计算的专家摘要。
     */"""
    log = (folder / 'native.stderr.log').read_text()
    events = records(log)
    cap = row['capacity'] = one(events, 'capacity')
    spare = cap['free'] - cap['nonpaged']
    require(cap['minimum'] == 2 * BIG and cap['kv'] == KV and 2 * BIG <= spare < 2 * BIG + KV, cap)
    require(log.index('[paged-experts] ready') < log.index(KV_OOM), 'KV failure before GPU slot initialization')
    require(len(select(events, 'gpu')) == 2, 'manual K did not allocate two slots')
    for idx in range(2):
        gpu = one(events, 'gpu', layer=0, slot=idx)
        require((gpu['expert'], gpu['fnv'], gpu['bytes']) == (idx, hashes[0, idx], BIG), gpu)
    row['gpu_slots'] = 2


def model_case(build, out, family, case, row, state):
    """/**
     * 通过正式进程会话做自由生成，对比全显存生成，逐层核对实际分页及磁盘状态。
     * @param build 原生程序目录。
     * @param out 本轮独立结果目录。
     * @param family 模型组名。
     * @param case 单一启动配置。
     * @param row 保存实际请求、资源和错误。
     * @param state 本组共享的源模型、全显存输出和空闲卡容量校准。
     */"""
    model, cfg, hashes = state['model'], state['cfg'], state['hashes']
    folder = out / case['name']
    baseline = case.get('baseline', False)
    devices = [0, 1, 2, 3] if family == 'host' and baseline else [0]
    prompts = [[1, 2]] if family != 'host' else [[1]]
    row.update(flags=flags_for(case), devices=devices, prompts=prompts, dtype='F16',
               backend='Qwen2 MoE CUDA Eager EP4' if len(devices) == 4 else 'Qwen2 MoE CUDA Eager single')
    args = args_for(model, row['flags'], out / family, devices)
    env = worker_environment(args)
    config = row['config'] = json.loads(env.get('FASTLLM_WORKER_WEIGHT_OFFLOAD', '{}'))
    if not baseline:
        require(config['resident'] == (case.get('k', 2) or 'auto'), config)
        if 'budget_bytes' in case:
            require(int(config['budget']) == case['budget_bytes'], config)
    if case.get('error'):
        reject_worker(build, model, folder, env, row, case['error'], after_load=case['error'] == KV_OOM)
        if case['error'] == KV_OOM:
            check_oom(folder, row, hashes)
        else:
            budget = one(records((folder / 'native.stderr.log').read_text()), 'budget')
            require((budget['bytes'], budget['full_bytes'], budget['disk']) ==
                    (case['budget_bytes'], state['full'], int(case.get('disk', False))), budget)
            row['observed'] = budget
        return

    proofs = infer(build, model, folder, args, devices, prompts, True, timeout=900 if family == 'host' else 180)
    require(len(proofs) == len(prompts) and (folder / 'shutdown.json').is_file(), 'generation or shutdown incomplete')
    ready = json.loads((folder / 'ready.json').read_text())
    require([w['device'] for w in ready['workers']] == devices, 'wrong worker placement')
    outputs = [r for r, _ in proofs]
    row['generated_tokens'] = [r['token_ids'] for r in outputs]
    if baseline:
        log = (folder / 'native.stderr.log').read_text()
        require('[paged-experts]' not in log and '.experts.' in log, 'incorrect baseline path')
        if family == 'host':
            for rank in devices:
                reads = set(map(int, re.findall(rf'\[weight-read\] rank={rank} .*?name=\S*\.experts\.(\d+)\.', log)))
                require(reads == {rank}, f'EP rank {rank} read experts {reads}')
                require(ready['workers'][rank]['weight_device_bytes'] >= 4 * EXPERT, f'incomplete EP rank {rank}')
    else:
        expected = dict(case, k=case.get('k', 2) or 'auto', restore=bool(case.get('disk') and state.get('published')))
        check_disk = partial(verify_cache, model / 'model.safetensors')
        slots = check_start(folder, cfg, expected, family, hashes, check_disk, row)
        check_steps(proofs, prompts, cfg, hashes, slots, row)
        if family == 'vram':
            routed = [(t['token'], t['choice'], t['expert']) for t in select(records(proofs[0][1]), 'token')]
            require(sorted(routed) == [(0, 0, 1), (0, 1, 2), (1, 0, 2), (1, 1, 3)], routed)
        if case.get('disk'):
            if state.get('published'):
                require(row['cache_file'] == state['published'], 'cache path changed')
            state['published'] = row['cache_file']
            if 'budget_bytes' not in case:
                require(len(row['available_bytes']) > 1, 'missing live cgroup limit')
    reference = outputs if baseline else state.get('reference', [])
    require(len(reference) == len(outputs), 'missing full GPU baseline')
    row['requests'] = [compare_generation_all(actual, ref) for actual, ref in zip(outputs, reference)]
    require(all(r['status'] == 'PASS' for r in row['requests']), 'generation mismatch')
    if baseline:
        state['reference'] = outputs


def forward_margin(row):
    """/**
     * 按空闲卡专家执行时的最低剩余显存测量权重和 KV 之外的开销。
     * @param row 四槽自动模式的完整路由日志与建槽前的容量证据。
     * @return 实测开销向上取整到 16 MiB 后加 32 MiB 余量。容不下计算或可能放下第三槽均报错。
     */"""
    cap = row['capacity']
    free = min(e['free'] for step in row['routes'] for e in select(step['events'], 'memory'))
    used = cap['free'] - free - cap['nonpaged'] - row['gpu_slots'] * row['slot_bytes'] - cap['kv']
    unit = 16 * MIB
    margin = (used + unit - 1) // unit * unit + 32 * MIB
    require(0 <= used < margin <= BIG - 8 * MIB, f'cannot isolate two slots: {used=} {margin=}')
    row.update(observed_forward_bytes=used, forward_margin_bytes=margin)
    return margin


def run_group(build, out, family, cases, rows, meta):
    """/**
     * 每组只生成一次权重。显存施压只在子进程运行期间持有，并在每项退出时检查回收。
     * @param build 已构建程序目录。
     * @param out 独立结果目录。
     * @param family 测试组。
     * @param cases 已展开的用例列表。
     * @param rows 逐项追加的报告数据。
     * @param meta 环境和模型信息。
     */"""
    state = {}
    cuda = None
    if family != 'planner':
        model = out / ('model_' + family)
        cfg, hashes = fixture(model, family)
        full = 6 * cfg['hidden_size'] * cfg['moe_intermediate_size'] * cfg['num_hidden_layers'] * cfg['num_experts']
        state.update(model=model, cfg=cfg, hashes=hashes, full=full)
        meta['models'][family] = cfg
    if family == 'vram':
        cuda = ct.CDLL(str(Path(os.environ['CUDA_HOME']) / 'lib64/libcudart.so'))
        cuda_call(cuda.cudaSetDevice, 0)
        cuda_call(cuda.cudaFree, None)
    for case in cases:
        name = case['name']
        row = dict(case=name, spec=case, model=family, backend='setup', status='FAIL', reason='')
        rows.append(row)
        print(name, 'START', flush=True)
        try:
            if family == 'planner':
                probe(build, out / name, case, row)
            else:
                overhead = None
                if case.get('tight'):
                    require('calibration' in state, 'missing top2 idle calibration')
                    overhead, nonpaged, forward = state['calibration']
                    # 手动 K 的负例只为装入专家留空间，须在实际申请 KV 时失败。
                    margin = 224 * MIB if case.get('error') else KV + forward
                    row['target_free_bytes'] = nonpaged + 2 * BIG + margin
                with pressure(cuda, row, overhead) if cuda else nullcontext():
                    model_case(build, out, family, case, row, state)
                if name == 'top2_idle_auto':
                    cap = row['capacity']
                    state['calibration'] = row['idle_bytes'] - cap['free'], cap['nonpaged'], forward_margin(row)
            row['status'] = 'PASS'
        except (Exception, SystemExit) as exc:
            row.update(reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        print(name, row['status'], row['reason'][:420], flush=True)
        save_report(out, rows, meta)


def main():
    """/** 独立报告，所有组执行完且没有失败才返回零。 */"""
    groups = matrix()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    parser.add_argument('--family', choices=['all', *groups], action='append', help='可重复指定，省略时运行全部组')
    args = parser.parse_args()
    if args.family and 'all' not in args.family:
        groups = {name: cases for name, cases in groups.items() if name in args.family}
    names = [c['name'] for group in groups.values() for c in group]
    require(len(set(names)) == len(names) <= 50, 'invalid case count')
    out = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                   '_offload_limits_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    print(out, flush=True)
    os.environ.update(FASTLLM_PAGED_EXPERT_AUDIT='1', FASTLLM_WEIGHT_OFFLOAD_TRACE='1')
    build = args.build.resolve()
    meta = dict(command=shlex.join([sys.executable, *sys.argv]), git=capture(['git', 'rev-parse', 'HEAD']),
                gpu=capture(['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total', '--format=csv']),
                cuda=capture(['nvcc', '--version']), warmup=0, iterations=1, repeats=1, audit=True,
                report_title='第五轮专家分页容量边界', models={}, seed=20261113, numpy=np.__version__,
                report_description='预算快照独立计数。大模型的全显存基线用 EP4，分页单卡，不比较性能。',
                expected_case_count=len(names), execution_complete=False, cuda_graph=False, prefix_cache=False)
    rows = []
    try:
        cache = (build / 'CMakeCache.txt').read_text()
        meta['arch'] = re.search(r'^CUDA_ARCH:[^=]+=(.+)$', cache, re.M)[1]
        for family, cases in groups.items():
            run_group(build, out, family, cases, rows, meta)
        meta['execution_complete'] = True
    except Exception:
        meta['exception'] = traceback.format_exc()
        print(meta['exception'], file=sys.stderr)
    status = save_report(out, rows, meta)
    print(f'{status} {sum(row["status"] == "PASS" for row in rows)}/{len(names)}', flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
