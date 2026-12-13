#!/usr/bin/env python3
"""V100 单卡大张量边界。正式生成与独立的连续 3 GiB 槽读取分别报告。"""

import argparse
import ctypes as ct
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import sys
import traceback
import uuid

import numpy as np

from run_process_tp import ROOT, capture, save_report, wait_case
from run_weight_offload import ENABLE, args_for
from run_weight_offload_capacity import (
    MIB, REQUEST, SEED, TARGET, check_pool, cuda_call, invoke, model_config, pressure, rank_records,
    rank_sizes, require, run_family)
from fastllm_pytools.weight_offload import worker_environment
from tp_process_utils import isolated_process

GIB = 1 << 30
FREE = 4 * GIB
SLOT = 3 * GIB
INVALID = {'zero': '0', 'negative': '-1', 'overflow': str(1 << 64)}
COUNTS = {'cli': len(INVALID), 'module': 7, 'pool': 5, 'slot': 4}


def config_for(family):
    """/** 区分 6 GiB 连续 Gate/Up 和所有层内 FP16 布局合计恰为 3 GiB 的整层预取池。 */"""
    cfg = model_config(1, family)
    if family == 'module':
        cfg.update(hidden_size=8192, intermediate_size=196608)
        require(rank_sizes(cfg, 1)[TARGET] == 6 * GIB, 'wrong Gate/Up size')
    else:
        # 2h 个层归一化元素、2d 个 Q/K 归一化元素、2hd(q+kv) 个投影元素和 3hm 个 MLP 元素。
        cfg.update(hidden_size=7744, intermediate_size=68900, num_attention_heads=8, num_key_value_heads=2)
        sizes = rank_sizes(cfg, 1)
        for i in (0, 1):
            require(sum(v for n, v in sizes.items() if n.startswith(f'model.layers.{i}.')) == SLOT, 'wrong slot')
    return cfg


def launch(folder, row, command, env):
    row['command'] = shlex.join(command)
    (folder / 'command.json').write_text(json.dumps(row, indent=2))
    with (folder / 'stdout.log').open('wb') as out, (folder / 'stderr.log').open('wb') as err:
        with isolated_process(command, cwd=folder, env=env, stdout=out, stderr=err) as process:
            (folder / 'pid').write_text(str(process.pid))
            row['exit_code'] = wait_case(process, 300)
            (folder / 'exit_code').write_text(str(row['exit_code']))
    return (folder / 'stdout.log').read_text(), (folder / 'stderr.log').read_text()


def reject_option(folder, row, build, value):
    command = [str(build / 'fastllm_tp_generate'), '--max-tensor-bytes', value]
    stdout, _ = launch(folder, row, command, os.environ.copy())
    report = json.loads(stdout)
    row['observed_error'] = report.get('error', '')
    require(row['exit_code'] == 1 and report.get('status') == 'FAIL' and not report.get('workers')
            and not report.get('steps') and row['observed_error'] == '--max-tensor-bytes must be a positive uint64',
            f'unexpected option response {report}')


def reject_load(folder, row, cuda, build, limit):
    model = folder.parent / 'tp1_module'
    row.update(mode='baseline', step=0, max_tensor_bytes=limit, weight_bytes=6 * GIB)
    with pressure(cuda, row, None):
        report, log = invoke(build, model, folder, [0], row, rank_sizes(config_for('module'), 1))
    expected = (f'Qwen3 source tensor limit: {TARGET}; tensor_bytes={6 * GIB}; '
                f'limit_bytes={GIB if limit is None else limit}')
    row['observed_error'] = report.get('error', '')
    require(row['exit_code'] == 1 and report['status'] == 'FAIL' and report['group_failed']
            and report['shutdown_complete'] and row['workers_reaped'] and not report['steps']
            and not report.get('token_ids') and expected in row['observed_error'] and expected in log
            and '[weight-read]' not in log, f'expected {expected}, got {row["observed_error"]}')


def slot_output(folder, row):
    """/** 独立核对两轮 FP16 输入、FP32 输出的 W*x，逐元素保留原始结果和误差统计。 */"""
    values = np.fromfile(folder / 'output.f32', dtype='<f4')
    require(values.size == 4 * 196608 and np.isfinite(values).all(), 'incomplete or nonfinite slot output')
    signs = np.where(np.arange(196608) % 2, -1., 1.)
    ref = np.array([8192., 16384., 4096., 8192.])[:, None] * signs
    errors = np.abs(values.reshape(ref.shape) - ref)
    count = int(np.count_nonzero(errors))
    row.update(max_abs_error=float(errors.max()), mean_abs_error=float(errors.mean()), failed_elements=count,
               numeric_status='WARNING' if count else 'PASS', tolerance=0, compared_elements=int(values.size))
    (folder / 'numeric.json').write_text(json.dumps({k: row[k] for k in (
        'max_abs_error', 'mean_abs_error', 'failed_elements', 'numeric_status', 'tolerance', 'compared_elements')}))


def slot_case(folder, row, cuda, build, step, tight, overheads):
    """/**
     * 仅测权重存储的连续槽。核对第 3、7 层两次使用的轨迹、内容、矩阵输出和容量。
     * @param folder,row 独立用例目录和报告。
     * @param cuda,build 父进程施压设备和服务器构建目录。
     * @param step,tight 槽数及是否施加显存压力，受限双槽必须在建池时终止。
     * @param overheads 按步长记录的空闲卡建池前开销。
     * @return 无。异常、错误拒绝阶段、缺失证据和回收失败均判失败。
     */"""
    flags = [ENABLE, '--offload-group-size', '4', '--offload-num-in-group', '1',
             '--offload-prefetch-step', str(step)]
    env = worker_environment(args_for(folder, flags, folder, [0]))
    env['FASTLLM_WEIGHT_OFFLOAD_TRACE'] = '1'
    row.update(flags=flags, environment={k: env.get(k) for k in (
        'FASTLLM_WORKER_WEIGHT_OFFLOAD', 'FASTLLM_WEIGHT_OFFLOAD_TRACE', 'CUDA_VISIBLE_DEVICES',
        'CUDA_MODULE_LOADING')}, step=step, constrained=tight, slot_bytes=SLOT, weight_bytes=SLOT,
        target_free_bytes=FREE if tight else None, layout=[196608, 8192], dtype='FP16', forward_rounds=2)
    require(not tight or step in overheads, 'missing idle calibration')
    with pressure(cuda, row, overheads[step] if tight else None):
        stdout, log = launch(folder, row, [str(build / 'fastllm_weight_slot_check')], env)

    records = rank_records(log, 0)
    names = {TARGET.replace('.0.', f'.{i}.'): SLOT for i in (3, 7)}
    hosts = []
    for kind, item in records:
        if kind == 'offload':
            require(item['name'] in names and int(item['bytes']) == SLOT and int(item['ptr'], 16) > 0
                    and item['mode'] == 'prefetch', item)
            if item['event'] == 'host':
                hosts.append(item['name'])
    require(sorted(hosts) == sorted(names), f'invalid host placement {hosts}')
    oom = tight and step == 2
    free = check_pool(records, names, step, oom, forwards=2, layers=(3, 7))
    row['free_bytes'] = free
    if tight:
        require(abs(free - FREE) <= 32 * MIB and SLOT < free < 2 * SLOT, f'bad slot pressure {free}')
    if oom:
        reason = 'slot check: prefetch GPU slots: out of memory for step=2'
        require(row['exit_code'] == 1 and reason in log.splitlines() and not stdout
                and not (folder / 'output.f32').exists(), f'expected double-slot OOM: {log[-350:]}')
        row.update(observed_error=reason, failure_phase='pool')
        return

    require(row['exit_code'] == 0, f'slot worker failed: {log[-350:]}')
    evidence = json.loads(stdout)
    require(evidence == dict(verified_bytes=4*SLOT, pool_bytes=step*SLOT), 'wrong verified or pool bytes')
    row.update(evidence)
    slot_output(folder, row)
    if not tight:
        overheads[step] = row['idle_bytes'] - free


def run_extra(output, rows, metadata, name, backend, check, *args):
    row = dict(case=name, backend=backend, status='FAIL', reason='')
    folder = output / name
    folder.mkdir()
    rows.append(row)
    print(name, 'START', flush=True)
    try:
        check(folder, row, *args)
        row['status'] = 'PASS'
    except Exception as error:
        row['reason'] = f'{type(error).__name__}: {error}'
        (folder / 'failure.log').write_text(traceback.format_exc())
    print(name, row['status'], row['reason'], 'free_bytes', row.get('free_bytes'), flush=True)
    save_report(output, rows, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--family', choices=COUNTS, action='append', help='可重复指定复测组，默认全跑')
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    args = parser.parse_args()
    families = list(dict.fromkeys(args.family or COUNTS))
    build = args.build.resolve()
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                      '_offload_gib_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    print(output, flush=True)
    metadata = dict(expected_case_count=sum(COUNTS[f] for f in families), families=families,
                    command=shlex.join([sys.executable, *sys.argv]), git=capture(['git', 'rev-parse', 'HEAD']),
                    report_title='单卡 6 GiB 权重和 3 GiB 预取槽', warmup=0, iterations=1, repeats=1,
                    report_description='正式生成与独立连续槽分开验证。受限用例在目标分配前保留约 4 GiB 显存。',
                    seed=SEED, numpy=np.__version__, request=REQUEST, models={}, target_free_bytes=FREE,
                    gpu=capture(['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total', '--format=csv']),
                    cuda=capture(['nvcc', '--version']), execution_complete=False)
    rows = []
    try:
        cache = (build / 'CMakeCache.txt').read_text()
        metadata['arch'] = re.search(r'^CUDA_ARCH:[^=]+=(.+)$', cache, re.M)[1]
        os.environ.pop('FASTLLM_WEIGHT_OFFLOAD_REFERENCE_DIR', None)
        if 'cli' in families:
            for key, value in INVALID.items():
                run_extra(output, rows, metadata, 'reject_' + key, 'TP CLI', reject_option, build, value)

        if any(f != 'cli' for f in families):
            cuda = ct.CDLL(str(Path(os.environ['CUDA_HOME']) / 'lib64/libcudart.so'))
            cuda_call(cuda.cudaSetDevice, 0)
            cuda_call(cuda.cudaFree, None)
        for family in ('module', 'pool'):
            if family not in families:
                continue
            cfg = config_for(family)
            run_family(cuda, build, output, [0], family, rows, metadata, config=cfg, target_free_bytes=FREE,
                       max_tensor_bytes=max(rank_sizes(cfg, 1).values()))
            if family == 'module':
                for name, limit in [('default', None), ('minus_one', 6 * GIB - 1)]:
                    run_extra(output, rows, metadata, 'reject_limit_' + name, 'TP loader', reject_load,
                              cuda, build, limit)

        if 'slot' in families:
            overheads = {}
            for tight in (False, True):
                for step in (2, 1):
                    name = f'slot_step{step}_' + ('tight' if tight else 'idle')
                    run_extra(output, rows, metadata, name, 'WeightOffload + cuBLAS', slot_case,
                              cuda, build, step, tight, overheads)
        require(len(set(row['case'] for row in rows)) == len(rows), 'duplicate case')
        metadata['execution_complete'] = True
    except Exception:
        metadata['exception'] = traceback.format_exc()
        print(metadata['exception'], file=sys.stderr)
    status = save_report(output, rows, metadata)
    print(f'{status} {sum(r["status"] == "PASS" for r in rows)}/{metadata["expected_case_count"]}', flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
