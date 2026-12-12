#!/usr/bin/env python3
"""按独立的 rank-local 参考逐字节核对 CPU 预算、筛选、分组和线程读取证据。"""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shlex
import sys
import uuid

from run_process_tp import ROOT, capture, case_process, parse_report, save_report, wait_case
from run_qwen3_shards import fixture, reference
from run_qwen3_device_weights import fp16_reference
from fastllm_pytools.util import make_normal_parser
from fastllm_pytools.weight_offload import worker_environment


def verify_reads(log):
    events = re.findall(r'\[weight-read\] rank=0 thread=(\d+) start_ns=(\d+) end_ns=(\d+) file=(\S+) name=', log)
    for thread, start, end, file in events:
        for other, left, right, path in events:
            if thread != other and file != path and max(int(start), int(left)) < min(int(end), int(right)):
                return
    raise AssertionError('no overlapping reads from different shards on rank 0')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--devices', default='0')
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    args = parser.parse_args()
    devices = [int(x) for x in args.devices.split(',')]
    if not devices or len(set(devices)) != len(devices):
        parser.error('devices must be distinct')
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                      '_offload_placement_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    print(output, flush=True)
    build = args.build.resolve()
    model = output / 'fixture'
    cfg, tensors = fixture(model, indexed=True, num_hidden_layers=8, hidden_size=128,
                           intermediate_size=251, num_key_value_heads=4, head_dim=16)
    first = 2 * cfg['vocab_size'] * cfg['hidden_size']
    cases = [
        ('disabled', [], 0, '', 0),
        ('exact', ['--cpu-offload-gb', str(first / 2**30)], first, '', 0),
        ('cross', ['--cpu-offload-gb', str((first + 1) / 2**30)], first + 1, '', 0),
        ('whole_model', ['--cpu-offload-gb', '20'], 20 << 30, '', 0),
        ('filter', ['--cpu-offload-gb', '20', '--cpu-offload-params', 'mlp', 'mlp.down_proj'], 20 << 30, 'mlp', 0),
        ('group_tail', ['--offload-group-size', '3', '--offload-num-in-group', '2'], 0, '', 3),
        ('serial', ['--cpu-offload-gb', '20', '--threads', '1'], 20 << 30, '', 0),
        ('parallel_read', ['--cpu-offload-gb', '20', '--threads', '4'], 20 << 30, '', 0),
        ('missing_name', ['--cpu-offload-gb', '20', '--cpu-offload-params', 'not_in_model'], 0, '', 0),
    ]
    metadata = dict(expected_case_count=len(cases), git=capture(['git', 'rev-parse', 'HEAD']), seed=0,
                    command=shlex.join([sys.executable, *sys.argv]), warmup=0, repeats=1, iterations=1,
                    gpu=capture(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader']),
                    cuda=capture(['nvcc', '--version']), report_title='逐 rank 卸载权重初始化',
                    build_cache=(build / 'CMakeCache.txt').read_text() if (build / 'CMakeCache.txt').exists() else None)
    rows = []
    for label, flags, budget, segment, group in cases:
        row = dict(case=label, status='FAIL', reason='', backend='FP16 CUDA process')
        rows.append(row)
        directory = output / label
        directory.mkdir()
        try:
            options = ['--enable-cpu-weight-offload', *flags] if flags else []
            cli = make_normal_parser('test').parse_args([str(model), '--tp-backend', 'process', *options])
            env = worker_environment(cli)
            env['FASTLLM_WEIGHT_OFFLOAD_TRACE'] = '1'
            command = [str(build / 'fastllm_tp_model_check'), '--worker', str(build / 'fastllm_tp_worker'),
                       '--devices', args.devices, '--model', str(model), '--output', str(directory / 'data')]
            row['command'] = shlex.join(command)
            with (directory / 'stdout').open('wb') as stdout, (directory / 'stderr').open('wb') as stderr:
                with case_process(command, stdout=stdout, stderr=stderr, env=env) as proc:
                    code = wait_case(proc, 420)
            log = (directory / 'stderr').read_text()
            result = parse_report((directory / 'stdout').read_text())
            if label == 'missing_name':
                if code != 1 or 'not_in_model' not in str(result.get('error')) or not result.get('workers_reaped'):
                    raise AssertionError(f'expected named startup rejection: {result}')
            else:
                if code or result.get('status') != 'PASS':
                    raise AssertionError(f'checker exit={code}: {result}')
                ranks = result['cycles'][0]['ranks']
                if [r['rank'] for r in ranks] != list(range(len(devices))):
                    raise AssertionError('missing or reordered rank reports')
                for rank, actual in enumerate(ranks):
                    plan, _ = reference(cfg, tensors, rank, len(devices))
                    host, pool, total = {}, {}, 0
                    entries = {e['name']: e for e in actual['tensors']}
                    if entries.keys() != plan.keys():
                        raise AssertionError(f'rank={rank} wrong tensor list')
                    for name, tensor in plan.items():
                        payload = fp16_reference(tensor)
                        total += len(payload)
                        if group:
                            match = re.match(r'model\.layers\.(\d+)\.(.*)', name)
                            if match and int(match[1]) % group >= group - 2:
                                host[name] = len(payload)
                                pool[(match[2], tuple(tensor['shape']))] = len(payload)
                        elif (not segment or segment in name.split('.')) and sum(host.values()) < budget:
                            host[name] = len(payload)
                        observed = (directory / 'data' / 'cycle-0' / entries[name]['file']).read_bytes()
                        if observed != payload:
                            raise AssertionError(f'rank={rank} wrong FP16 content for {name}')
                    logged = [(name, int(size)) for name, size in re.findall(
                        rf'rank={rank} mode=\w+ event=host name=(\S+) bytes=(\d+)', log)]
                    if dict(logged) != host or len(logged) != len(host):
                        raise AssertionError(f'rank={rank} wrong CPU placement')
                    if actual['device_bytes'] != total - sum(host.values()) + sum(pool.values()):
                        raise AssertionError(f'rank={rank} wrong GPU storage size')
                    if actual['source_bytes_read'] != sum(len(t['data']) for t in plan.values() if not t['zero']):
                        raise AssertionError(f'rank={rank} wrong source byte count')
                if label == 'parallel_read':
                    verify_reads(log)
            row['status'] = 'PASS'
        except Exception as error:
            row['reason'] = f'{type(error).__name__}: {error}'
        save_report(output, rows, metadata)
    return int(any(r['status'] != 'PASS' for r in rows))


if __name__ == '__main__':
    sys.exit(main())
