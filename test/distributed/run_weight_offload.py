#!/usr/bin/env python3
"""从正式参数解析器及原生推理会话验证 Eager 权重卸载。所有用例使用同一份确定性测试权重。"""

import argparse
import json
from datetime import datetime, timezone
from itertools import zip_longest
import math
from pathlib import Path
import re
import shlex
import sys
import uuid

from run_process_tp import ROOT, capture, save_report
from run_qwen3_prefill import make_model
from run_qwen3_shards import encode, reference, save_fixture
from qwen_moe_reference import fixture as moe_fixture
from generation_alignment import compare_generation_all
from fastllm_pytools.qwen3_process_session import Qwen3ProcessSession
from fastllm_pytools.qwen_moe_process_session import QwenMoeProcessSession
from fastllm_pytools.util import make_normal_parser
from fastllm_pytools.weight_offload import configuration, worker_environment

ENABLE = '--enable-cpu-weight-offload'
PAGE = '--enable-paged-experts'


def routed_fixture(path):
    """第一层使用 token ID 指定专家，保留可区分的专家矩阵和正式路由算子。"""
    cfg, weights = moe_fixture(path, experts=6, topk=1, indexed=True)
    for name, tensor in weights.items():
        if name == 'model.embed_tokens.weight':
            values = [int(row % 6 == col) for row in range(13) for col in range(8)]
        elif name == 'model.layers.0.mlp.gate.weight':
            values = [int(row == col) for row in range(6) for col in range(8)]
        elif name.startswith('model.layers.0.self_attn.o_proj.'):
            values = [0] * math.prod(tensor['shape'])
        else:
            continue
        tensor['data'] = encode(values, 'F16')
    save_fixture(path, cfg, weights, indexed=True)
    return cfg, weights


def expected_expert_file(config, weights):
    """按原始 checkpoint 独立拼出磁盘字节。每行依次为 Down、Gate、Up。"""
    return b''.join(weights[f'model.layers.{layer}.mlp.experts.{expert}.{part}_proj.weight']['data']
                    for layer in range(config['num_hidden_layers'])
                    for expert in range(config['num_experts'])
                    for part in ('down', 'gate', 'up'))


def args_for(model, flags, output, devices):
    args = make_normal_parser('weight-offload').parse_args([
        '--tp-backend', 'process', '--tp', str(len(devices)), *flags])
    args.path = str(model)
    args.cache_dir = str(output / 'cache')
    return args


def infer(build, model, directory, native_args, devices, prompts, moe, *, timeout=180):
    session = QwenMoeProcessSession if moe else Qwen3ProcessSession
    binary = build / ('fastllm_moe_generate' if moe else 'fastllm_tp_generate')
    env = worker_environment(native_args)
    env['FASTLLM_WEIGHT_OFFLOAD_TRACE'] = '1'
    results = []
    with session(binary, build / 'fastllm_tp_worker', model, ','.join(map(str, devices)),
                 directory, environment=env, trace=True, timeout=timeout) as runtime:
        log = directory / 'native.stderr.log'
        for ids in prompts:
            request = dict(token_ids=ids, max_new_tokens=1 if moe else 3, eos_token_ids=[],
                           temperature=0, top_p=1, top_k=0, seed=0)
            start = log.stat().st_size
            report = runtime.generate(request)
            # 夹具没有 tokenizer；每个词表 ID 的文本表示唯一且双向可复原。
            report['text'] = ' '.join(map(str, report['token_ids']))
            with log.open('rb') as trace:
                trace.seek(start)
                events = trace.read().decode()
            (directory / f'output-{len(results):03}.json').write_text(json.dumps(report, ensure_ascii=False))
            results.append((report, events))
    return results


def check_paging(routes, proofs):
    """逐步检查第 0 层的真实路由及每次复制，排除初始化填槽的记录。"""
    for (ids, uploaded, read, evicted), (_, evidence) in zip(routes, proofs):
        def experts(pattern):
            return [int(x) for x in re.findall(pattern, evidence)]
        observed = sorted(experts(r'\[paged-experts\] route layer=0 wave=\d+ expert=(\d+)'))
        expected = sorted(set(ids))
        if observed != expected:
            raise AssertionError(f'expert route {observed} != {expected}')
        for field, pattern, expected in [
                ('h2d', r'\[paged-experts\] h2d layer=0 expert=(\d+)', uploaded),
                ('disk', r'\[paged-experts\] disk layer=0 expert=(\d+)', read),
                ('victim', r'\[paged-experts\] cpu-replace layer=0 old=(\d+)', evicted)]:
            actual = experts(pattern)
            if actual != expected:
                raise AssertionError(f'{field}: {actual} != {expected}\n{evidence}')



def check_dense_ranks(log, mode, config, weights, tp, filtered=False):
    for rank in range(tp):
        host = set(re.findall(rf'rank={rank} mode={mode} event=host name=(\S+)', log))
        reads = set(re.findall(rf'rank={rank} mode={mode} event=use name=(\S+)', log))
        copied = set(re.findall(rf'rank={rank} mode={mode} event=h2d name=(\S+)', log))
        expected = set(reference(config, weights, rank, tp)[0])
        if filtered:
            expected = {n for n in expected if '.mlp.' in n}
        if mode == 'prefetch':
            expected = {n for n in expected if re.search(r'\.layers\.(3|7)\.', n)}
        if host != expected or not expected or reads != expected or copied != (set() if mode == 'uva' else expected):
            raise AssertionError(f'rank={rank} wrong placement or transfer set')


def check_prefetch(log, rank, step, forwards):
    """只跟踪每个卸载层的同名权重，逐次对照首次预取、消费和下一次复制。"""
    # 多个 worker 共用 stderr。同一行可能有多条记录，rank 和事件必须来自同一条。
    record = re.compile(rf'\[weight-(layer|offload)\] rank={rank} ([^[]*)')
    boundary = re.compile(r'(begin|end)=(3|7) slot=(\d+)')
    transfer = re.compile(r'mode=prefetch event=h2d name=model\.layers\.(3|7)\.input_layernorm\.weight '
                          r'bytes=\d+ ptr=(0x[0-9a-fA-F]+)')
    events = []
    line_numbers = []
    addresses = {}
    for number, line in enumerate(log.splitlines(), 1):
        for kind, payload in record.findall(line):
            if kind == 'layer':
                bound = boundary.fullmatch(payload.rstrip())
                if not bound:
                    raise AssertionError(f'rank={rank} malformed layer record at line {number}: {line}')
                layer = int(bound[2])
                if int(bound[3]) != (layer // 4) % step:
                    raise AssertionError(f'rank={rank} wrong slot for layer {layer} at line {number}: {line}')
                events.append((bound[1], layer))
            else:
                if 'event=h2d ' not in payload or '.input_layernorm.weight' not in payload:
                    continue
                copy = transfer.fullmatch(payload.rstrip())
                if not copy:
                    raise AssertionError(f'rank={rank} malformed prefetch at line {number}: {line}')
                layer = int(copy[1])
                addresses.setdefault(layer, set()).add(copy[2])
                events.append(('copy', layer))
            line_numbers.append(number)

    initial = [('copy', 3)] + ([('copy', 7)] if step == 2 else [])
    cycle = [('begin', 3), ('end', 3), ('copy', 7 if step == 1 else 3),
             ('begin', 7), ('end', 7), ('copy', 3 if step == 1 else 7)]
    expected = initial + cycle * forwards
    if forwards < 2:
        raise AssertionError(f'rank={rank} insufficient forwards to check prefetch reuse: {forwards}')
    for index, (actual, wanted) in enumerate(zip_longest(events, expected)):
        if actual == wanted:
            continue
        number = line_numbers[index] if index < len(events) else 'EOF'
        raise AssertionError(f'rank={rank} unexpected prefetch event sequence at line {number}, '
                             f'event {index + 1}: expected={wanted} actual={actual} '
                             f'count={len(events)}/{len(expected)}: {events}')
    if any(len(addresses.get(i, set())) != 1 for i in (3, 7)) or (addresses[3] == addresses[7]) != (step == 1):
        raise AssertionError(f'rank={rank} wrong GPU slot addresses: {addresses}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path, help='已编译的原生 worker 和协调器目录')
    parser.add_argument('--devices', default='0', help='可选 4 张逻辑设备，以同时覆盖 TP4')
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    args = parser.parse_args()
    devices = [int(v) for v in args.devices.split(',')]
    if len(devices) not in (1, 4) or len(set(devices)) != len(devices):
        parser.error('--devices expects one or four distinct logical IDs')
    build = args.build.resolve()
    directory = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                         '_weight_offload_' + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    print(directory, flush=True)
    dense, moe = directory / 'dense', directory / 'moe'
    config, weights = make_model(dense, dict(layers=8, heads=8, kv=4, head_dim=8, hidden=64))
    save_fixture(dense, config, weights, indexed=True)
    moe_config, moe_weights = routed_fixture(moe)
    disk = [ENABLE, PAGE, '--paged-experts-num-resident', '2', '--paged-experts-enable-disk',
            '--paged-experts-host-memory-gb', str(2 * 2 * (7 * 8 * 3 * 2) / 2**30)]
    group = [ENABLE, '--offload-group-size', '4', '--offload-num-in-group', '1']
    cases = []
    for group_devices in ([devices[:1], devices] if len(devices) > 1 else [devices]):
        prefix = f'tp{len(group_devices)}'
        for label, flags in [('baseline', []), ('copy', [ENABLE, '--cpu-offload-gb', '20']),
                             ('uva', [ENABLE, '--cpu-offload-gb', '20', '--offload-backend', 'uva']),
                             ('filtered', [ENABLE, '--cpu-offload-gb', '20', '--cpu-offload-params', 'mlp']),
                             ('group1', group), ('group2', group + ['--offload-prefetch-step', '2'])]:
            cases.append((prefix + '_' + label, group_devices, flags, dense))
    if len(devices) == 4:
        cases += [('ep4_baseline', devices, [], moe),
                  ('ep4_copy', devices, [ENABLE, '--cpu-offload-gb', '20', '--cpu-offload-params', 'experts.2'], moe),
                  ('ep4_uva', devices, [ENABLE, '--cpu-offload-gb', '20', '--cpu-offload-params', 'experts.2',
                                         '--offload-backend', 'uva'], moe),
                  ('ep4_group', devices, [ENABLE, '--offload-group-size', '2'], moe)]
    cases += [('moe_baseline', devices[:1], [], moe),
              ('moe_auto', devices[:1], [ENABLE, PAGE], moe),
              ('moe_all', devices[:1], [ENABLE, PAGE, '--paged-experts-num-resident', '6'], moe),
              ('moe_disk_full', devices[:1], [ENABLE, PAGE, '--paged-experts-num-resident', '2',
                                              '--paged-experts-host-memory-gb', '1', '--paged-experts-enable-disk'], moe),
              ('moe_ram', devices[:1], [ENABLE, PAGE, '--paged-experts-num-resident', '2'], moe),
              ('moe_disk', devices[:1], disk, moe), ('moe_disk_restart', devices[:1], disk, moe),
              ('moe_updated_baseline', devices[:1], [], moe), ('moe_disk_stale', devices[:1], disk, moe)]
    # 每项包含一次正式启动；记录每个请求的原始证据和接受等级。
    metadata = dict(expected_case_count=len(cases), command=shlex.join([sys.executable, *sys.argv]),
                    git=capture(['git', 'rev-parse', 'HEAD']), warmup=0, iterations=1, repeats=1,
                    report_title='CPU 权重卸载 Eager 功能验证', seed=0,
                    gpu=capture(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader']),
                    cuda=capture(['nvcc', '--version']),
                    build_cache=(build / 'CMakeCache.txt').read_text() if (build / 'CMakeCache.txt').exists() else None)
    rows, baselines = [], {}
    for label, used, flags, model in cases:
        is_moe = model == moe
        topology = ['--tp', '1', '--attention-dp', '4', '--ep', '4'] if label.startswith('ep4') else []
        cache_root = directory / 'full' if label == 'moe_disk_full' else directory
        cfg = args_for(model, flags + topology, cache_root, used)
        # 第一个请求只命中 B。第二个保留 B、换入 C。第三个请求的 A/B/C 分两轮。
        if is_moe:
            ids = [[1], [1, 2], [0, 1, 2], [4], [4]]
        else:
            ids = [[1, 2, 3], [2, 3, 4, 5]]
        row = dict(case=label, backend='CUDA Eager', status='FAIL', reason='', flags=flags)
        rows.append(row)
        try:
            if label == 'moe_updated_baseline':
                # 仅替换本轮合成模型中的一个专家，重新建立同拓扑的全显存对照。
                tensor = moe_weights['model.layers.0.mlp.experts.2.down_proj.weight']
                tensor['data'] = encode([0.5] * math.prod(tensor['shape']), 'F16')
                save_fixture(moe, moe_config, moe_weights, indexed=True)
            proofs = infer(build, model, directory / label, cfg, used, ids, is_moe)
            key = (model, tuple(used))
            if not flags:
                baselines[key] = [report for report, _ in proofs]
            results = [compare_generation_all(report, ref)
                       for (report, _), ref in zip(proofs, baselines[key])]
            row['requests'] = results
            if len(results) != len(ids) or any(r['status'] != 'PASS' for r in results):
                raise AssertionError('per-request generation mismatch')
            if flags and not is_moe:
                mode = configuration(cfg)['mode']
                log = (directory / label / 'native.stderr.log').read_text()
                check_dense_ranks(log, mode, config, weights, len(used), label.endswith('filtered'))
                if mode == 'prefetch':
                    # 每个请求首 token 由 Prefill 产生，之后每个 token 对应一轮 Decode。
                    forwards = sum(len(report['token_ids']) for report, _ in proofs)
                    for rank in range(len(used)):
                        check_prefetch(log, rank, configuration(cfg)['step'], forwards)
            if flags and label.startswith('ep4'):
                mode = configuration(cfg)['mode']
                log = (directory / label / 'native.stderr.log').read_text()
                for rank in range(4):
                    actual = set(re.findall(rf'rank={rank} mode={mode} event=host name=(\S+)', log))
                    used_names = set(re.findall(rf'rank={rank} mode={mode} event=use name=(\S+)', log))
                    if mode == 'prefetch':
                        if not actual or any('.layers.1.' not in n for n in actual):
                            raise AssertionError(f'rank={rank} incorrect layer set')
                        expected_ids = set(range(rank, moe_config['num_experts'], 4))
                        actual_ids = {int(n.split('.experts.')[1].split('.')[0]) for n in actual if '.experts.' in n}
                        if expected_ids != actual_ids or 'model.layers.1.input_layernorm.weight' not in actual:
                            raise AssertionError(f'rank={rank} incorrect expert ownership or missing attention')
                    else:
                        expected = {f'model.layers.{layer}.mlp.experts.2.{part}_proj.weight'
                                    for layer in range(2) for part in ('gateup', 'down')} if rank == 2 else set()
                        if actual != expected:
                            raise AssertionError(f'rank={rank} filter returned {actual} instead of {expected}')
                    if not used_names.issubset(actual) or (actual and not used_names):
                        raise AssertionError(f'rank={rank} wrong expert execution path')
            if label in ('moe_auto', 'moe_all'):
                check_paging([(tokens, [], [], []) for tokens in ids], proofs)
            if label in ('moe_ram', 'moe_disk_full'):
                check_paging([(ids[0], [], [], []), (ids[1], [2], [], []),
                              (ids[2], [0], [], []), (ids[3], [4], [], []),
                              (ids[4], [], [], [])], proofs)
            if label in ('moe_disk', 'moe_disk_restart', 'moe_disk_stale'):
                # CPU 初始 C,D。换入 C 后 D 更冷；A 双未命中淘汰 D，再换 E 淘汰 C。
                check_paging([(ids[0], [], [], []), (ids[1], [2], [], []),
                              (ids[2], [0], [0], [3]), (ids[3], [4], [4], [2]),
                              (ids[4], [], [], [])], proofs)
                expected = int(label.endswith('restart'))
                from fastllm_pytools.weight_offload import expert_cache_file
                cache_path = Path(expert_cache_file(cfg, model, 'process-fp16-v1'))
                if cache_path.read_bytes() != expected_expert_file(moe_config, moe_weights):
                    raise AssertionError('persistent expert bytes differ from the source checkpoint')
                log = (directory / label / 'native.stderr.log').read_text()
                if expected and re.search(r'\[weight-read\].*name=\S*\.experts\.', log):
                    raise AssertionError('cache restore reread source expert payload')
                if f'[paged-experts] initialize restored={expected}' not in log:
                    raise AssertionError('wrong persistent cache generation')
            row['status'] = 'PASS'
        except Exception as error:
            row['reason'] = f'{type(error).__name__}: {error}'
        save_report(directory, rows, metadata)
    return int(any(row['status'] != 'PASS' for row in rows))


if __name__ == '__main__':
    sys.exit(main())
