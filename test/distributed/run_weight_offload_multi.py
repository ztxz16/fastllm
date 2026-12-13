#!/usr/bin/env python3
"""四卡 Eager 卸载验收。每种拓扑独立建立全显存基线，只对逻辑卡 0 施压。"""

import argparse
import ctypes as ct
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import traceback
import uuid

import numpy as np

from fastllm_pytools.qwen_moe_process_session import QwenMoeProcessSession
from fastllm_pytools.util import make_normal_llm_model, make_normal_parser
from fastllm_pytools.weight_offload import worker_environment
from generation_alignment import compare_generation_all, compare_generation_top5
from qwen_moe_reference import fixture as moe_fixture, weights_for_rank
from run_process_tp import ROOT, capture, save_report
from run_qwen3_device_weights import fp16_reference
from run_qwen3_prefill import make_model
from run_qwen3_shards import reference
from run_weight_offload import ENABLE, args_for
from run_weight_offload_capacity import (
    MIB, TARGET, check_module, check_pool, check_storage, cuda_call, flags_for, model_config,
    pressure, rank_records, rank_sizes, require, write_model)
from run_weight_offload_paging import digest, large_fixture

# 每组元组为独立原生会话数和每会话的 worker 数。EP4 的四个 Attention 副本共用一组专家。
TOPOLOGIES = {'dp4': (4, 1), 'dp2tp2': (2, 2), 'ep4': (1, 4)}
CASES = {
    'placement': [('baseline', 0, False), ('budget', 0, False), ('copy', 0, False),
                  ('uva', 0, False), ('prefetch', 1, False), ('prefetch', 2, False)],
    'module': [('baseline', 0, False), ('copy', 0, False), ('uva', 0, False),
               ('copy', 0, True), ('uva', 0, True)],
    'pool': [('baseline', 0, False), ('prefetch', 2, False), ('prefetch', 1, False),
             ('prefetch', 2, True), ('prefetch', 1, True)]}
EP_TARGET = 'model.layers.0.mlp.experts.0.gateup_proj.weight'
TARGET_FREE = {'module': 576 * MIB, 'pool': 1056 * MIB}
REF_DIR = 'FASTLLM_WEIGHT_OFFLOAD_REFERENCE_DIR'


def matrix(topologies, families):
    for topology in topologies:
        for family in families:
            group = []
            for variant, step, tight in CASES[family]:
                name = f'{topology}_{family}_{variant}{step or ""}_{"tight" if tight else "idle"}'
                group.append(dict(case=name, topology=topology, family=family, variant=variant,
                                  mode='copy' if variant == 'budget' else variant, step=step, constrained=tight,
                                  expect_oom=tight and (variant == 'copy' or step == 2),
                                  backend='CUDA Eager', status='FAIL', reason=''))
            yield group


def small_reference(model, ep, world):
    """/**
     * 独立从源张量生成每个 rank 的 FP16 目标字节。普通 DP 的副本共用只读参考。
     * @param model 小模型目录，另存与 C++ 点名顺序一致的参考文件。
     * @param ep 是否按专家编号取模分配本地专家并复制公共权重。
     * @param world 单个原生会话的 rank 数。
     * @return 模型配置、各 rank 张量字节数和独立摘要。
     */"""
    if ep:
        cfg, tensors = moe_fixture(model, experts=12, topk=2, bias=False, indexed=True)
    else:
        cfg, tensors = make_model(model, dict(layers=2, heads=8, kv=4, head_dim=8, hidden=64))
    sizes, hashes = [], []
    for rank in range(world):
        if ep:
            local = weights_for_rank(cfg, tensors, rank, world)
            data = {k: np.asarray(v['values'], dtype='<f2').tobytes() for k, v in local.items()}
        else:
            local = reference(cfg, tensors, rank, world)[0]
            data = {k: fp16_reference(v) for k, v in local.items()}
        with (model / f'rank-{rank}.bin').open('xb') as stream:
            for name in sorted(data):
                stream.write(data[name])
        sizes.append({k: len(v) for k, v in data.items()})
        hashes.append({k: digest([(v, len(v))]) for k, v in data.items()})
    return cfg, sizes, hashes


def ep_sizes(model, rank):
    """/** 仅读取大模型文件头，按全局专家编号与源矩阵形状计算本地融合张量大小。 */"""
    with (model / 'model.safetensors').open('rb') as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), 'little')))
    sizes = {}
    for name, spec in header.items():
        if name == '__metadata__':
            continue
        owner = re.search(r'\.experts\.(\d+)\.', name)
        if owner and int(owner[1]) % 4 != rank:
            continue
        key = re.sub(r'self_attn\.[qkv]_proj\.', 'self_attn.mergeqkv.', name)
        key = re.sub(r'\.(gate|up)_proj\.', '.gateup_proj.', key)
        sizes[key] = sizes.get(key, 0) + 2 * math.prod(spec['shape'])
    return sizes


def prepare(model, topology, family):
    ep = topology == 'ep4'
    world = TOPOLOGIES[topology][1]
    hashes = tokenizer = None
    if family == 'placement':
        cfg, sizes, hashes = small_reference(model, ep, world)
    elif ep:
        cfg, _ = large_fixture(model, m=49152 if family == 'module' else 24576,
                               h=4096, layers=1 if family == 'module' else 2)
        sizes = [ep_sizes(model, rank) for rank in range(world)]
    else:
        cfg = model_config(world, family)
        if family == 'pool':
            cfg['intermediate_size'] = 24576 * world
        write_model(model, cfg)
        sizes = [rank_sizes(cfg, world) for _ in range(world)]

    if not ep:
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        vocab = {f'w{i}': i for i in range(cfg['vocab_size'])}
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token='w0')),
                                            unk_token='w0')
        tokenizer.save_pretrained(model)
    return cfg, sizes, hashes, tokenizer


def options(row, sizes):
    mode, ep = row['mode'], row['topology'] == 'ep4'
    if mode in ('baseline', 'prefetch'):
        return flags_for(mode, row['step'])
    if row['variant'] == 'budget':
        return [ENABLE, '--cpu-offload-gb', '20']
    if row['family'] == 'placement':
        # 第一块融合权重耗尽最小分片预算；第二层同名参数不得继续卸载。
        budget = sizes[0][EP_TARGET] if ep else min(s[TARGET] for s in sizes)
        param = 'experts.0.gateup_proj' if ep else 'mlp.gateup_proj'
    else:
        budget, param = 1 << 30, EP_TARGET if ep else TARGET
    return [ENABLE, '--cpu-offload-gb', str(budget / (1 << 30)), '--cpu-offload-params', param,
            '--offload-backend', mode]


def request(ep, i):
    data = dict(token_ids=[i] if ep else [1, i + 2], max_new_tokens=1 if ep else 3,
                temperature=0, top_k=0, top_p=1, seed=0, eos_token_ids=[])
    if not ep:
        data['trace_top5'] = True
    return data


def run_session(build, model, folder, row, tokenizer, outputs):
    """/**
     * 通过正式 DP 工厂或 Attention DP/EP 会话串行发单，保留每个请求的完整返回值。
     * @param build 服务器构建目录。
     * @param model 本组共享的只读模型。
     * @param folder 独立用例目录。
     * @param row 记录实际命令、worker 及该组路由。
     * @param tokenizer 普通 DP 的固定词表。EP 使用可逆的十进制 ID 文本。
     * @param outputs 按发单顺序追加结果，异常时保留此前已完成的请求。
     * @return 无。会话启动、生成或退出异常由上层按预期阶段核验。
     */"""
    dp, world = TOPOLOGIES[row['topology']]
    ep = row['topology'] == 'ep4'
    worker = build / 'fastllm_tp_worker'
    if ep:
        flags = [*row['flags'], '--tp', '1', '--attention-dp', '4', '--ep', '4']
        opts = args_for(model, flags, folder, [0, 1, 2, 3])
        runtime = QwenMoeProcessSession(build / 'fastllm_moe_generate', worker, model, '0,1,2,3',
                                        folder / 'session', environment=worker_environment(opts),
                                        trace=True, timeout=360, routing='load')
    else:
        flags = [str(model), '--dp', str(dp), '--tp', str(world), '--tp-backend', 'process',
                 '--dp-routing', 'round_robin', '--tp-binary', str(build / 'fastllm_tp_generate'),
                 '--tp-worker', str(worker), '--tp-output', str(folder), '--tp-timeout', '360',
                 '--tokens', '256', *row['flags']]
        opts = make_normal_parser(row['case']).parse_args(flags)
        runtime = make_normal_llm_model(opts)

    with runtime as pool:
        workers = row['workers'] = pool.ready['workers']
        layout = sorted((w.get('dp_rank', 0), w['rank'], w['device']) for w in workers)
        expected = [(i, r, i * world + r) for i in range(dp) for r in range(world)]
        require(layout == expected and len({w['pid'] for w in workers}) == 4, f'worker layout {layout}')
        for i, data in enumerate(row['inputs']):
            report = pool.generate(dict(data))
            outputs.append(report)
            report['text'] = (' '.join(map(str, report['token_ids'])) if ep else
                              tokenizer.decode(report['token_ids'], clean_up_tokenization_spaces=False))
            (folder / f'output-{i}.json').write_text(json.dumps(report, ensure_ascii=False))
            require(report['dp_rank'] == i and report['status'] == 'PASS', f'bad request {i} on {report["dp_rank"]}')


def verify_generation(row, outputs, baseline):
    require(len(outputs) == len(row['inputs']), 'incomplete generation')
    if row['mode'] == 'baseline':
        baseline = outputs
    require(baseline is not None and len(baseline) == len(outputs), 'no successful matching baseline')
    compare = compare_generation_all if row['topology'] == 'ep4' else compare_generation_top5
    row['requests'] = []
    for i, (actual, expected) in enumerate(zip(outputs, baseline)):
        require(actual['dp_rank'] == expected['dp_rank'] == i, 'wrong replica')
        row['requests'].append(dict(dp_rank=i, **compare(actual, expected)))
    require(all(r['status'] == 'PASS' for r in row['requests']), 'generation mismatch')


def verify_oom(row, error, outputs, log, ready):
    """/**
     * 要求逻辑卡 0 在指定分配点真实失败。超时、单纯断连、晚于目标阶段的失败均不接受。
     * @param row 当前用例及故障阶段记录。
     * @param error 公开入口捕获的执行异常。
     * @param outputs 失败前不得产生生成结果。
     * @param log 目标副本完整原生日志。
     * @param ready 是否完成原生权重加载。
     * @return 无。缺少明确的 worker OOM 行时抛出异常。
     */"""
    copy = row['mode'] == 'copy'
    target = EP_TARGET if row['topology'] == 'ep4' else TARGET
    expected = (f'copy GPU allocation: {target}: out of memory' if copy
                else 'prefetch GPU slots: out of memory for step=2')
    require(error is not None and not outputs and ready == copy, f'unexpected failure phase ready={ready}')
    require(not isinstance(error, TimeoutError) and 'timeout' not in str(error).lower(), repr(error))
    found = re.search(r'fastllm_tp_worker: rank=0 pid=(\d+) .*?phase=execute .*?' + re.escape(expected), log)
    require(found and not re.search(r'(?i)timed? out|timeout exceeded', log), f'expected {expected}, got {error}')
    row.update(fault_pid=int(found[1]), failure_phase='module' if copy else 'pool', observed_error=found[0])


def verify_rank(row, rank, sizes, log, hashes, baseline):
    """/**
     * 独立核对一个本地分片的内容、卸载位置和实际执行事件。
     * @param row 当前用例，只有故障组的 rank 0 接受指定 OOM。
     * @param rank 原生会话内的本地编号。
     * @param sizes 本地张量名到 FP16 字节数的映射。
     * @param log 该会话原生记录，可能包含多个 rank。
     * @param hashes 小模型按独立参考生成的摘要。大模型为 None。
     * @param baseline 同副本同分片的全显存摘要，基线自身为 None。
     * @return 逐张量摘要和容量记录。建池失败时尚未完成加载，无权重摘要。
     */"""
    records = rank_records(log, rank)
    ep = row['topology'] == 'ep4'
    mode, oom = row['mode'], row['expect_oom']
    target = EP_TARGET if ep else TARGET
    if mode == 'baseline':
        cpu = set()
    elif mode == 'prefetch':
        cpu = {k for k in sizes if k.startswith('model.layers.')}
    elif row['variant'] == 'budget':
        cpu = set(sizes)
    else:
        cpu = {target}.intersection(sizes)

    hosts = []
    for kind, item in records:
        if kind in ('offload', 'capacity'):
            require(item['mode'] == mode, f'unexpected backend {item}')
        if kind != 'offload':
            continue
        name = item['name']
        require(name in cpu and int(item['bytes']) == sizes[name] and int(item['ptr'], 16) > 0,
                f'wrong transfer {item}')
        if item['event'] == 'host':
            hosts.append(name)
    require(sorted(hosts) == sorted(cpu), f'wrong CPU tensors {hosts} vs {cpu}')
    info = dict(rank=rank, cpu=sorted(cpu), cpu_bytes=sum(sizes[k] for k in cpu), tensors=len(sizes))
    if not (oom and mode == 'prefetch'):
        actual = check_storage(records, sizes, mode, cpu=cpu)
        if hashes is not None:
            marker = re.findall(rf'\[weight-compare\] rank={rank} bytes=(\d+) tensors=(\d+)', log)
            require(marker == [(str(sum(sizes.values())), str(len(sizes)))] and actual == hashes,
                    f'rank {rank} reference mismatch, byte comparison {marker}')
            info['compared_bytes'] = sum(sizes.values())
        if mode != 'baseline':
            require(actual == baseline, f'rank {rank} differs from GPU baseline')
        info['hashes'] = actual

    forwards = 4 if ep else 3
    if mode == 'prefetch':
        info['free'] = [check_pool(records, sizes, row['step'], oom, forwards=forwards,
                                   attention_rank=rank if ep else None)]
    elif not cpu:
        require(all(k == 'check' for k, _ in records), 'unexpected local offload')
    else:
        require(all(k in ('offload', 'check', 'capacity', 'allocation') and
                    (k == 'check' or item.get('name') in cpu) for k, item in records), 'foreign module events')
        for name in sorted(cpu):
            local = [(k, item) for k, item in records if k != 'check' and item['name'] == name]
            count = 1 if ep and '.experts.' not in name else forwards
            samples = check_module(local, mode, sizes[name], oom, target=name, forwards=count)
            if name == target:
                info['free'] = samples
    return info


def inspect_sessions(folder, row, error, outputs, sizes, hashes, baseline):
    dp, world = TOPOLOGIES[row['topology']]
    ep = row['topology'] == 'ep4'
    oom = row['expect_oom']
    if not oom and error is not None:
        raise error
    logs = list(folder.rglob('native.stderr.log'))
    pids = {w['pid'] for w in row.get('workers', [])}
    for path in folder.rglob('ready.json'):
        pids.update(w['pid'] for w in json.loads(path.read_text()).get('workers', []))
    if not oom:
        require(len(logs) == dp, f'wrong session count {len(logs)}')
        if not ep:
            close, = folder.rglob('replicas.shutdown.json')
            require(json.loads(close.read_text())['status'] == 'PASS', 'DP shutdown failed')

    details, digests = [], {}
    for replica in range(1 if oom else dp):
        path, = [f for f in logs if ep or f'replica-{replica}' in f.parts]
        log = path.read_text(errors='replace')
        if oom:
            verify_oom(row, error, outputs, log, (path.parent / 'ready.json').is_file())
            pids.add(row['fault_pid'])
        else:
            shutdown = json.loads((path.parent / 'shutdown.json').read_text())
            require(shutdown['shutdown_complete'] is True, 'incomplete session shutdown')

        for rank in range(1 if oom else world):
            key = (replica, rank)
            try:
                info = verify_rank(row, rank, sizes[rank], log, hashes[rank] if hashes else None,
                                   baseline['digests'][key] if baseline else None)
            except Exception as exc:
                raise AssertionError(f'replica={replica} rank={rank} {exc}') from exc
            info['replica'] = replica
            if ep and not oom:
                slot = sum(v for k, v in sizes[rank].items() if k.startswith('model.layers.0.'))
                expected = sum(sizes[rank].values()) - info['cpu_bytes'] + row['step'] * slot
                info['device_bytes'] = row['workers'][rank]['weight_device_bytes']
                require(info['device_bytes'] == expected, f'EP rank {rank} expected {expected} device bytes')
            details.append(info)
            if 'hashes' in info:
                digests[key] = info['hashes']
            if key == (0, 0) and info.get('free'):
                samples = info['free']
                row['free_bytes'] = samples[0]
                if row['constrained']:
                    limit = (2 * sum(v for k, v in sizes[0].items() if k.startswith('model.layers.0.'))
                             if row['step'] else sizes[0][EP_TARGET if ep else TARGET])
                    require(abs(samples[0] - row['target_free_bytes']) <= 64 * MIB and max(samples) < limit,
                            f'missed pressure boundary {samples} limit={limit}')

    (folder / 'weights.json').write_text(json.dumps(details, indent=2))
    row['cpu_bytes'] = [d['cpu_bytes'] for d in details]
    row['workers_reaped'] = bool(pids) and all(not Path(f'/proc/{pid}').exists() for pid in pids)
    require(row['workers_reaped'], f'worker still present or missing PID evidence {pids}')
    if hashes:
        row.update(compared_bytes=sum(d['compared_bytes'] for d in details),
                   max_abs_error=0.0, mean_abs_error=0.0, failed_elements=0)
    if not oom:
        verify_generation(row, outputs, baseline['outputs'] if baseline else None)
    return dict(outputs=outputs, digests=digests)


def run_group(cuda, build, output, group, rows, metadata):
    topology, family = group[0]['topology'], group[0]['family']
    model = output / f'{topology}_{family}'
    cfg, sizes, hashes, tokenizer = prepare(model, topology, family)
    metadata['models'][model.name] = cfg
    (model / 'expected.json').write_text(json.dumps(dict(sizes=sizes, hashes=hashes), indent=2))
    os.environ['FASTLLM_WEIGHT_OFFLOAD_CHECK_WEIGHTS'] = ','.join(sorted(set().union(*sizes)))
    if hashes:
        os.environ[REF_DIR] = str(model)
    else:
        os.environ.pop(REF_DIR, None)
    baseline, overheads = None, {}
    for row in group:
        rows.append(row)
        print(row['case'], 'START', flush=True)
        folder = output / row['case']
        folder.mkdir()
        key = (row['mode'], row['step'])
        count = 4 if topology == 'ep4' else TOPOLOGIES[topology][0]
        try:
            row.update(model=model.name, flags=options(row, sizes),
                       inputs=[request(topology == 'ep4', i) for i in range(count)])
            if row['constrained']:
                require(key in overheads, 'no successful idle calibration')
                row['target_free_bytes'] = TARGET_FREE[family]
            if row['mode'] != 'baseline':
                require(baseline is not None, 'no successful matching baseline')
            (folder / 'case.json').write_text(json.dumps(row, indent=2))
            with pressure(cuda, row, overheads[key] if row['constrained'] else None):
                outputs, error = [], None
                try:
                    run_session(build, model, folder, row, tokenizer, outputs)
                except Exception as exc:
                    error = exc
                    (folder / 'exception.txt').write_text(traceback.format_exc())
                result = inspect_sessions(folder, row, error, outputs, sizes, hashes, baseline)
            if row['mode'] == 'baseline':
                baseline = result
            elif family != 'placement' and not row['constrained']:
                overheads[key] = row['idle_bytes'] - row['free_bytes']
            row['status'] = 'PASS'
        except Exception as exc:
            row.update(reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        print(row['case'], row['status'], row['reason'][:350], flush=True)
        save_report(output, rows, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--topology', choices=list(TOPOLOGIES), action='append')
    parser.add_argument('--family', choices=list(CASES), action='append')
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    args = parser.parse_args()
    groups = list(matrix(dict.fromkeys(args.topology or TOPOLOGIES), dict.fromkeys(args.family or CASES)))
    build = args.build.resolve()
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                      '_offload_multi_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    print(output, flush=True)
    metadata = dict(expected_case_count=sum(map(len, groups)), command=shlex.join([sys.executable, *sys.argv]),
                    git=capture(['git', 'rev-parse', 'HEAD']), warmup=0, iterations=1, repeats=1,
                    report_title='四卡 DP、DP/TP 和 Attention DP/EP 权重卸载',
                    report_description='逐分片核对权重。仅限制 GPU 0，负例要求分配点和回收证据。',
                    numpy=np.__version__, models={}, target_free_bytes=TARGET_FREE,
                    gpu=capture(['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total', '--format=csv']),
                    cuda=capture(['nvcc', '--version']), execution_complete=False)
    rows = []
    try:
        cache = (build / 'CMakeCache.txt').read_text()
        metadata['arch'] = re.search(r'^CUDA_ARCH:[^=]+=(.+)$', cache, re.M)[1]
        os.environ['FASTLLM_WEIGHT_OFFLOAD_TRACE'] = '1'
        cuda = ct.CDLL(str(Path(os.environ['CUDA_HOME']) / 'lib64/libcudart.so'))
        cuda_call(cuda.cudaSetDevice, 0)
        cuda_call(cuda.cudaFree, None)
        for group in groups:
            run_group(cuda, build, output, group, rows, metadata)
        metadata['execution_complete'] = True
    except Exception:
        metadata['exception'] = traceback.format_exc()
        print(metadata['exception'], file=sys.stderr)
    status = save_report(output, rows, metadata)
    print(f'{status} {sum(r["status"] == "PASS" for r in rows)}/{metadata["expected_case_count"]}', flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
