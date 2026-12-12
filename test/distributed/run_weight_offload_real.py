#!/usr/bin/env python3
"""在真实 Qwen3-4B 分片上验收单卡和 TP4 进程 Eager 权重卸载。"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
import traceback
import uuid

from run_process_tp import ROOT, capture, save_report
from run_weight_offload import ENABLE, args_for
from run_weight_offload_capacity import MIB, check_storage, rank_records, rank_sizes, require
from fastllm_pytools.qwen3_process_session import Qwen3ProcessSession
from fastllm_pytools.weight_offload import worker_environment
from generation_alignment import compare_generation_top5

REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'
PROMPTS = ('The capital of France is', '请写出从一到十的中文数字：')
BUDGET = 256 * MIB
FILTER = 'mlp.gateup_proj.weight'
GROUP = [ENABLE, '--offload-group-size', '4']
COPY = [ENABLE, '--cpu-offload-gb', '0.25', '--cpu-offload-params', FILTER]
# 名称、正式入口参数、预期后端、读取线程数、每组选层数、预取步长。
CASES = [
    ('baseline', [], 'baseline', 1, 0, 0),
    ('copy_default_serial', COPY, 'copy', 1, 0, 0),
    ('copy_parallel', COPY + ['--offload-backend', 'copy'], 'copy', 4, 0, 0),
    ('uva', COPY + ['--offload-backend', 'uva'], 'uva', 4, 0, 0),
    ('group_default', GROUP, 'prefetch', 4, 1, 1),
    ('group_step1', GROUP + ['--offload-num-in-group', '1', '--offload-prefetch-step', '1'], 'prefetch', 4, 1, 1),
    ('group_step2', GROUP + ['--offload-num-in-group', '1', '--offload-prefetch-step', '2'], 'prefetch', 4, 1, 2),
    ('group_last2', GROUP + ['--offload-num-in-group', '2', '--offload-prefetch-step', '2'], 'prefetch', 4, 2, 2),
    ('group_all', GROUP + ['--offload-num-in-group', '4'], 'prefetch', 4, 4, 1),
]


def inspect_model(path, meta):
    """/** 锁定模型版本和形状，逐文件核对下载时使用的 SHA-256 或 Git 对象摘要。 */"""
    expected = {
        'config.json': 'e49eccdc32f36da9c09cfa0e737084f9e0105e5e',
        'model.safetensors.index.json': '95c0a0059df040d75dc6c396b174382cf61d2f91',
        'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
        'model-00001-of-00003.safetensors': '328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223',
        'model-00002-of-00003.safetensors': '6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5',
        'model-00003-of-00003.safetensors': 'e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1',
    }
    require((path / 'REVISION').read_text().strip() == REVISION, 'unexpected model revision')
    for name, value in expected.items():
        file = path / name
        sha = hashlib.sha256() if len(value) == 64 else hashlib.sha1(f'blob {file.stat().st_size}\0'.encode())
        with file.open('rb') as handle:
            for block in iter(lambda: handle.read(8 * MIB), b''):
                sha.update(block)
        require(sha.hexdigest() == value, f'checksum mismatch {file}')
    cfg = json.loads((path / 'config.json').read_text())
    shards = sorted(set(json.loads((path / 'model.safetensors.index.json').read_text())['weight_map'].values()))
    require(len(shards) == 3 and cfg['num_hidden_layers'] == 36 and cfg['tie_word_embeddings'], 'model layout')
    meta.update(model=str(path), revision=REVISION, checksums=expected, shards=shards, config=cfg)
    return cfg


def expected_placement(sizes, mode, count):
    if mode == 'baseline':
        return set(), []
    if mode == 'prefetch':
        layers = [i for i in range(36) if i % 4 >= 4 - count]
        return {name for name in sizes if name.startswith('model.layers.') and int(name.split('.')[2]) in layers}, layers

    selected, total = set(), 0
    for i in range(36):
        name = f'model.layers.{i}.{FILTER}'
        selected.add(name)
        total += sizes[name]
        if total >= BUDGET:
            break
    require(total >= BUDGET and len(selected) < 36, 'budget boundary missing')
    return selected, []


def check_readers(log, rank, readers, shards, overlap_required):
    """/** 保存不同线程实际访问不同分片的重叠区间，串行基线只允许一个读取线程。 */"""
    pattern = rf'\[weight-read\] rank={rank} thread=(\d+) start_ns=(\d+) end_ns=(\d+) file=(\S+) name=(\S+)'
    reads = [dict(thread=t, begin=int(a), end=int(b), file=Path(f).name, name=n)
             for t, a, b, f, n in re.findall(pattern, log)]
    require({r['file'] for r in reads} == set(shards), 'missing shard reads')
    require(all(r['end'] >= r['begin'] for r in reads), 'invalid read interval')
    threads = len({r['thread'] for r in reads})
    require(1 <= threads <= readers and (not overlap_required or threads == readers), f'readers {threads} != {readers}')
    if not overlap_required:
        return dict(threads=threads, reads=len(reads))
    ordered = sorted(reads, key=lambda x: x['begin'])
    for i, left in enumerate(ordered):
        for right in ordered[i+1:]:
            if right['begin'] >= left['end']:
                break
            if (right['thread'] != left['thread'] and right['file'] != left['file']
                    and right['begin'] < right['end']):
                return dict(threads=threads, reads=len(reads), overlap=[left, right])
    raise AssertionError('no overlapping reads across shards')


def check_direct(records, cpu, sizes, mode, forwards):
    """/** 逐参数检查 copy 的分配、复制和读取顺序，UVA 须从映射地址直读且没有副本。 */"""
    events, ptrs = defaultdict(list), defaultdict(list)
    for kind, item in records:
        if kind == 'check':
            continue
        require(kind in ('offload', 'allocation', 'capacity'), f'unexpected {kind} {item}')
        name = item['name']
        require(name in cpu and int(item['bytes']) == sizes[name], f'unexpected weight {item}')
        if kind == 'allocation':
            require(item['result'] == '0', f'copy failed {item}')
            events[name].append('alloc')
        elif kind == 'capacity':
            events[name].append('capacity')
        else:
            event = item['event']
            events[name].append(event)
            if event != 'host':
                ptrs[name].append(item['ptr'])
    require(events.keys() == cpu, 'unexpected CPU weight set')
    for name in cpu:
        if mode == 'uva':
            wanted = ['mapped', 'host'] + ['capacity', 'use'] * forwards
            require(len(set(ptrs[name])) == 1, f'mapping changed for {name}')
        else:
            wanted = ['host'] + ['capacity', 'alloc', 'h2d', 'use'] * forwards
            require(ptrs[name][::2] == ptrs[name][1::2], f'copy pointer mismatch for {name}')
        require(events[name] == wanted, f'{name} unexpected {mode} events {events[name]}')


def check_group(records, cpu, sizes, layers, step, forwards):
    """/**
     * 独立按卸载层序号推导每个槽的读写序列，包括层数不能整除步长的跨轮情况。
     * @param records 本 rank 的初始化与生成事件。
     * @param cpu 预期卸载权重全集。
     * @param sizes 每个融合张量的 FP16 字节数。
     * @param layers 升序卸载层号。
     * @param step 预取槽数。
     * @param forwards 所有请求的实际前向次数。
     * @return 无，地址、顺序或槽容量不符时抛出异常。
     */"""
    layouts = {name.split('.', 3)[3]: sizes[name] for name in cpu if name.startswith(f'model.layers.{layers[0]}.')}
    slot_bytes = sum(layouts.values())
    pools = [int(item['bytes']) for kind, item in records if kind == 'pool']
    require(pools == [step * slot_bytes], f'wrong pool bytes {pools}')
    slots = {layer: i % step for i, layer in enumerate(layers)}
    expected = [('h2d', layer) for layer in layers[:step]]
    cycle = []
    for i, layer in enumerate(layers):
        upcoming = layers[i + step] if i + step < len(layers) else layers[i % step]
        cycle.extend([('begin', layer), ('use', layer), ('end', layer), ('h2d', upcoming)])
    expected.extend(cycle * forwards)

    addresses = {}
    events = {key: [] for key in layouts}
    for kind, item in records:
        if kind == 'layer':
            action = 'begin' if 'begin' in item else 'end'
            layer = int(item[action])
            require(int(item['slot']) == slots[layer], f'wrong slot {item}')
            for series in events.values():
                series.append((action, layer))
        elif kind == 'offload' and item['event'] != 'host':
            name = item['name']
            require(name in cpu and int(item['bytes']) == sizes[name], f'unexpected transfer {item}')
            _, _, number, layout = name.split('.', 3)
            layer = int(number)
            ptr = item['ptr']
            require(addresses.setdefault((layout, slots[layer]), ptr) == ptr, f'changed slot address {item}')
            events[layout].append((item['event'], layer))
        elif kind == 'allocation':
            raise AssertionError(f'unexpected copy allocation {item}')

    for layout, actual in events.items():
        if actual != expected:
            idx = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b), min(len(actual), len(expected)))
            raise AssertionError(f'{layout} event {idx} expected {expected[idx:idx+2]}, actual {actual[idx:idx+2]}')
    require(len(set(addresses.values())) == step * len(layouts), 'overlapping buffer addresses')


def verify_rank(log, rank, row, sizes, shards, reference, forwards):
    mode, step = row['mode'], row['step']
    cpu, layers = expected_placement(sizes, mode, row['count'])
    records = rank_records(log, rank)
    hosts = Counter()
    for kind, item in records:
        if kind in ('offload', 'capacity'):
            require(item['mode'] == mode, f'unexpected backend {item}')
        if kind == 'offload':
            require(int(item['ptr'], 16) > 0, f'null pointer {item}')
            if item['event'] == 'host':
                hosts[item['name']] += 1
                require(int(item['bytes']) == sizes[item['name']], f'wrong host size {item}')
    require(hosts == Counter(cpu), f'wrong host set, missing={list(cpu - hosts.keys())[:3]} extra={list(hosts.keys() - cpu)[:3]}')
    digests = check_storage(records, sizes, mode, cpu=cpu)
    if mode != 'baseline':
        require(digests == reference[rank], 'weight digest differs from GPU baseline')

    if mode == 'prefetch':
        check_group(records, cpu, sizes, layers, step, forwards)
    else:
        check_direct(records, cpu, sizes, mode, forwards)
    reads = check_readers(log, rank, row['readers'], shards, row['case'] == 'tp1_copy_parallel')
    row['ranks'].append(dict(rank=rank, cpu=sorted(cpu), cpu_bytes=sum(sizes[n] for n in cpu),
                             gpu_weight_bytes=sum(sizes[n] for n in sizes if n not in cpu), loading=reads,
                             h2d_bytes=sum(int(v['bytes']) for k, v in records if k == 'offload' and v['event'] == 'h2d')))
    return digests


def run_case(build, model, folder, devices, tokenizer, requests, row, meta, baseline):
    flags = row['flags'] + ['--threads', str(row['readers'])]
    env = worker_environment(args_for(model, flags, folder, devices))
    sizes = rank_sizes(meta['config'], len(devices))
    env.update(FASTLLM_WEIGHT_OFFLOAD_TRACE='1', FASTLLM_WEIGHT_OFFLOAD_CHECK_WEIGHTS=','.join(sizes))
    row['environment'] = {key: env.get(key) for key in ('FASTLLM_WORKER_WEIGHT_OFFLOAD', 'FASTLLM_WEIGHT_OFFLOAD_TRACE',
                                                        'FASTLLM_WEIGHT_OFFLOAD_CHECK_WEIGHTS', 'CUDA_VISIBLE_DEVICES')}
    outputs = []
    with Qwen3ProcessSession(build / 'fastllm_tp_generate', build / 'fastllm_tp_worker', model,
                             ','.join(map(str, devices)), folder, environment=env, timeout=420,
                             page_size=128, cache_tokens=256) as session:
        require(session.ready['execution'] == 'eager', 'unexpected execution mode')
        row['command'] = (folder / 'command.txt').read_text().strip()
        for i, request in enumerate(requests):
            result = session.generate(request)
            result['text'] = tokenizer.decode(result['token_ids'], skip_special_tokens=False)
            (folder / f'generated_{i}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
            outputs.append(result)

    row['workers_reaped'] = all(not Path(f"/proc/{w['pid']}").exists() for w in session.ready['workers'])
    require(row['workers_reaped'] and session.shutdown['shutdown_complete'], 'worker cleanup failed')
    reference = outputs if row['mode'] == 'baseline' else baseline['outputs']
    require(len(outputs) == len(reference) == len(requests), 'incomplete generation')
    for actual, expected in zip(outputs, reference):
        require(actual['steps'][0]['top5']['vocab_size'] == meta['config']['vocab_size'], 'vocabulary mismatch')
        row['requests'].append(compare_generation_top5(actual, expected))
    row['accepted_by'] = ','.join(x['accepted_by'] or 'FAIL' for x in row['requests'])
    row['warning_count'] = sum(x['warning_count'] for x in row['requests'])
    require(all(x['status'] == 'PASS' for x in row['requests']), 'generation comparison failed')

    digests = []
    log = (folder / 'native.stderr.log').read_text(errors='replace')
    forwards = sum(len(out['token_ids']) for out in outputs)
    for rank in range(len(devices)):
        try:
            digests.append(verify_rank(log, rank, row, sizes, meta['shards'], baseline.get('digests'), forwards))
        except Exception as error:
            raise AssertionError(f'rank={rank} {error}') from error
    return dict(outputs=outputs, digests=digests)


def negative_step(model, output):
    flags = GROUP + ['--offload-prefetch-step', '-1']
    row = dict(case='reject_negative_step', backend='process CLI', flags=flags,
               status='FAIL', reason='negative step accepted')
    try:
        worker_environment(args_for(model, flags, output, [0]))
    except ValueError as error:
        row['observed_error'] = str(error)
        if '--offload-prefetch-step >= 1' in str(error):
            row.update(status='PASS', reason='')
        else:
            row['reason'] = f'wrong rejection: {error}'
    return row


def run_topology(args, output, meta, tokenizer, requests, devices, rows):
    baseline = {}
    for label, flags, mode, readers, count, step in CASES:
        name = f'tp{len(devices)}_{label}'
        folder = output / name
        row = dict(case=name, backend='process CUDA Eager ' + mode, dtype='FP16', mode=mode, devices=devices,
                   flags=flags, count=count, step=step, readers=readers, status='FAIL', reason='',
                   requests=[], ranks=[])
        rows.append(row)
        print(name, 'START', flush=True)
        try:
            require(mode == 'baseline' or baseline, 'missing valid resident baseline')
            checked = run_case(args.build, args.model, folder, devices, tokenizer, requests, row, meta, baseline)
            if mode == 'baseline':
                baseline = checked
            row['status'] = 'PASS'
        except Exception as error:
            row['reason'] = f'{type(error).__name__}: {error}'
            folder.mkdir(exist_ok=True)
            (folder / 'failure.log').write_text(traceback.format_exc())
            native = folder / 'native.stdout.log'
            if native.exists() and not (folder / 'ready.json').exists():
                print(native.read_text(errors='replace')[-1000:], flush=True)
        print(name, row['status'], row.get('accepted_by', ''), row['reason'], flush=True)
        save_report(output, rows, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('/home/models/Qwen3-4B'))
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    parser.add_argument('--topology', choices=['all', 'tp1', 'tp4'], default='all')
    args = parser.parse_args()
    args.build, args.model = args.build.resolve(), args.model.resolve()
    groups = [group for group in ([0], [0, 1, 2, 3]) if args.topology in ('all', f'tp{len(group)}')]
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                      '_offload_real_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    print(output, flush=True)
    rows = []
    meta = dict(expected_case_count=1 + len(groups) * len(CASES), execution_complete=False,
                command=shlex.join([sys.executable, *sys.argv]), git=capture(['git', 'rev-parse', 'HEAD']),
                warmup=0, iterations=1, repeats=1, prompts=PROMPTS, cuda=capture(['nvcc', '--version']),
                gpu=capture(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version,memory.total', '--format=csv']),
                report_title='Qwen3-4B 真实权重卸载', report_description='每项推理使用两条请求，负步长检查单独计数。')
    try:
        from tokenizers import Tokenizer
        cache = (args.build / 'CMakeCache.txt').read_text()
        meta['arch'] = re.search(r'^CUDA_ARCH:[^=]+=(.+)$', cache, re.M)[1]
        rows.append(negative_step(args.model, output))
        print(rows[0]['case'], rows[0]['status'], rows[0]['reason'], flush=True)
        inspect_model(args.model, meta)
        tokenizer = Tokenizer.from_file(str(args.model / 'tokenizer.json'))
        requests = [dict(token_ids=tokenizer.encode(prompt, add_special_tokens=False).ids, max_new_tokens=8,
                         eos_token_ids=[], temperature=0, top_p=1, top_k=0, seed=0, trace_top5=True)
                    for prompt in PROMPTS]
        meta['requests'] = requests
        for devices in groups:
            run_topology(args, output, meta, tokenizer, requests, devices, rows)
        meta['execution_complete'] = True
    except Exception:
        meta['exception'] = traceback.format_exc()
        print(meta['exception'], file=sys.stderr)
    status = save_report(output, rows, meta)
    print(f'{status} {sum(r["status"] == "PASS" for r in rows)}/{meta["expected_case_count"]}', flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
