#!/usr/bin/env python3
"""通过正式进程 Eager 入口验证权重副本和预取池的真实显存边界。"""

import argparse
from contextlib import contextmanager
import ctypes as ct
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import sys
import time
import traceback
import uuid

import numpy as np

from run_process_tp import ROOT, capture, case_process, parse_report, save_report, wait_case
from run_qwen3_shards import tensor_shapes
from run_weight_offload import ENABLE, args_for
from fastllm_pytools.weight_offload import worker_environment
from generation_alignment import compare_generation_all

MIB = 1 << 20
TARGET = 'model.layers.0.mlp.gateup_proj.weight'
REQUEST = dict(token_ids=[1, 2, 3], max_new_tokens=3, eos_token_ids=[], temperature=0, top_p=1, top_k=0, seed=0)
SEED = 20261212
# 预取先建池，随后还需加载常驻权重、初始化分页缓存和前向工作区。
TARGET_FREE = {'module': 512 * MIB, 'pool': 608 * MIB}
# 两种形状各自使用同拓扑基线。每个受限用例只依赖同配置的空闲卡实测值。
CASES = {'module': [('baseline', 0), ('copy', 0), ('uva', 0)],
         'pool': [('baseline', 0), ('prefetch', 2), ('prefetch', 1)]}


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def model_config(tp, family):
    return dict(model_type='qwen3', hidden_size=4096, head_dim=64, num_attention_heads=4,
                num_key_value_heads=4, intermediate_size=(49152 if family == 'module' else 14336) * tp,
                num_hidden_layers=1 if family == 'module' else 2, vocab_size=64, tie_word_embeddings=False,
                rms_norm_eps=1e-6, rope_theta=10000.0, hidden_act='silu')


def write_model(path, config):
    """/**
     * 分块生成固定随机种子的 FP16 safetensors，避免同时驻留完整模型和拼接副本。
     * @param path 本轮独占的模型目录。
     * @param config 稠密 Qwen3 配置，矩阵按源权重行主序写入。
     * @return 无。磁盘空间不足或写入失败时不启动推理。
     */"""
    path.mkdir()
    header, size = {}, 0
    for name, shape in tensor_shapes(config).items():
        end = size + 2 * math.prod(shape)
        header[name] = dict(dtype='F16', shape=shape, data_offsets=[size, end])
        size = end
    require(shutil.disk_usage(path).free > size + 256 * MIB, f'insufficient disk for {size} bytes')
    text = json.dumps(header).encode()
    text += b' ' * (-len(text) % 8)
    (path / 'config.json').write_text(json.dumps(config))
    rng = np.random.default_rng(SEED)
    with (path / 'model.safetensors').open('xb') as output:
        output.write(struct.pack('<Q', len(text)) + text)
        for name, spec in header.items():
            shape = spec['shape']
            if name.endswith('norm.weight'):
                output.write(np.ones(shape, dtype='<f2').tobytes())
                continue
            count = math.prod(shape)
            for start in range(0, count, MIB):
                values = rng.standard_normal(min(MIB, count - start), dtype=np.float32)
                values *= 1 / math.sqrt(shape[-1])
                output.write(values.astype('<f2').tobytes())
        require(output.tell() == 8 + len(text) + size, 'incomplete safetensors')


def save_tokenizer(model, cfg):
    """/** 为固定 Token ID 的合成 Qwen3 模型保存词表并返回正式入口使用的分词器。 */"""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    vocab = {f'w{i}': i for i in range(cfg['vocab_size'])}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token='w0')),
                                        unk_token='w0')
    tokenizer.save_pretrained(model)
    return tokenizer


def rank_sizes(cfg, tp):
    """/** 由源矩阵独立计算均匀 TP 分片及 QKV、Gate/Up 融合后的本地 FP16 字节数。 */"""
    shapes = tensor_shapes(dict(cfg, tie_word_embeddings=False))  # 共享源词嵌入时仍生成独立的本地输出头。
    sizes = {}
    for name, shape in shapes.items():
        split = ('.mlp.' in name or '_proj.' in name or name == 'lm_head.weight')
        size = math.prod(shape) * 2
        require(not split or size % tp == 0, name)
        key = re.sub(r'self_attn\.[qkv]_proj\.', 'self_attn.mergeqkv.', name)
        key = re.sub(r'mlp\.(gate|up)_proj\.', 'mlp.gateup_proj.', key)
        sizes[key] = sizes.get(key, 0) + size // (tp if split else 1)
    return sizes


def cuda_call(func, *args):
    rc = func(*args)
    if rc:
        raise RuntimeError(f'pressure controller {func.__name__} failed with CUDA error {rc}')


def free_bytes(cuda):
    free, total = ct.c_size_t(), ct.c_size_t()
    cuda_call(cuda.cudaMemGetInfo, ct.byref(free), ct.byref(total))
    return free.value


@contextmanager
def pressure(cuda, row, overhead):
    """/**
     * 在独立于推理的父进程中占用 rank 0 所在卡的显存，覆盖整个子进程生命周期。
     * @param cuda 已选定目标设备的 CUDA Runtime。
     * @param row 保存施压前后、释放后的显存读数及实际申请量。
     * @param overhead 空闲对照测得的阶段前开销，None 表示不施压。
     * @return 上下文退出时释放占用并检查显存回收。
     */"""
    before = row['idle_bytes'] = free_bytes(cuda)
    ptr = ct.c_void_p()
    held = 0
    if overhead is not None:
        held = (before - overhead - row['target_free_bytes']) // (2 * MIB) * (2 * MIB)
        require(0 <= overhead and 0 < held < before, f'invalid calibration {before=} {overhead=}')
        cuda_call(cuda.cudaMalloc, ct.byref(ptr), ct.c_size_t(held))
    try:
        row.update(held_bytes=held, launch_free_bytes=free_bytes(cuda))
        require(row['launch_free_bytes'] <= before - held + 8 * MIB, 'reservation not visible')
        yield
    finally:
        if ptr.value:
            cuda_call(cuda.cudaFree, ptr)
        deadline = time.monotonic() + 10
        while free_bytes(cuda) < before - 64 * MIB and time.monotonic() < deadline:
            time.sleep(0.2)
        row['recovered_bytes'] = free_bytes(cuda)
        require(row['recovered_bytes'] >= before - 64 * MIB, 'target GPU memory not recovered')


def flags_for(mode, step, *, budget_gib=1):
    if mode == 'baseline':
        return []
    if mode == 'prefetch':
        return [ENABLE, '--offload-group-size', '1', '--offload-num-in-group', '1',
                '--offload-prefetch-step', str(step)]
    return [ENABLE, '--cpu-offload-gb', str(budget_gib), '--cpu-offload-params', TARGET, '--offload-backend', mode]


def invoke(build, model, folder, devices, row, sizes):
    flags = flags_for(row['mode'], row['step'], budget_gib=math.ceil(sizes[TARGET] / (1 << 30)))
    env = worker_environment(args_for(model, flags + ['--threads', '1'], folder, devices))
    env.update(FASTLLM_WEIGHT_OFFLOAD_TRACE='1', FASTLLM_WEIGHT_OFFLOAD_CHECK_WEIGHTS=','.join(sizes))
    request = folder / 'request.json'
    request.write_text(json.dumps(REQUEST))
    command = [str(build / 'fastllm_tp_generate'), '--worker', str(build / 'fastllm_tp_worker'),
               '--devices', ','.join(map(str, devices)), '--model', str(model), '--request', str(request),
               '--trace-logits', '1', '--page-size', '128', '--tokens', '256']
    if row.get('max_tensor_bytes') is not None:
        command.extend(['--max-tensor-bytes', str(row['max_tensor_bytes'])])
    keys = ('FASTLLM_WORKER_WEIGHT_OFFLOAD', 'FASTLLM_WEIGHT_OFFLOAD_TRACE', 'FASTLLM_WEIGHT_OFFLOAD_CHECK_WEIGHTS',
            'CUDA_VISIBLE_DEVICES', 'FASTLLM_CUDA_GRAPH', 'CUDA_MODULE_LOADING')
    row.update(flags=flags, command=shlex.join(command), environment={k: env.get(k) for k in keys})
    (folder / 'command.json').write_text(json.dumps(row, indent=2))
    stdout, stderr = folder / 'stdout.log', folder / 'stderr.log'
    with stdout.open('wb') as out, stderr.open('wb') as err:
        with case_process(command, env=env, stdout=out, stderr=err) as child:
            (folder / 'pid').write_text(f'{child.pid}\n')
            row['exit_code'] = wait_case(child, 400)
            (folder / 'exit_code').write_text(str(row['exit_code']) + '\n')
            report = parse_report(stdout.read_text())
            workers = report['workers']
            require([(w['rank'], w['device']) for w in workers] == list(enumerate(devices)), 'worker topology')
            row['workers_reaped'] = all(not Path(f"/proc/{w['pid']}").exists() for w in workers)
    return report, stderr.read_text(errors='replace')


def rank_records(log, rank):
    """/** 多个 worker 共用 stderr，逐条定位记录，避免相邻 rank 的字段串行。 */"""
    pattern = (rf'\[weight-(check|offload|capacity|layer|pool|allocation)\] rank={rank} '
               r'([^\n\[]+?)(?=fastllm_tp_worker:|\[|\n|$)')
    return [(kind, dict(re.findall(r'(\w+)=([^\s\[]+)', body))) for kind, body in re.findall(pattern, log)]


def check_storage(records, sizes, mode, *, cpu=None):
    if cpu is None and mode == 'prefetch':
        cpu = {name for name in sizes if name.startswith('model.layers.')}
    elif cpu is None:
        cpu = set() if mode == 'baseline' else {TARGET}
    digests = {}
    for kind, item in records:
        if kind != 'check':
            continue
        name = item['name']
        place = 'cpu' if name in cpu else 'gpu'
        require(name not in digests and item['place'] == place and int(item['bytes']) == sizes[name],
                f'invalid storage {item}, expected {place}')
        require(re.fullmatch('[0-9a-f]{16}', item['fnv1a']), f'incomplete digest {item}')
        digests[name] = item['fnv1a']
    require(digests.keys() == sizes.keys(), f'missing storage records {sizes.keys() - digests.keys()}')
    second = TARGET.replace('.0.', '.1.')
    if second in sizes:
        require(digests[TARGET] != digests[second], 'same data in both layers')
    return digests


def check_pool(records, sizes, step, oom, *, forwards=REQUEST['max_new_tokens'], attention_rank=None, layers=(0, 1)):
    """/**
     * 核对建池预算、实际分配量及每个布局在两层多轮前向中的地址与事件顺序。
     * @param records 单 rank 按出现顺序提取的记录。
     * @param sizes 本地 FP16 张量名与字节数。
     * @param step 一槽交替或两槽独占。
     * @param oom 是否要求在分配双槽之前拒绝。
     * @param forwards 该组实际执行的前向次数。
     * @param attention_rank 串行逐卡发单时本卡处理注意力的轮次。稠密模型每轮都处理，传 None。
     * @param layers 按前向顺序选择的两个层号。槽号按卸载顺序分配。
     * @return 建池前空闲字节数。
     */"""
    require(len(set(layers)) == len(layers) == 2 and step in (1, 2), 'invalid two-layer fixture')
    slots = {layer: i % step for i, layer in enumerate(layers)}
    layouts = {name.split('.', 3)[3]: size for name, size in sizes.items()
               if name.startswith(f'model.layers.{layers[0]}.')}
    slot = sum(layouts.values())
    caps = [item for kind, item in records if kind == 'capacity']
    require(len(caps) == 1 and caps[0]['mode'] == 'prefetch' and int(caps[0]['step']) == step
            and int(caps[0]['slot_bytes']) == slot, f'wrong slot size {caps}, expected {slot}')
    free = int(caps[0]['free'])
    pool = [int(item['bytes']) for kind, item in records if kind == 'pool']
    require(pool == ([] if oom else [step * slot]), f'wrong pool allocation {pool}')
    require(not any(k == 'allocation' for k, _ in records), 'unexpected module allocation')
    if oom:
        require(slot < free < 2 * slot, f'wrong OOM boundary {free=}, {slot=}')
        require(not any(k in ('layer', 'check') or (k == 'offload' and v['event'] != 'host')
                        for k, v in records), 'pool failure after model initialization')
        return free

    require(free >= step * slot, f'insufficient free bytes {free=} {slot=}')
    initial = [('h2d', layer) for layer in layers[:step]]
    addresses = {}
    for layout, size in layouts.items():
        expected = initial.copy()
        for turn in range(forwards):
            for index, layer in enumerate(layers):
                expected.append(('begin', layer))
                # EP 每轮都执行本地专家，空闲 Attention 副本跳过注意力、路由和共享专家。
                if attention_rank is None or turn == attention_rank or layout.startswith('mlp.experts.'):
                    expected.append(('use', layer))
                expected.extend([('end', layer), ('h2d', layers[(index + step) % 2])])

        events = []
        for kind, item in records:
            if kind == 'layer':
                action = 'begin' if 'begin' in item else 'end'
                layer = int(item[action])
                require(int(item['slot']) == slots[layer], f'wrong slot {item}')
                events.append((action, layer))
            if kind != 'offload' or item['event'] == 'host' or not item['name'].endswith('.' + layout):
                continue
            layer = int(item['name'].split('.')[2])
            ptr = item['ptr']
            require(int(item['bytes']) == size and int(ptr, 16) > 0, f'wrong transfer {item}')
            require(addresses.setdefault((layout, slots[layer]), ptr) == ptr, f'address changed {item}')
            events.append((item['event'], layer))
        require(events == expected, f'{layout} unexpected prefetch order {events}')
    require(len(set(addresses.values())) == step * len(layouts), 'aliased slot buffers')
    return free


def check_module(records, mode, size, oom, *, target=TARGET, forwards=REQUEST['max_new_tokens']):
    """/**
     * 从副本申请到实际读取检查 copy 或 UVA 路径，拒绝换出、拆分重试及后端切换。
     * @param records 单 rank 实际事件。
     * @param mode 正式入口选择的后端。
     * @param size 目标融合权重的本地字节数。
     * @param oom 是否要求首次申请整块副本报 CUDA 内存分配失败。
     * @param target 本地稠密或专家融合权重名。
     * @param forwards 该权重应被使用的前向次数。
     * @return 每次申请或直读前的可用字节数列表。
     */"""
    events, free, pointers = [], [], []
    count = forwards
    for kind, item in records:
        if kind == 'check':
            continue
        require(kind in ('capacity', 'allocation', 'offload') and item['name'] == target
                and int(item['bytes']) == size, f'unexpected {kind} {item}')
        if kind == 'capacity':
            free.append(int(item['free']))
            events.append('capacity')
        elif kind == 'allocation':
            events.append('alloc_' + item['result'])
        else:
            require(int(item['ptr'], 16) > 0, f'invalid address {item}')
            events.append(item['event'])
            if item['event'] != 'host':
                pointers.append(item['ptr'])

    if mode == 'uva':
        expected = ['mapped', 'host'] + ['capacity', 'use'] * count
        require(len(set(pointers)) == 1, f'UVA mapping changed {pointers}')
    elif oom:
        expected = ['host', 'capacity', 'alloc_2']  # cudaErrorMemoryAllocation
    else:
        expected = ['host'] + ['capacity', 'alloc_0', 'h2d', 'use'] * count
        require(pointers[::2] == pointers[1::2], f'copy address mismatch {pointers}')
    require(events == expected, f'{mode} unexpected module events {events}')
    require(min(free) > 0 and (not oom or free[0] < size), f'wrong capacity {free}')
    return free


def validate(row, report, log, sizes, baseline):
    mode, step = row['mode'], row['step']
    tight = row['constrained']
    oom = tight and (mode == 'copy' or step == 2)
    row['observed_error'] = report.get('error', '')
    if row.get('max_tensor_bytes') is not None:
        require(report.get('max_tensor_bytes') == str(row['max_tensor_bytes']), 'wrong native tensor limit')
    require(report['execution'] == 'eager', 'unexpected generation backend')
    if not report.get('shutdown_complete') or not row.get('workers_reaped'):
        raise AssertionError('incomplete shutdown')
    if oom:
        message = ('copy GPU allocation: ' + TARGET + ': out of memory' if mode == 'copy'
                   else 'prefetch GPU slots: out of memory for step=2')
        row.update(failure_phase='module' if mode == 'copy' else 'pool', fault_rank=0)
        require(row['exit_code'] == 1 and report['status'] == 'FAIL' and report.get('group_failed')
                and message in row['observed_error'] and 'timeout' not in row['observed_error'].lower()
                and not report['steps'] and not report.get('token_ids')
                and re.search(r'fastllm_tp_worker: rank=0 .*?phase=execute .*?' + re.escape(message), log),
                f'expected rank 0 {message}, got {row["observed_error"]}')
    else:
        require(row['exit_code'] == 0 and report['status'] == 'PASS' and report['request'] == REQUEST,
                f'generation failed: {row["observed_error"]}')
        require(all(len(item['logits']) == 64 for item in report['steps']), 'wrong vocabulary size')
        report['text'] = ' '.join(map(str, report['token_ids']))
        result = compare_generation_all(report, report if mode == 'baseline' else baseline['report'])
        row.update(requests=[result], **{k: result[k] for k in ('accepted_by', 'exact_status', 'top5_status',
                                                               'top5_near_tie_status', 'warning_count')})
        require(result['status'] == 'PASS', result['reason'])

    digests = []
    row['rank_free_bytes'] = []
    for rank in range(row['tp']):
        records = rank_records(log, rank)
        try:
            for kind, item in records:
                if kind in ('offload', 'capacity'):
                    require(item['mode'] == mode, f'unexpected backend {item}')
            if step:
                hosts = [v['name'] for k, v in records if k == 'offload' and v['event'] == 'host']
                if not oom or not rank:
                    require(sorted(hosts) == sorted(n for n in sizes if n.startswith('model.layers.')),
                            'incorrect prefetch host placement')
            if not (oom and step):
                storage = check_storage(records, sizes, mode)
                if mode != 'baseline':
                    require(storage == baseline['digests'][rank], 'weight digest mismatch')
                digests.append(storage)
            if mode == 'baseline':
                require(all(k == 'check' for k, _ in records), 'offloaded baseline')
                continue
            # 任一 rank 的启动失败会终止其余 rank，不能要求它们完成初始化或前向。
            if oom and rank:
                continue
            samples = ([check_pool(records, sizes, step, oom)] if step
                       else check_module(records, mode, sizes[TARGET], oom))
            row['rank_free_bytes'].append(samples)
            free = samples[0]
            if rank == 0:
                row['free_bytes'] = free
                if tight:
                    tolerance = (32 if step else 64) * MIB
                    require(abs(free - row['target_free_bytes']) <= tolerance, f'missed pressure target {free=}')
                    require(max(samples) < (2 * row['slot_bytes'] if step else sizes[TARGET]), 'no memory pressure')
        except Exception as error:
            raise AssertionError(f'rank={rank} {error}') from error
    return dict(report=report, digests=digests)


def run_family(cuda, build, output, devices, family, rows, metadata, *,
               config=None, target_free_bytes=None, max_tensor_bytes=None):
    tp = len(devices)
    model = output / f'tp{tp}_{family}'
    if config is None:
        config = model_config(tp, family)
    if target_free_bytes is None:
        target_free_bytes = TARGET_FREE[family]
    sizes = rank_sizes(config, tp)
    slot = sum(size for name, size in sizes.items() if name.startswith('model.layers.0.'))
    metadata['models'][model.name] = dict(config=config, local_bytes=sizes)
    write_model(model, config)

    baseline, overheads = None, {}
    for tight in (False, True):
        for mode, step in CASES[family]:
            if tight and mode == 'baseline':
                continue
            name = f'{model.name}_{mode}' + (str(step) if step else '') + ('_tight' if tight else '_idle')
            folder = output / name
            folder.mkdir()
            row = dict(case=name, backend='CUDA Eager ' + mode, model=model.name, dtype='F16', tp=tp,
                       step=step, mode=mode, constrained=tight, status='FAIL', reason='',
                       weight_bytes=sizes[TARGET], slot_bytes=slot if step else None,
                       target_free_bytes=target_free_bytes if tight else None, max_tensor_bytes=max_tensor_bytes)
            rows.append(row)
            print(name, 'START', flush=True)
            try:
                require(mode == 'baseline' or baseline is not None, 'no valid resident baseline')
                key = (mode, step)
                require(not tight or key in overheads, 'no successful idle calibration')
                with pressure(cuda, row, overheads[key] if tight else None):
                    report, log = invoke(build, model, folder, devices, row, sizes)
                evidence = validate(row, report, log, sizes, baseline)
                if mode == 'baseline':
                    baseline = evidence
                elif not tight:
                    overheads[key] = row['idle_bytes'] - row['free_bytes']
                row['status'] = 'PASS'
            except Exception as error:
                row['reason'] = f'{type(error).__name__}: {error}'
                (folder / 'failure.log').write_text(traceback.format_exc())
            print(name, row['status'], row['reason'], 'free_bytes', row.get('free_bytes'), flush=True)
            save_report(output, rows, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--devices', choices=['0', '0,1,2,3'], default='0')
    parser.add_argument('--family', choices=['all', *CASES], default='all', help='可单独复测模块或预取池，保留同形状基线')
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    args = parser.parse_args()
    devices = [int(v) for v in args.devices.split(',')]
    groups = [[0], devices] if len(devices) > 1 else [[0]]
    families = list(CASES) if args.family == 'all' else [args.family]
    build = args.build.resolve()
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                      '_offload_capacity_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    print(output, flush=True)
    metadata = dict(expected_case_count=5 * len(groups) * len(families), command=shlex.join([sys.executable, *sys.argv]),
                    git=capture(['git', 'rev-parse', 'HEAD']), warmup=0, iterations=1, repeats=1,
                    report_title='CPU 权重卸载显存边界', report_description='仅约束逻辑卡 0，负例须在指定阶段报 OOM 并回收。',
                    seed=SEED, numpy=np.__version__, request=REQUEST, models={}, target_free_bytes=TARGET_FREE,
                    gpu=capture(['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total', '--format=csv']),
                    cuda=capture(['nvcc', '--version']), execution_complete=False)
    rows = []
    try:
        cache = (build / 'CMakeCache.txt').read_text()
        metadata['arch'] = re.search(r'^CUDA_ARCH:[^=]+=(.+)$', cache, re.M)[1]
        cuda = ct.CDLL(str(Path(os.environ['CUDA_HOME']) / 'lib64/libcudart.so'))
        cuda_call(cuda.cudaSetDevice, 0)
        cuda_call(cuda.cudaFree, None)
        for group in groups:
            for family in families:
                run_family(cuda, build, output, group, family, rows, metadata)
        metadata['execution_complete'] = True
    except Exception:
        metadata['exception'] = traceback.format_exc()
        print(metadata['exception'], file=sys.stderr)
    status = save_report(output, rows, metadata)
    print(f'{status} {sum(r["status"] == "PASS" for r in rows)}/{metadata["expected_case_count"]}', flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
