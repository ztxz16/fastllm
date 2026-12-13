#!/usr/bin/env python3
"""第四轮。通过正式 Qwen2 MoE 进程 Eager 会话核对路由、槽位、预算和磁盘缓存。"""

import argparse
from contextlib import nullcontext
import ctypes as ct
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import struct
import sys
import traceback
import uuid

import numpy as np

from fastllm_pytools.weight_offload import worker_environment
from generation_alignment import compare_generation_all
from run_process_tp import ROOT, capture, case_process, save_report, wait_case
from run_qwen3_shards import save_fixture
from run_weight_offload import ENABLE, PAGE, args_for, expected_expert_file, infer, moe_fixture, routed_fixture
from run_weight_offload_capacity import MIB, cuda_call, pressure, require

SLOT_ERROR = 'expert slots exceed CPU budget or are below top_k'
HOST_ERROR = 'insufficient --paged-experts-host-memory-gb'
KV_ERROR = 'insufficient GPU memory for KV and minimum experts'
MULTI_ERROR = 'requires a single-GPU MoE model'
ROW = 336
BIG = 384 * MIB
TOKENS = 131072
PROMPTS = dict(capacity=[[2, 1]], disk=[[2], [3], [4], [4], [3]],
               pressure=[[1], [1, 2], [0, 1, 2, 0], [0], [3]])
MASK = (1 << 64) - 1
PRIME = 1099511628211


def matrix():
    """/**
     * 展开固定用例，基线独立计数。预算以完整专家行数表示，按所有层合计。
     * @return 分组名到独立用例列表的映射，每组可独立复测。
     */"""
    guards = [dict(name=f'reject_k_{name}', k=k, invalid='positive integer')
              for name, k in [('zero', 0), ('negative', -1), ('text', 'two')]]
    for disk in (False, True):
        side = 'disk' if disk else 'host'
        for axis in ('tp', 'dp', 'pp', 'attention_dp', 'ep'):
            guards.append(dict(name=f'reject_{side}_{axis}', disk=disk, axis=axis,
                               invalid='TP=1' if axis == 'tp' else 'single GPU'))
        guards.append(dict(name=f'reject_{side}_worker2', disk=disk, error=MULTI_ERROR))

    capacity = [
        dict(name='original_baseline', baseline=True),
        dict(name='resident_default'), dict(name='resident_auto', k='auto'),
        dict(name='resident_two', k=2, budget=16), dict(name='resident_four', k=4),
        dict(name='resident_clamped', k=5), dict(name='reject_below_topk', k=1, error=SLOT_ERROR),
        *[dict(name=f'reject_host_{n}_rows', k=2, budget=n, error=HOST_ERROR) for n in (15, 10, 8, 4)],
        dict(name='disk_full', k=2, disk=True, budget=16),
        dict(name='disk_restart', k=2, disk=True, budget=16, restore=True),
        dict(name='disk_half', k=2, disk=True, budget=8),
        dict(name='disk_fractional', k=2, disk=True, budget=10),
        dict(name='disk_auto_host', k=2, disk=True),
        dict(name='disk_auto_slots', k='auto', disk=True, budget=8),
        dict(name='reject_disk_low', k=2, disk=True, budget=4, error=SLOT_ERROR),
        dict(name='reject_disk_k3', k=3, disk=True, budget=8, error=SLOT_ERROR),
        dict(name='changed_baseline', baseline=True, change=True),
        dict(name='disk_changed', k=2, disk=True, budget=16, changed=True)]
    disk = [dict(name='route_baseline', baseline=True), dict(name='route_disk_lru', disk=True, k=2, budget=4)]
    pressure_cases = [
        dict(name='large_baseline', baseline=True),
        dict(name='large_idle_auto', k='auto'),
        dict(name='large_tight_manual', k=2, tight=True),
        dict(name='large_tight_lru', k=2, tight=True, lru=True),
        dict(name='large_tight_default', tight=True),
        dict(name='large_tight_auto', k='auto', tight=True),
        dict(name='reject_tight_kv', k='auto', tight=True, error=KV_ERROR)]
    return dict(guards=guards, capacity=capacity, disk=disk, pressure=pressure_cases)


def digest(parts):
    """/**
     * 独立按 Down、Gate、Up 顺序计算专家 FP16 行 FNV-1a。零尾等效为模幂乘法。
     * @param parts 每段有效前缀字节和包含零尾的总字节数。
     * @return 16 位十六进制摘要。
     */"""
    value = 14695981039346656037
    for data, size in parts:
        require(len(data) <= size, 'invalid fixture extent')
        for byte in data:
            value = ((value ^ byte) * PRIME) & MASK
        value = (value * pow(PRIME, size - len(data), 1 << 64)) & MASK
    return f'{value:016x}'


def large_fixture(path, *, h=2048, m=32768, layers=1, topk=1):
    """/**
     * 生成每层四专家的模型，默认单层、每行 384 MiB。用文件空洞表示零尾，推理仍读取整个稠密 FP16 矩阵。
     * @param path 本轮独立目录。非零前缀保证不同专家的输出和摘要可区分。
     * @param h 隐藏宽度，矩阵行主序，行大小为 6*h*m 字节。
     * @param m 各专家的中间宽度。
     * @param layers 分页层数。
     * @param topk 每个 Token 选择的专家数，支持 1 和 2。
     * @return 模型配置及每行预期摘要。
     */"""
    path.mkdir()
    cfg = dict(model_type='qwen2_moe', hidden_size=h, num_hidden_layers=layers, num_attention_heads=4,
               num_key_value_heads=4, head_dim=64, intermediate_size=32, moe_intermediate_size=m,
               shared_expert_intermediate_size=16, num_experts=4, num_experts_per_tok=topk, norm_topk_prob=False,
               decoder_sparse_step=1, rms_norm_eps=1e-6, rope_theta=10000.0, hidden_act='silu',
               vocab_size=13, tie_word_embeddings=False)
    p = 'model.layers.0.'
    weights = {
        'model.embed_tokens.weight': ((13, h), np.eye(13, h)),
        'model.norm.weight': ((h,), np.ones(h)),
        'lm_head.weight': ((13, h), np.eye(13, h)),
        p + 'input_layernorm.weight': ((h,), np.ones(h)),
        p + 'post_attention_layernorm.weight': ((h,), np.ones(h)),
        p + 'mlp.gate.weight': ((4, h), np.eye(4, h)),
        p + 'mlp.shared_expert_gate.weight': ((1, h), []),
        p + 'self_attn.o_proj.weight': ((h, 256), []),
        p + 'mlp.shared_expert.down_proj.weight': ((h, 16), [])}
    for name in ('q', 'k', 'v'):
        weights[p + f'self_attn.{name}_proj.weight'] = ((256, h), [])
    for name in ('gate', 'up'):
        weights[p + f'mlp.shared_expert.{name}_proj.weight'] = ((16, h), [])

    if topk == 2:
        gate = weights[p + 'mlp.gate.weight'][1]
        for i in range(4):
            gate[(i + 1) % 4, i] = 0.5
        # RMS 归一化会放大独热输入，缩放两个候选分数以避免第二个权重在 FP16 下归零。
        gate *= 1 / 16
    common = [(name[len(p):], tensor) for name, tensor in weights.items() if name.startswith(p)]
    hashes = {}
    for layer in range(layers):
        prefix = f'model.layers.{layer}.'
        for name, tensor in common:
            weights[prefix + name] = tensor
        for expert in reversed(range(4)):
            parts = []
            for part in ('down', 'gate', 'up'):
                if part == 'down':
                    data = np.zeros((expert + 5, m))
                    data[-1, 0] = expert + 1 + layer / 8
                    shape = (h, m)
                else:
                    data = [1 / 16] * 4
                    shape = (m, h)
                weights[prefix + f'mlp.experts.{expert}.{part}_proj.weight'] = shape, data
                parts.append((np.asarray(data, dtype='<f2').tobytes(), 2 * math.prod(shape)))
            hashes[layer, expert] = digest(parts)

    header, size = {}, 0
    for name, (shape, _) in weights.items():
        end = size + 2 * math.prod(shape)
        header[name] = dict(dtype='F16', shape=shape, data_offsets=[size, end])
        size = end
    text = json.dumps(header).encode()
    text += b' ' * (-len(text) % 8)
    with (path / 'model.safetensors').open('xb') as stream:
        stream.write(struct.pack('<Q', len(text)) + text)
        for name, (_, data) in weights.items():
            start, end = header[name]['data_offsets']
            prefix = np.asarray(data, dtype='<f2').tobytes()
            require(len(prefix) <= end - start, name)
            stream.seek(8 + len(text) + start)
            stream.write(prefix)
        stream.truncate(8 + len(text) + size)
    (path / 'config.json').write_text(json.dumps(cfg))
    return cfg, hashes


def small_fixture(path, family):
    """/**
     * 使用固定种子的小模型，打乱专家存储顺序。容量组扩为四层，路由组保留两层六专家。
     * @param path 模型目录。
     * @param family 用例组。
     * @return 配置及可用于源权重替换的张量。
     */"""
    if family == 'disk':
        cfg, weights = routed_fixture(path)
    else:
        cfg, weights = moe_fixture(path, experts=4, topk=2, indexed=True)
        cfg['num_hidden_layers'] = 4
        for name, tensor in list(weights.items()):
            if name.startswith('model.layers.'):
                parts = name.split('.')
                parts[2] = str(int(parts[2]) + 2)
                weights['.'.join(parts)] = tensor.copy()
    weights = dict(reversed(list(weights.items())))
    save_fixture(path, cfg, weights, indexed=True)
    return cfg, weights


def flags_for(case, family):
    """/** 将单个用例的行数、并行维度与 KV 需求转换成正式入口参数。 */"""
    if case.get('baseline'):
        return []
    flags = [ENABLE, PAGE]
    if 'k' in case:
        flags += ['--paged-experts-num-resident', str(case['k'])]
    if case.get('disk'):
        flags += ['--paged-experts-enable-disk']
    if 'budget' in case:
        flags += ['--paged-experts-host-memory-gb', str(case['budget'] * ROW / (1 << 30))]
    if family == 'pressure':
        flags += ['--tokens', str(TOKENS)]
    if case.get('axis') in ('dp', 'ep', 'attention_dp'):
        flags += ['--' + case['axis'].replace('_', '-'), '2']
    return flags


def records(log):
    """/** 按写入顺序解析分页诊断，保留层、槽、指针和摘要。 */"""
    found = []
    for kind, body in re.findall(r'^\[(?:page-audit|paged-experts)\] ([\w-]+)(.*)$', log, re.M):
        event = dict(kind=kind)
        for key, value in re.findall(r'(\w+)=(\S+)', body):
            event[key] = int(value) if value.isdigit() and key != 'fnv' else value
        found.append(event)
    return found


def select(events, kind, **fields):
    return [e for e in events if e['kind'] == kind and all(e.get(k) == v for k, v in fields.items())]


def one(events, kind, **fields):
    matches = select(events, kind, **fields)
    require(len(matches) == 1, f'expected one {kind} {fields}, got {matches[:2]}')
    return matches[0]


def reject_worker(build, model, folder, env, row, error, *, after_load=False):
    """/**
     * 直接走正式协调器，要求就绪前非零退出，并取得指定 worker 诊断。
     * @param build 已构建的服务目录。
     * @param model 模型目录。
     * @param folder 独立证据目录。
     * @param env 正式配置生成的子进程环境。
     * @param row 保存实际退出码和原始诊断。
     * @param error 预期错误类别，双卡负例故意让协调器的设备数违反单卡要求。
     * @param after_load 为真时必须已经加载专家且尚未完成服务就绪。
     */"""
    folder.mkdir()
    with (folder / 'native.stdout.log').open('wb') as out, \
            (folder / 'native.stderr.log').open('wb') as err:
        parent, child = socket.socketpair()
        with parent, child:
            cmd = [str(build / 'fastllm_moe_generate'), '--worker', str(build / 'fastllm_tp_worker'),
                   '--model', str(model), '--devices', '0,1' if error == MULTI_ERROR else '0',
                   '--session-fd', str(child.fileno()), '--cuda-graph', '0', '--prefix-cache', '0',
                   '--timeout-ms', '90000']
            (folder / 'command.txt').write_text(shlex.join(cmd))
            with case_process(cmd, pass_fds=(child.fileno(),), stdout=out, stderr=err, env=env) as process:
                child.close()
                parent.settimeout(100)
                require(not parent.recv(1), 'unexpected native readiness')
                row['exit_code'] = wait_case(process, 100)
    log = (folder / 'native.stderr.log').read_text(errors='replace')
    diagnostics = [s for s in log.splitlines() if 'fastllm_tp_worker: rank=' in s and error in s]
    require(row['exit_code'] == 1 and diagnostics and 'MoE coordinator failed:' in log, log[-1200:])
    require(('[weight-read]' in log) == after_load and ('[paged-experts] ready' in log) == after_load,
            'wrong worker rejection phase')
    row['diagnostic'] = diagnostics
    if error == KV_ERROR:
        cap = one(records(log), 'capacity')
        spare = cap['free'] - cap['nonpaged'] - cap['minimum']
        require(cap['minimum'] == BIG and cap['kv'] == 128 * MIB and 0 <= spare < cap['kv'], cap)
        row['capacity'] = cap


def check_start(folder, cfg, case, family, hashes, payload, row):
    """/**
     * 对照独立配置和源内容校验首次路由前的 CPU 行、GPU 槽、磁盘及 KV 预留。
     * @param folder 本次会话目录。
     * @param cfg 模型形状和路由参数。
     * @param case 用例规格。
     * @param family 模型组。
     * @param hashes 由源文件生成的完整专家行摘要。
     * @param payload 小模型的预期磁盘字节或大模型的流式逐字节核对函数。
     * @param row 保存本次实际容量和位置。
     * @return 以层号、存储类型及槽序号索引的初始记录。
     */"""
    log = (folder / 'native.stderr.log').read_text()
    head, delim, _ = log.partition('[paged-experts] ready')
    require(delim and '[paged-experts] route' not in head, 'missing clean initialization boundary')
    events = records(head)
    layers, experts = cfg['num_hidden_layers'], cfg['num_experts']
    size = 6 * cfg['hidden_size'] * cfg['moe_intermediate_size']
    full = layers * experts * size
    disk = case.get('disk', False)
    budget = case.get('budget_bytes', case.get('budget', layers * experts) * size)
    if disk and 'budget' not in case and 'budget_bytes' not in case:
        available = [one(events, 'host')['available']]
        available.extend(max(0, c['limit'] - c['used']) for c in select(events, 'cgroup'))
        row['available_bytes'] = available
        require(min(available) >= full, 'auto host case requires enough available memory')
    actual = one(events, 'budget')
    require((actual['bytes'], actual['full_bytes'], actual['disk']) == (budget, full, int(disk)), actual)
    restored = bool(case.get('restore'))
    require(one(events, 'initialize')['restored'] == int(restored), 'unexpected reuse of cache')
    reads = re.findall(r'^\[weight-read\].*?name=(\S+)', head, re.M)
    require(reads and any('.experts.' in name for name in reads) == (not restored), 'source payload reads')
    if disk:
        cache = Path(row['config']['file'])
        if callable(payload):
            payload(cache)
        else:
            require(cache.read_bytes() == payload, 'expert cache bytes differ from checkpoint')
        row['cache_file'] = str(cache)

    cap = row['capacity'] = one(events, 'capacity')
    tokens = case.get('tokens', TOKENS if family == 'pressure' else 2048)
    kv = 4 * tokens * cfg['num_key_value_heads'] * cfg['head_dim'] * layers
    require(cap['minimum'] == layers * cfg['num_experts_per_tok'] * size and cap['kv'] == kv, cap)
    if case.get('tight'):
        spare = cap['free'] - cap['nonpaged']
        require(3 * size <= spare < 3 * size + kv, f'KV reservation boundary {spare=} {kv=}')
    cpu = min(experts, budget // layers // size)
    k = case.get('k', 'auto')
    gpu = (2 if case.get('tight') else cpu) if k == 'auto' else min(k, experts)
    ready = json.loads((folder / 'ready.json').read_text())
    require(ready['states'][0]['reserved_kv_bytes'] == kv, f'KV mismatch {ready["states"]}')
    row.update(slot_bytes=size, cpu_rows=cpu, gpu_slots=gpu, weight_bytes=ready['workers'][0]['weight_device_bytes'])
    require(row['weight_bytes'] == cap['nonpaged'] + layers * gpu * size, 'unexpected device weight bytes')
    slots = {}
    for kind, count in [('cpu', cpu), ('gpu', gpu)]:
        all_rows = select(events, kind)
        require(len(all_rows) == layers * count, f'{kind} rows {len(all_rows)} != {layers * count}')
        require(len({r['ptr'] for r in all_rows}) == len(all_rows), f'{kind} aliased slots')
        for layer in range(layers):
            for slot in range(count):
                entry = one(events, kind, layer=layer, slot=slot)
                idx = (slot + gpu) % experts if kind == 'cpu' and cpu < experts else slot
                require(entry['expert'] == idx and entry['fnv'] == hashes[layer, idx] and
                        entry['bytes'] == size and int(entry['ptr'], 16) != 0, f'initial {entry}')
                slots[layer, kind, slot] = entry
    row['initial'] = list(slots.values())
    return slots


def check_steps(proofs, prompts, cfg, hashes, slots, row):
    """/**
     * 在各层独立维护 LRU 参考序列，对照换入的源、目的地址和计算前读回内容。
     * @param proofs 每次生成的实际输出与其独立日志片段。
     * @param prompts 请求的 Token ID。
     * @param cfg 单卡路由形状，top-1 夹具第一层的专家号由 Token ID 确定。
     * @param hashes 各层逻辑专家的完整行摘要。
     * @param slots 冷启动时各槽的地址及内容。
     * @param row 记录分轮、读盘、复制以及剩余显存。
     */"""
    width, size, top = row['gpu_slots'], row['slot_bytes'], cfg['num_experts_per_tok']
    row['routes'] = []
    for layer in range(cfg['num_hidden_layers']):
        cpu = [slots[layer, 'cpu', i]['expert'] for i in range(row['cpu_rows'])]
        gpu = list(range(width))
        last_cpu, last_gpu = [0] * len(cpu), list(range(width))
        clock = width
        for ids, (_, log) in zip(prompts, proofs):
            events = [e for e in records(log) if e.get('layer') == layer]
            tokens = select(events, 'token')
            require(sorted((t['token'], t['choice']) for t in tokens) ==
                    [(i, j) for i in range(len(ids)) for j in range(top)], f'incomplete token mapping {tokens}')
            for i in range(len(ids)):
                chosen = {t['expert'] for t in tokens if t['token'] == i}
                require(len(chosen) == top and (top != 1 or layer or chosen == {ids[i]}), f'route {ids} {tokens}')
            order = sorted({t['expert'] for t in tokens}, key=lambda x: (x not in gpu, x))
            expected = []
            for offset in range(0, len(order), width):
                wave = order[offset:offset + width]
                for expert in wave:
                    clock += 1
                    hit = expert in gpu
                    route = one(events, 'route', expert=expert)
                    require((route['wave'], route['gpu_hit']) == (offset, int(hit)), route)
                    expected.append(('route', expert))
                    if hit:
                        last_gpu[gpu.index(expert)] = clock
                        continue
                    if expert not in cpu:
                        ci = min(range(len(cpu)), key=last_cpu.__getitem__)
                        src = slots[layer, 'cpu', ci]['ptr']
                        victim = one(events, 'cpu-replace', expert=expert)
                        require(victim['old'] == cpu[ci] and victim['ptr'] == src, victim)
                        require(one(events, 'read', expert=expert)['dst'] == src, 'disk target')
                        require(one(events, 'disk', expert=expert)['bytes'] == size, 'disk size')
                        fill = one(events, 'fill', expert=expert)
                        require((fill['ptr'], fill['slot'], fill['bytes'], fill['fnv']) ==
                                (src, ci, size, hashes[layer, expert]), fill)
                        expected.extend((kind, expert) for kind in ('cpu-replace', 'read', 'disk', 'fill'))
                        cpu[ci] = expert
                    ci = cpu.index(expert)
                    last_cpu[ci] = clock
                    gi = min((i for i, old in enumerate(gpu) if old not in wave), key=last_gpu.__getitem__)
                    src, dst = slots[layer, 'cpu', ci]['ptr'], slots[layer, 'gpu', gi]['ptr']
                    upload = one(events, 'upload', expert=expert)
                    transfer = one(events, 'h2d', expert=expert)
                    require((upload['src'], upload['dst'], transfer['ptr'], transfer['bytes']) ==
                            (src, dst, dst, size), upload)
                    expected.extend([('upload', expert), ('h2d', expert)])
                    last_gpu[gi], gpu[gi] = clock, expert

                for expert in wave:
                    use = one(events, 'use', expert=expert)
                    gi = gpu.index(expert)
                    require((use['slot'], use['ptr'], use['bytes'], use['fnv']) ==
                            (gi, slots[layer, 'gpu', gi]['ptr'], size, hashes[layer, expert]), use)
                    memory = one(events, 'memory', expert=expert)
                    require(memory['down'] == use['ptr'] and
                            int(memory['gateup'], 16) == int(use['ptr'], 16) + size // 3, memory)
                    free = memory['free']
                    if row.get('held_bytes'):
                        require(0 <= free < size, f'room for third slot {free}')
                    expected.extend([('memory', expert), ('use', expert)])
            actual = [(e['kind'], e['expert']) for e in events if e['kind'] != 'token']
            require(actual == expected, f'layer {layer} ids={ids}: {actual} != {expected}')
            row['routes'].append(dict(layer=layer, ids=ids, events=events))


def run_group(build, out, family, cases, rows, meta):
    """/**
     * 各组使用独立模型。只有缓存重启和换源共用缓存根，受限显存用例依赖空闲卡校准。
     * @param build 已编译的原生进程目录。
     * @param out 本轮日志目录。
     * @param family 组名。
     * @param cases 展开后的单组规格。
     * @param rows 逐项追加结果，失败时保留原始证据。
     * @param meta 整轮环境及参数。
     */"""
    model = out / ('model_' + family)
    cuda = calibration = old_cache = None
    refs, payload = {}, None
    if family == 'pressure':
        cfg, hashes = large_fixture(model)
        cuda = ct.CDLL(str(Path(os.environ['CUDA_HOME']) / 'lib64/libcudart.so'))
        cuda_call(cuda.cudaSetDevice, 0)
        cuda_call(cuda.cudaFree, None)
    else:
        cfg, weights = small_fixture(model, family)
    meta['models'][family] = cfg
    for case in cases:
        name = case['name']
        folder = out / name
        row = dict(case=name, model=family, backend='Qwen2 MoE CUDA Eager', status='FAIL', reason='',
                   dtype='F16', flags=flags_for(case, family), spec=case)
        rows.append(row)
        print(name, 'START', flush=True)
        try:
            if case.get('baseline'):
                refs = {}
            if case.get('change'):
                # 只改变合成模型的 E2。保留旧权重和磁盘缓存作为对照。
                (out / 'original.bin').write_bytes(payload)
                key = 'model.layers.0.mlp.experts.2.down_proj.weight'
                weights[key]['data'] = np.full(weights[key]['shape'], 0.5, dtype='<f2').tobytes()
                save_fixture(model, cfg, weights, indexed=True)
            if family != 'pressure':
                payload = expected_expert_file(cfg, weights)
                hashes = {divmod(i, cfg['num_experts']): digest([(payload[start:start + ROW], ROW)])
                          for i, start in enumerate(range(0, len(payload), ROW))}
            shared = name in ('disk_full', 'disk_restart', 'disk_changed')
            root = out / 'shared' if shared else folder
            devices = [0, 1] if case.get('axis') == 'tp' else [0]
            args = args_for(model, row['flags'], root, devices)
            if case.get('axis') == 'pp':
                # 当前解析器没有 PP 选项，直接验证配置层对 pp 字段的约束。
                args.pp = 2
            if 'invalid' in case:
                row['backend'] = 'Python configuration'
                try:
                    worker_environment(args)
                except ValueError as error:
                    require(case['invalid'] in str(error), str(error))
                    row['diagnostic'] = str(error)
                else:
                    raise AssertionError('accepted invalid options')
            else:
                env = worker_environment(args)
                row['config'] = json.loads(env.get('FASTLLM_WORKER_WEIGHT_OFFLOAD', '{}'))
                overhead = None
                if case.get('tight'):
                    require(calibration is not None, 'missing idle calibration')
                    overhead, nonpaged = calibration
                    row['target_free_bytes'] = nonpaged + (BIG + 64 * MIB if 'error' in case
                                                          else 2 * BIG + (128 + 320) * MIB)
                context = pressure(cuda, row, overhead) if cuda else nullcontext()
                with context:
                    if 'error' in case:
                        reject_worker(build, model, folder, env, row, case['error'])
                    else:
                        prompts = row['prompts'] = [[1], [0], [3]] if case.get('lru') else PROMPTS[family]
                        proofs = infer(build, model, folder, args, devices, prompts, True)
                        require(len(proofs) == len(prompts) and (folder / 'shutdown.json').is_file(),
                                'incomplete generation or shutdown')
                        row['requests'] = []
                        for ids, (report, _) in zip(prompts, proofs):
                            require(len(report['token_ids']) == 1, f'{ids}: incorrect output length')
                            if case.get('baseline'):
                                refs[tuple(ids)] = report
                            row['requests'].append(compare_generation_all(report, refs[tuple(ids)]))
                        require(all(r['status'] == 'PASS' for r in row['requests']), 'generation mismatch')
                        if case.get('baseline'):
                            log = (folder / 'native.stderr.log').read_text()
                            require('[paged-experts]' not in log and '.experts.' in log, 'invalid baseline path')
                        else:
                            slots = check_start(folder, cfg, case, family, hashes, payload, row)
                            check_steps(proofs, prompts, cfg, hashes, slots, row)
                            if name == 'disk_full':
                                old_cache = Path(row['cache_file'])
                            if case.get('restore'):
                                require(Path(row['cache_file']) == old_cache, 'wrong cache path')
                            if case.get('changed'):
                                original = (out / 'original.bin').read_bytes()
                                require(old_cache and old_cache != Path(row['cache_file']) and
                                        old_cache.read_bytes() == original and original != payload, 'stale source')
                            if name == 'large_idle_auto':
                                cap = row['capacity']
                                calibration = row['idle_bytes'] - cap['free'], cap['nonpaged']
            row['status'] = 'PASS'
        except (Exception, SystemExit) as exc:
            row.update(reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        print(name, row['status'], row['reason'][:400], flush=True)
        save_report(out, rows, meta)


def main():
    """/** 创建隔离目录并按组执行功能测试，未完成或任一失败均返回非零。 */"""
    groups = matrix()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    parser.add_argument('--family', choices=['all', *groups], default='all')
    args = parser.parse_args()
    if args.family != 'all':
        groups = {args.family: groups[args.family]}
    names = [c['name'] for cases in groups.values() for c in cases]
    require(len(set(names)) == len(names) <= 50, 'invalid case count')
    out = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                   '_offload_paging_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    print(out, flush=True)
    build = args.build.resolve()
    os.environ.update(FASTLLM_PAGED_EXPERT_AUDIT='1', FASTLLM_WEIGHT_OFFLOAD_TRACE='1')
    meta = dict(expected_case_count=len(names), command=shlex.join([sys.executable, *sys.argv]),
                git=capture(['git', 'rev-parse', 'HEAD']), warmup=0, iterations=1, repeats=1,
                report_title='第四轮单卡 MoE 专家分页', models={}, execution_complete=False,
                report_description='单卡正例逐请求对照全显存，拒绝用例检查具体错误，诊断包含同步读回。',
                seed=20261113, numpy=np.__version__, audit=True, cuda_graph=False, prefix_cache=False,
                gpu=capture(['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total', '--format=csv']),
                cuda=capture(['nvcc', '--version']))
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
    print(f'{status} {sum(r["status"] == "PASS" for r in rows)}/{len(names)}', flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
