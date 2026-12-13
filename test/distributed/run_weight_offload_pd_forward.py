#!/usr/bin/env python3
"""第七轮。在正式 P/D 服务上逐分片核对 FP16 权重、CUDA IPC 交接及生成结果。"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import signal
import sys
import time
import traceback
import urllib.error
import uuid

import numpy as np

from fastllm_pytools.pd.http import rpc
from generation_alignment import compare_generation_top5
from run_process_tp import ROOT, capture, save_report
from run_qwen3_shards import partition, save_fixture
from run_weight_offload import ENABLE, PAGE, routed_fixture
from run_weight_offload_capacity import check_module, rank_records, require
from run_weight_offload_paging import digest, records, select
from run_weight_offload_pd import local_port, service, start_process

# 每个传输方向和每个 D 端 TP 规模都有独立的全显存 P/D 对照。
CASES = {
    1: [('baseline', 'gpu', 'gpu'), ('d_group', 'gpu', 'group'),
        ('independent_modes', 'experts', 'group'), ('p_copy', 'copy', 'gpu'),
        ('d_copy', 'gpu', 'copy'), ('p_uva', 'uva', 'gpu'), ('d_uva', 'gpu', 'uva'),
        ('p_group', 'group', 'gpu'), ('p_paging', 'paged', 'gpu'), ('d_paging', 'gpu', 'paged')],
    2: [('baseline', 'gpu', 'gpu'), ('p_paging', 'paged', 'gpu')]}
PROMPTS = [[2, 3, 4, 5], [1, 0, 5, 3, 2, 4]]
GENERATION = dict(max_new_tokens=4, temperature=0.0, top_k=0, top_p=1.0, seed=0, eos_token_ids=[])
LAYERS = 6


def flags(mode):
    if mode == 'gpu':
        return []
    if mode == 'group':
        return [ENABLE, '--offload-group-size', '4', '--offload-num-in-group', '1']
    if mode == 'paged':
        return [ENABLE, PAGE, '--paged-experts-num-resident', '2']
    budget = [ENABLE, '--cpu-offload-gb', '20', '--cpu-offload-params']
    if mode == 'experts':
        return budget + ['experts']
    require(mode in ('copy', 'uva'), mode)
    return budget + ['self_attn.o_proj.weight', '--offload-backend', mode]


def trace_decode():
    """/**
     * 仅在本测试的 D 服务启用原生 step 的 Top5 返回，原请求仍经正式 CLI、调度和采样。
     * @return CLI 退出值。候选取证失败时沿用正式会话的异常传播，不另跑一次生成。
     */"""
    from fastllm_pytools.cli import main as cli
    from fastllm_pytools.qwen3_process_session import Qwen3ProcessSession
    original = Qwen3ProcessSession.pd_command
    path = Path(sys.argv[2])
    del sys.argv[1:3]

    def observed(session, request):
        if request.get('action') != 'step':
            return original(session, request)
        reply = original(session, dict(request, trace_top5=True))
        with path.open('a') as out:
            out.write(json.dumps(dict(transfer=request['context'], first=request['first'], input=request['input'],
                                      token_id=reply['token'], top5=reply['top5']), allow_nan=False) + '\n')
        return reply

    Qwen3ProcessSession.pd_command = observed
    return cli()


def reference(cfg, tensors, rank, world):
    """/**
     * 从 HF 原始 FP16 张量独立拼接普通 MoE TP 的行主序本地布局。
     * @param cfg 两个 Q 头、一个 KV 头的夹具配置，双 rank 各复制一个 KV 头。
     * @param tensors 未切分、未合并的原始 FP16 字节。
     * @param rank 本端局部 rank。
     * @param world 本端 TP 大小，限 1 或 2。所有路由和共享专家均按中间通道切分。
     * @return 张量名到期望字节的映射。输出投影偏置只在 rank 0 非零。
     */"""
    require(cfg['num_attention_heads'] == 2 and cfg['num_key_value_heads'] == 1 and world in CASES, cfg)
    q0, q1 = partition(2, world)[rank]
    q = slice(q0 * cfg['head_dim'], q1 * cfg['head_dim'])
    local = {}
    for name, tensor in tensors.items():
        data = np.frombuffer(tensor['data'], dtype='<f2').reshape(tensor['shape'])
        if name == 'lm_head.weight':
            begin, end = partition(cfg['vocab_size'], world)[rank]
            data = data[begin:end]
        elif '.self_attn.q_proj.' in name:
            data = data[q]
        elif name.endswith('.o_proj.weight'):
            data = data[:, q]
        elif name.endswith('.o_proj.bias') and rank:
            data = np.zeros_like(data)
        elif name.endswith(('.gate_proj.weight', '.up_proj.weight')):
            begin, end = partition(len(data), world)[rank]
            data = data[begin:end]
        elif name.endswith('.down_proj.weight'):
            begin, end = partition(data.shape[1], world)[rank]
            data = data[:, begin:end]
        local[name] = data.tobytes()

    for name in list(local):
        if '.self_attn.q_proj.' in name:
            local[name.replace('q_proj', 'mergeqkv')] = b''.join(
                local.pop(name.replace('q_proj', part)) for part in ('q_proj', 'k_proj', 'v_proj'))
        elif name.endswith('.gate_proj.weight'):
            local[name.replace('gate_proj', 'gateup_proj')] = local.pop(name) + local.pop(name.replace('gate_proj', 'up_proj'))
    return local


def prepare(root):
    model = root / 'moe'
    cfg, tensors = routed_fixture(model)
    for layer in range(2, LAYERS):
        for name, tensor in list(tensors.items()):
            if name.startswith('model.layers.1.'):
                tensors[name.replace('layers.1.', f'layers.{layer}.', 1)] = tensor
    cfg['num_hidden_layers'] = LAYERS
    save_fixture(model, cfg, tensors, indexed=True)
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    vocab = {f'w{i}': i for i in range(cfg['vocab_size'])}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token='w0')),
                                        unk_token='w0')
    tokenizer.save_pretrained(model)

    refs = {}
    for world in CASES:
        directory = root / f'tp{world}'
        directory.mkdir()
        refs[world] = []
        for rank in range(world):
            local = reference(cfg, tensors, rank, world)
            (directory / f'rank-{rank}.bin').write_bytes(b''.join(local[n] for n in sorted(local)))
            refs[world].append(local)
    return model, cfg, refs


def location(name, mode):
    if mode == 'paged' and '.experts.' in name:
        return 'paged'
    if ((mode == 'experts' and '.experts.' in name) or
            (mode == 'group' and name.startswith('model.layers.3.')) or
            (mode in ('copy', 'uva') and name.endswith('.self_attn.o_proj.weight'))):
        return 'cpu'
    return 'gpu'


def check_weights(log, mode, refs):
    """/**
     * 对照本端所有 rank 在初始化后的实际位置、字节、摘要和逐字节核验计数。
     * @param log 单服务启动至就绪的原生记录。
     * @param mode 本端的独立卸载策略。
     * @param refs 该 TP 规模下每个 rank 的完整本地权重。
     * @return 每个 rank 的张量清单及字节数，漏项、重复和错位均失败。
     */"""
    result = []
    for rank, local in enumerate(refs):
        events = rank_records(log, rank)
        checks = [x for k, x in events if k == 'check']
        expected = sorted((n, location(n, mode), len(v), digest([(v, len(v))])) for n, v in local.items())
        actual = sorted((x['name'], x['place'], int(x['bytes']), x['fnv1a']) for x in checks)
        require(actual == expected, f'rank {rank} storage {len(actual)}/{len(expected)} '
                f'diff={sorted(set(actual)^set(expected))[:3]}')
        total = sum(map(len, local.values()))
        count = re.findall(rf'\[weight-compare\] rank={rank} bytes=(\d+) tensors=(\d+)', log)
        require(count == [(str(total), str(len(local)))], f'rank {rank} comparison {count}')
        cpu = sorted(n for n in local if location(n, mode) == 'cpu')
        hosts = sorted(x['name'] for k, x in events if k == 'offload' and x['event'] == 'host')
        require(hosts == cpu, f'rank {rank} wrong host list')
        result.append(dict(rank=rank, tensors=len(local), compared_bytes=total, weights=checks))
    return result


def verify_reads(log, mode, local, ids, forwards):
    """/**
     * 在一次实际请求的日志区间内检查计算所用的权重。
     * @param log 单次请求独立的前向事件，不含启动预取。
     * @param mode 本端模式。
     * @param local TP1 全部本地权重，按加载后名称索引。
     * @param ids P 端为完整提示，D 端为每次解码的输入 ID。
     * @param forwards P 执行一次，D 每个输出执行一次。
     * @return 本次实际使用的张量或分页专家数量。
     */"""
    if mode == 'gpu':
        require(not re.search(r'\[(weight-(offload|layer|allocation|capacity)|paged-experts|page-audit)\]', log),
                'unexpected offload in resident session')
        return 0
    if mode == 'paged':
        events = records(log)
        used = select(events, 'use')
        require(used and not rank_records(log, 0), 'missing paging or unexpected module offload')
        for layer in range(LAYERS):
            routes = select(events, 'token', layer=layer)
            require(len(routes) == len(ids) and all(t['choice'] == 0 for t in routes),
                    f'layer {layer} token mapping {routes}')
            if layer == 0:
                order = sorted(routes, key=lambda t: t['token']) if forwards == 1 else routes
                require([t['expert'] for t in order] == [i % 6 for i in ids], f'wrong expert route {routes}')
            expected = sorted(t['expert'] for t in routes)
            if forwards == 1:
                expected = sorted(set(expected))
            actual = select(events, 'use', layer=layer)
            require(sorted(x['expert'] for x in actual) == expected, f'layer {layer} expert uses')
            for item in actual:
                prefix = f'model.layers.{layer}.mlp.experts.{item["expert"]}.'
                data = local[prefix + 'down_proj.weight'] + local[prefix + 'gateup_proj.weight']
                require(item['bytes'] == len(data) and item['fnv'] == digest([(data, len(data))]),
                        f'bad expert content {item}')
        return len(used)

    events = rank_records(log, 0)
    reads = [x['name'] for k, x in events if k == 'offload' and x['event'] == 'use']
    require(reads and all(location(n, mode) == 'cpu' for n in reads), f'{mode} wrong reads {reads[:5]}')
    if mode in ('copy', 'uva'):
        require(sorted(reads) == sorted([n for n in local if location(n, mode) == 'cpu'] * forwards),
                f'{mode} missing projection reads')
    elif mode == 'experts':
        for layer in range(LAYERS):
            names = [n for n in reads if n.startswith(f'model.layers.{layer}.')]
            experts = {int(n.split('.')[5]) for n in names}
            require(experts and (layer != 0 or experts == {i % 6 for i in ids}), f'layer {layer} experts')
            require(sorted(names) == sorted(f'model.layers.{layer}.mlp.experts.{i}.{part}_proj.weight'
                                             for i in experts for part in ('down', 'gateup')),
                    f'layer {layer} incomplete expert reads')
    else:
        layers = [x for k, x in events if k == 'layer']
        require(layers == [dict(begin='3', slot='0'), dict(end='3', slot='0')] * forwards, 'layer boundaries')
        # 多 Token 预填充只使用命中专家。单 Token 解码会取得全部本地专家的指针。
        fixed = {n for n in local if location(n, mode) == 'cpu' and (forwards > 1 or '.experts.' not in n)}
        require(all(reads.count(n) == forwards for n in fixed) and any('.experts.' in n for n in reads),
                'missing prefetch consumption')
    return len(reads)


def verify_lifetime(log, mode, local, forwards):
    """/**
     * 从启动至全部请求完成，检查副本分配、映射或预取池的实际地址和事件顺序。
     * @param log 本端完整原生日志。
     * @param mode 本端独立卸载模式。
     * @param local 本端单 rank 的 FP16 内容。
     * @param forwards 预取层经过的前向次数。
     */"""
    if mode in ('gpu', 'paged'):
        return
    events = rank_records(log, 0)
    backend = {'group': 'prefetch', 'experts': 'copy'}.get(mode, mode)
    cpu = {n for n in local if location(n, mode) == 'cpu'}
    for kind, item in events:
        if kind in ('offload', 'capacity'):
            require(item['mode'] == backend, f'wrong backend {item}')
        if kind in ('offload', 'allocation'):
            require(item['name'] in cpu and int(item['bytes']) == len(local[item['name']]), f'bad event {item}')
    if mode == 'group':
        slot = sum(len(local[n]) for n in cpu)
        require([int(x['bytes']) for k, x in events if k == 'pool'] == [slot], 'bad prefetch budget')
        addresses = set()
        for name in cpu:
            exports = [x for k, x in events if k == 'offload' and x['name'] == name and x['event'] != 'host']
            ptrs = {x['ptr'] for x in exports}
            require(len(ptrs) == 1 and int(next(iter(ptrs)), 16) > 0, f'prefetch address changed {name}')
            addresses.update(ptrs)
            order = []
            for kind, item in events:
                if kind == 'layer':
                    order.append('begin' if 'begin' in item else 'end')
                elif kind == 'offload' and item['name'] == name and item['event'] != 'host':
                    order.append(item['event'])
            # 稀疏预填充允许未路由的专家不参与计算。每次读取仍须位于本轮就绪和归还之间。
            use = '(use)?' if '.experts.' in name else 'use'
            require(re.fullmatch(r'h2d(?:begin' + use + r'endh2d){' + str(forwards) + '}', ''.join(order)),
                    f'bad prefetch order {name} {order}')
        require(len(addresses) == len(cpu), 'aliased prefetch addresses')
        return

    for name in cpu:
        items = [(k, x) for k, x in events if k != 'check' and x.get('name') == name]
        calls = sum(k == 'offload' and x['event'] == 'use' for k, x in items)
        if not calls and mode == 'experts':
            require(len(items) == 1 and items[0][1]['event'] == 'host', f'inactive expert copied {name}')
            continue
        check_module(items, backend, len(local[name]), False, target=name, forwards=calls)


def start_router(stack, root, model, endpoints, direction, token, *, model_id=None):
    folder = root / 'router'
    folder.mkdir()
    port = local_port()
    url = f'http://127.0.0.1:{port}'
    cmd = [sys.executable, '-m', 'fastllm_pytools.cli', 'router', str(model),
           '--prefill', endpoints['p'], '--decode', endpoints['d'], '--kv-mode', direction,
           '--host', '127.0.0.1', '--port', str(port), '--request-timeout', '120']
    if model_id:
        cmd.extend(['--pd-model-id', model_id])
    env = dict(os.environ, FT_PD_TOKEN=token)
    process = start_process(stack, folder, cmd, env)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
            raise RuntimeError(f'router exited during startup, see {folder}')
        try:
            health = rpc(url, '/health', token=token, timeout=2)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(.2)
            continue
        workers = health['workers']
        if len(workers) == 2 and {w['role']: w['url'] for w in workers if w['healthy']} == endpoints:
            (folder / 'health.json').write_text(json.dumps(health))
            return url
        time.sleep(.2)
    raise TimeoutError('P/D router not ready')


def evidence(endpoints, token, count, path):
    deadline = time.monotonic() + 30
    while True:
        snapshot = {k: rpc(url, '/internal/evidence', token=token, timeout=15) for k, url in endpoints.items()}
        path.write_text(json.dumps(snapshot, indent=2))
        if all(len(s['requests']) == count and s['health']['healthy'] and not s['health']['load']
               and not s['health']['pending_control'] and all(r['released'] for r in s['requests'])
               for s in snapshot.values()):
            return snapshot
        if time.monotonic() > deadline:
            raise TimeoutError(f'P/D request or release missing, see {path}')
        time.sleep(.2)


def handoff(before, after, direction, devices, world, cfg, length):
    """/**
     * 将本次交接 ID、物理 GPU、KV 分头、传输方向与实际字节数绑定，排除历史计数和重试。
     * @param before,after 本次请求前后的两端服务快照。
     * @param direction pull 由 D 端搬运，push 由 P 端搬运。
     * @param devices 依次分配给 P 和 D 的物理 UUID。
     * @param world D 端本地 TP 数，两个 rank 时各需要同一 KV 头的一份副本。
     * @param cfg 单 KV 头的 FP16 夹具配置。
     * @param length 提示词 Token 数。
     * @return 本请求的标识、交接标识及新完成的拷贝字节数。
     */"""
    fresh = {}
    executor = 'd' if direction == 'pull' else 'p'
    size = length * cfg['num_hidden_layers'] * 2 * cfg['head_dim'] * 2 * world
    for role, label, uuids in [('p', 'source', devices[:1]), ('d', 'target', devices[1:world + 1])]:
        old, new = before[role], after[role]
        for key in ('model', 'peer'):
            require(old['health'][key] == new['health'][key], f'{role} changed {key}')
        require(old['replicas'][0]['workers'] == new['replicas'][0]['workers'], 'worker restarted')
        previous = {x['transfer'] for x in old['requests']}
        event, = [x for x in new['requests'] if x['transfer'] not in previous]
        require(event['released'] and not event['error'] and event['request'] and event['transfer'], event)
        if role == 'p':
            require(event['prefill_done'], 'P did not finish prefill')
        if role == 'd' or role == executor:
            require(event['completed'], f'{role} incomplete')
        pair = event['pair'][label]
        ranks = [dict(rank=i, device=u.removeprefix('GPU-').replace('-', '').lower(), head_begin=0, head_end=1)
                 for i, u in enumerate(uuids)]
        require(pair['index'] == 0 and pair['ranks'] == ranks, f'wrong {label} mapping {pair}')
        a, b = (s['health']['transfer_statistics'] for s in (old, new))
        delta = b['copied_bytes'] - a['copied_bytes']
        batches = b['completed_batches'] - a['completed_batches']
        require(delta == (size if role == executor else 0) and (batches > 0 if role == executor else batches == 0),
                f'{role} copied {delta} bytes in {batches} batches, expected {size} on {executor}')
        fresh[role] = event
    require(all(fresh['p'][k] == fresh['d'][k] for k in ('request', 'transfer', 'pair')), 'P/D ID mismatch')
    return dict(request_id=fresh['d']['request'], transfer=fresh['d']['transfer'], copied_bytes=size)


def output_report(body, response, steps, transfer):
    tokens = response['token_ids']
    choice, = response['choices']
    require(choice['finish_reason'] == 'length' and len(tokens) == body['max_new_tokens'], 'truncated output')
    require([s['transfer'] for s in steps] == [transfer] * len(tokens)
            and [s['first'] for s in steps] == [True] + [False] * (len(tokens) - 1)
            and [s['input'] for s in steps] == [body['token_ids'][-1], *tokens[:-1]]
            and [s['token_id'] for s in steps] == tokens, 'mismatched D candidate stream')
    return dict(status='PASS', finish_reason=choice['finish_reason'], request=body, text=choice['text'],
                token_ids=tokens, steps=steps)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def run_case(folder, build, devices, model, cfg, refs, row, baseline):
    world, direction = row['d_tp'], row['direction']
    roles = {'p': (1, devices), 'd': (world, devices[1:] + devices[:1])}
    token = uuid.uuid4().hex
    endpoints, logs, workers, outputs = {}, {}, [], []
    row['requests'] = []
    with ExitStack() as stack:
        for role, (tp, visible) in roles.items():
            path, mode = folder / role, row[role]
            prefix = ([sys.executable, str(Path(__file__).resolve()), '--trace-decode', str(path / 'steps.jsonl')]
                      if role == 'd' else None)
            env = dict(FT_PD_TOKEN=token, FT_PD_CORE_LIBRARY=str(build / '_pd_core.so'),
                       FASTLLM_WEIGHT_OFFLOAD_REFERENCE_DIR=str(model.parent / f'tp{tp}'),
                       FASTLLM_WEIGHT_OFFLOAD_CHECK_WEIGHTS=','.join(sorted(refs[tp][0])),
                       FASTLLM_PAGED_EXPERT_AUDIT='1')
            health = service(stack, folder, model, build, role, visible, tp, flags(mode), '', 180,
                             extra_env=env, prefix=prefix)
            endpoints[role] = (path / 'endpoint.txt').read_text()
            if role == 'p':
                model_id = health['model']
            require(health['model'] == model_id, 'different P and D model IDs')
            log, = path.rglob('native.stderr.log')
            logs[role] = log
            ready = json.loads((log.parent / 'ready.json').read_text())
            require(ready['execution'] == 'eager' and len(ready['workers']) == tp, f'{role} backend or TP')
            workers.extend(w['pid'] for w in ready['workers'])
            checks = check_weights(log.read_text(), mode, refs[tp])
            save(path / 'weights.json', checks)
            row[role + '_weight_bytes'] = sum(r['compared_bytes'] for r in checks)
        require(len(set(workers)) == world + 1, f'duplicate workers {workers}')
        row.update(max_abs_error=0.0, mean_abs_error=0.0, failed_elements=0)
        router = start_router(stack, folder, model, endpoints, direction, token)
        before = evidence(endpoints, token, 0, folder / 'before.json')
        steps_path = folder / 'd' / 'steps.jsonl'
        for i, prompt in enumerate(PROMPTS):
            request = dict(GENERATION, token_ids=prompt)
            path = folder / f'request-{i}'
            path.mkdir()
            save(path / 'input.json', request)
            offsets = {k: f.stat().st_size for k, f in logs.items()}
            start = steps_path.stat().st_size if steps_path.is_file() else 0
            try:
                response = rpc(router, '/v1/completions', dict(request, return_token_ids=True, stream=False),
                               token=token, timeout=135)
            except urllib.error.HTTPError as exc:
                raw = exc.read()
                (path / 'error.txt').write_bytes(raw)
                raise RuntimeError(f'HTTP {exc.code} {raw.decode(errors="replace")[:400]}') from exc
            save(path / 'response.json', response)
            require(response['model'] == model_id, 'router selected the wrong model')
            after = evidence(endpoints, token, i + 1, path / 'after.json')
            info = handoff(before, after, direction, devices, world, cfg, len(prompt))
            before = after
            with steps_path.open('rb') as stream:
                stream.seek(start)
                steps = [json.loads(line) for line in stream]
            actual = output_report(request, response, steps, info['transfer'])
            save(path / 'actual.json', actual)
            outputs.append(actual)
            expected = actual if row['variant'] == 'baseline' else baseline[i]
            info.update(compare_generation_top5(actual, expected))
            row['requests'].append(info)
            save(path / 'comparison.json', info)
            for role, log in logs.items():
                with log.open('rb') as stream:
                    stream.seek(offsets[role])
                    trace = stream.read().decode()
                (path / f'{role}.log').write_text(trace)
                ids = prompt if role == 'p' else [s['input'] for s in steps]
                info[role + '_uses'] = verify_reads(trace, row[role], refs[roles[role][0]][0], ids,
                                                   1 if role == 'p' else len(steps))
        for role, log in logs.items():
            calls = len(PROMPTS) * (1 if role == 'p' else GENERATION['max_new_tokens'])
            verify_lifetime(log.read_text(), row[role], refs[roles[role][0]][0], calls)

    for role, log in logs.items():
        code = int((folder / role / 'exit_code').read_text())
        require(code in (0, 143) and json.loads((log.parent / 'shutdown.json').read_text())['shutdown_complete'],
                f'{role} incomplete shutdown exit={code}')
    require(int((folder / 'router' / 'exit_code').read_text()) in (0, 143, -signal.SIGTERM), 'router failed')
    require(len(set(workers)) == world + 1 and all(not Path(f'/proc/{pid}').exists() for pid in workers),
            f'unreaped or duplicated workers {workers}')
    row['workers_reaped'] = True
    require(all(r['status'] == 'PASS' for r in row['requests']), 'generation mismatch')
    return outputs


def matrix(directions, worlds, variants):
    for direction in directions:
        for world in worlds:
            chosen = [c for c in CASES[world] if not variants or c[0] in variants]
            if not chosen:
                continue
            for variant, p, d in CASES[world]:
                if variant != 'baseline' and (variant, p, d) not in chosen:
                    continue
                yield dict(case=f'{direction}_d{world}_{variant}', direction=direction, d_tp=world,
                           variant=variant, p=p, d=d, backend='P/D CUDA Eager', status='FAIL', reason='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    parser.add_argument('--direction', action='append', choices=['pull', 'push'])
    parser.add_argument('--d-tp', type=int, action='append', choices=list(CASES))
    parser.add_argument('--variant', action='append', choices=sorted({c[0] for g in CASES.values() for c in g}))
    parser.add_argument('--devices', help='按物理 UUID 指定 P、D0、D1，默认使用前三张卡')
    args = parser.parse_args()
    cases = list(matrix(dict.fromkeys(args.direction or ('pull', 'push')),
                        dict.fromkeys(args.d_tp or CASES), args.variant))
    if not cases:
        parser.error('empty matrix')
    build = args.build.resolve()
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') +
                                      '_offload_pd_forward_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    print(output, flush=True)
    meta = dict(expected_case_count=len(cases), command=shlex.join([sys.executable, *sys.argv]),
                git=capture(['git', 'rev-parse', 'HEAD']), warmup=0, iterations=1, repeats=1,
                report_title='P/D 实际卸载推理与 CUDA IPC 交接',
                report_description='同方向同 TP 的全显存基线。逐分片内容、逐请求读取、KV 传输、Token 与资源释放。',
                gpu=capture(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version', '--format=csv']),
                cuda=capture(['nvcc', '--version']), execution_complete=False,
                prompts=PROMPTS, generation=GENERATION)
    rows, baselines = [], {}
    try:
        cache = (build / 'CMakeCache.txt').read_text()
        meta['arch'] = re.search(r'^CUDA_ARCH:[^=]+=(.+)$', cache, re.M)[1]
        os.environ['FT_PD_CORE_LIBRARY'] = str(build / '_pd_core.so')
        os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'tools'), os.environ.get('PYTHONPATH', '')])
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        available = capture(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader']).splitlines()
        devices = args.devices.split(',') if args.devices else available[:3]
        require(len(devices) == len(set(devices)) == 3 and set(devices) <= set(available), 'expected 3 distinct GPUs')
        meta['devices'] = devices
        model, cfg, refs = prepare(output)
        meta['config'] = cfg
        for row in cases:
            rows.append(row)
            print(row['case'], 'START', flush=True)
            key = row['direction'], row['d_tp']
            folder = output / row['case']
            folder.mkdir()
            try:
                if row['variant'] != 'baseline':
                    require(key in baselines, 'no successful matching P/D baseline')
                result = run_case(folder, build, devices, model, cfg, refs, row, baselines.get(key))
                if row['variant'] == 'baseline':
                    baselines[key] = result
                row['status'] = 'PASS'
            except Exception as exc:
                row.update(reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
            print(row['case'], row['status'], row['reason'][:350], flush=True)
            save_report(output, rows, meta)
        meta['execution_complete'] = True
    except Exception:
        meta['exception'] = traceback.format_exc()
        print(meta['exception'], file=sys.stderr)
    status = save_report(output, rows, meta)
    print(f'{status} {sum(r["status"] == "PASS" for r in rows)}/{len(cases)}', flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    sys.exit(trace_decode() if sys.argv[1:2] == ['--trace-decode'] else main())
