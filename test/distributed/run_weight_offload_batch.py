#!/usr/bin/env python3
"""通过线程模型的正式生成入口验证单卡 Decode 合批、Prefill 分块与实际搬运字节数。"""

import argparse
import ctypes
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

from generation_alignment import compare_generation_all, validate_output
from run_process_tp import ROOT, capture, case_process, save_report, wait_case
from fastllm_pytools.util import make_normal_llm_model, make_normal_parser

WEIGHT = 'model.layers.3.mlp.gateup_proj.weight'
GIB_WEIGHT = 'model.layers.0.mlp.gateup_proj.weight'
GIB = 1 << 30
SHAPES = ('decode_batch', 'decode_serial', 'prefill_whole', 'prefill_chunks')


def gib_config():
    """/** 两层独立的 FP16 Gate/Up 融合权重均为 [131072,4096]，每层恰好 1 GiB。 */"""
    from run_weight_offload_capacity import model_config, rank_sizes
    cfg = dict(model_config(1, 'pool'), architectures=['Qwen3ForCausalLM'], torch_dtype='float16',
               num_attention_heads=32, num_key_value_heads=8, head_dim=128, intermediate_size=65536,
               max_position_embeddings=4096, eos_token_id=[])
    if rank_sizes(cfg, 1)[GIB_WEIGHT] != GIB:
        raise AssertionError('invalid 1 GiB configuration')
    return cfg


def generate(args):
    if args.gib:
        tools = args.build.resolve() / 'tools'
        sys.path.insert(0, str(tools))
        from ftllm.llm import fastllm_lib
        if Path(fastllm_lib._name).resolve() != (tools / 'ftllm/libfastllm_tools.so').resolve():
            raise RuntimeError(f'unexpected thread library {fastllm_lib._name}')
        print('thread library', fastllm_lib._name, flush=True)
    else:
        from fastllm_pytools.llm import fastllm_lib
    decode = args.shape.startswith('decode')
    batched = args.shape == 'decode_batch'
    config = json.loads((args.model / 'config.json').read_text())
    if args.gib and config != gib_config():
        raise ValueError('unexpected 1 GiB fixture')
    if not args.gib and (config['num_hidden_layers'] < 8 or config['vocab_size'] < 17):
        raise ValueError('requires dense Qwen3 with at least eight layers and seventeen vocabulary entries')
    flags = [str(args.model), '--tp-backend', 'thread', '--dtype', 'float16', '--atype', 'float16',
             '--device', 'cuda:0', '--cuda_embedding', '--max_batch', '8' if batched else '1',
             '--chunked_prefill_size', '256' if args.shape == 'prefill_chunks' else '1024',
             '--prefix-cache', 'false']
    if args.gib:
        flags += ['--tokens', '4096']
    if args.mode == 'copy':
        flags += ['--enable-cpu-weight-offload', '--cpu-offload-gb', '20',
                  '--cpu-offload-params', GIB_WEIGHT if args.gib else WEIGHT]
    if args.mode == 'prefetch':
        flags += ['--enable-cpu-weight-offload', '--offload-group-size', '1' if args.gib else '4']
        if args.gib:
            flags += ['--offload-num-in-group', '1', '--offload-prefetch-step', '1']
    (args.result.parent / 'flags.json').write_text(json.dumps(flags))
    model = make_normal_llm_model(make_normal_parser('batch reuse').parse_args(flags))
    try:
        print('[offload-batch] requests begin', file=sys.stderr, flush=True)
        prompts = [[3, i+4] for i in range(8)] if decode else [[3 + i % 13 for i in range(1024)]]
        length = 2 if decode else 1
        reports = []
        for group in ([prompts] if batched else [[prompt] for prompt in prompts]):
            handles = []
            for prompt in group:
                data = (ctypes.c_int * len(prompt))(*prompt)
                handle = fastllm_lib.launch_response_llm_model(model.model, len(prompt), data, length, length,
                                                              False, 1.0, 0, 0.0, 1.0, True, 0, None)
                if handle < 0:
                    raise RuntimeError(f'request admission failed: {handle}')
                handles.append(handle)
            for handle, prompt in zip(handles, group):
                ids, steps = [], []
                buffer = (ctypes.c_float * config['vocab_size'])()
                while True:
                    # 空 logits 不能沿用前一步数据获得通过。
                    ctypes.memset(buffer, 255, ctypes.sizeof(buffer))
                    token = fastllm_lib.fetch_response_logits_llm_model(model.model, handle, buffer)
                    if token == -1:
                        break
                    if not 0 <= token < len(buffer) or len(ids) == length or not all(map(math.isfinite, buffer)):
                        raise AssertionError('invalid generated token or incomplete logits')
                    ids.append(token)
                    steps.append(dict(token_id=token, logits=list(buffer)))
                if len(ids) != length:
                    raise AssertionError(f'expected {length} generated tokens, got {ids}')
                request = dict(token_ids=prompt, max_new_tokens=length, temperature=0, top_k=0,
                               top_p=1, eos_token_ids=[])
                reports.append(dict(request=request, status='PASS', finish_reason='length', token_ids=ids,
                                    steps=steps, text=(model.hf_tokenizer.decode(ids) if model.hf_tokenizer else
                                                       b''.join(model.tokenizer_decode_token(t) for t in ids).decode(
                                                           'utf-8', errors='replace'))))
        args.result.write_text(json.dumps(reports))
    finally:
        model.release_memory()


def check_transfers(log, shape, weight=WEIGHT):
    size = re.search(r'event=host name=' + re.escape(weight) + r' bytes=(\d+)', log)
    if not size:
        raise AssertionError('target weight is absent from CPU')
    draws = []
    pending = None
    current = None
    actual = []
    for line in log.splitlines():
        if '[offload-batch] requests begin' in line:
            draws.clear()
            actual.clear()
            current = None
            continue
        boundary = re.search(r'\[weight-forward\] batch=(\d+) tokens=(\d+)', line)
        if boundary:
            current = (int(boundary[1]), int(boundary[2]))
            actual.append(current)
        event = re.search(r'event=(use|h2d) name=' + re.escape(weight) + r' bytes=(\d+) ptr=(\S+)', line)
        if event:
            key = (int(event[2]), event[3])
            if event[1] == 'h2d':
                if pending is not None:
                    raise AssertionError('duplicate copy before consumption')
                pending = key
            elif key != pending:
                raise AssertionError('weight use has no matching transfer')
            else:
                pending = None
                if current is not None:
                    draws.append((current, key[0]))
    target, count = {'decode_batch': ((8, 8), 1), 'decode_serial': ((1, 1), 8),
                     'prefill_whole': ((1, 1024), 1), 'prefill_chunks': ((1, 256), 4)}[shape]
    if actual.count(target) != count:
        raise AssertionError(f'{shape}: expected {count} forwards of shape {target}, saw {actual}')
    selected = [bytes_ for batch, bytes_ in draws if batch == target]
    if selected != [int(size[1])] * count:
        raise AssertionError(f'{shape}: unexpected transfer sizes {selected}')
    return sum(selected)


def check_gib(log, shape, mode):
    """/**
     * 按实际前向核对两层权重的搬入与读取，预取槽在第二层结束后再次装入第一层。
     * @param log 含预热、请求分界和实际前向的线程记录。
     * @param shape 本次 Decode 或 Prefill 形状。
     * @param mode 全显存基线、普通复制或单槽预取。
     * @return 仅统计目标前向消费的第一层权重字节数，排除下一轮预取。
     */"""
    from run_weight_offload_capacity import rank_records, require
    _, active = log.split('[offload-batch] requests begin')
    if mode == 'baseline':
        require(not rank_records(log, 0) and '[weight-forward]' not in log, 'baseline offloaded')
        return 0

    names = [GIB_WEIGHT, GIB_WEIGHT.replace('.0.', '.1.')] if mode == 'prefetch' else [GIB_WEIGHT]
    hosts, pointers = [], set()
    for kind, item in rank_records(log, 0):
        if kind != 'offload' or item['name'] not in names:
            continue
        require(item['mode'] == mode and int(item['bytes']) == GIB and int(item['ptr'], 16) > 0, item)
        if item['event'] == 'host':
            hosts.append(item['name'])
        else:
            pointers.add(item['ptr'])
    require(sorted(hosts) == names, f'wrong host weights {hosts}')
    if mode == 'prefetch':
        require(len(pointers) == 1, f'expected one shared GPU address, saw {pointers}')
        check_transfers(log, shape, names[1])
    for block in active.split('[weight-forward]')[1:]:
        actual = [(item['event'], names.index(item['name'])) for kind, item in rank_records(block, 0)
                  if kind == 'offload' and item['name'] in names]
        expected = ([('h2d', 0), ('use', 0)] if mode == 'copy' else
                    [('use', 0), ('h2d', 1), ('use', 1), ('h2d', 0)])
        require(actual == expected, f'{block.splitlines()[0]}: wrong order {actual}')
    return check_transfers(log, shape, names[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='本地未量化稠密 Qwen3 HF checkpoint')
    parser.add_argument('--gib', action='store_true', help='自动生成两层各 1 GiB 融合权重的模型')
    parser.add_argument('--build', type=Path, help='包含线程推理库的构建目录')
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    parser.add_argument('--mode', choices=('baseline', 'copy', 'prefetch'))
    parser.add_argument('--shape', choices=SHAPES)
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    if args.gib and (not args.build or (args.model and not args.mode)):
        parser.error('--gib requires --build and generates its own model')
    if not args.model and (not args.gib or args.mode):
        parser.error('missing --model')
    if args.mode:
        generate(args)
        return 0
    root = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                    + '_offload_batch_' + uuid.uuid4().hex[:8])
    root.mkdir(parents=True)
    print(root, flush=True)
    rows = []
    metadata = dict(expected_case_count=12, command=shlex.join([sys.executable, *sys.argv]),
                    git=capture(['git', 'rev-parse', 'HEAD']), cuda=capture(['nvcc', '--version']),
                    gpu=capture(['nvidia-smi', '--query-gpu=name,uuid', '--format=csv,noheader']),
                    warmup='model default', iterations=1, repeats=1, report_title='线程 Eager 批内权重复用')
    if args.gib:
        try:
            from run_weight_offload_capacity import SEED, save_tokenizer, write_model
            cache = (args.build / 'CMakeCache.txt').read_text()
            metadata.update(arch=re.search(r'^CUDA_ARCH:[^=]+=(.+)$', cache, re.M)[1], seed=SEED,
                            config=gib_config(), report_title='线程 Eager 单张量 1 GiB 批内权重复用')
            args.model = root / 'model'
            write_model(args.model, metadata['config'])
            save_tokenizer(args.model, metadata['config'])
        except Exception:
            metadata['exception'] = traceback.format_exc()
            save_report(root, rows, metadata)
            raise
    for shape in SHAPES:
        baseline = None
        for mode in ('baseline', 'copy', 'prefetch'):
            name = f'{shape}_{mode}'
            row = dict(case=name, backend='thread Eager', status='FAIL', reason='')
            rows.append(row)
            folder = root / name
            folder.mkdir()
            command = [sys.executable, str(Path(__file__).resolve()), '--model', str(args.model.resolve()),
                       '--mode', mode, '--shape', shape, '--result', str(folder / 'outputs.json')]
            if args.gib:
                command += ['--gib', '--build', str(args.build.resolve())]
                row.update(weight_bytes=GIB, model='Qwen3-1GiB', dtype='FP16')
            row['command'] = shlex.join(command)
            (folder / 'command.txt').write_text(row['command'])
            print(name, 'START', flush=True)
            errors = []
            try:
                env = dict(os.environ, FASTLLM_WEIGHT_OFFLOAD_TRACE='1', FASTLLM_CUDA_GRAPH='0')
                with (folder / 'stdout').open('wb') as stdout, (folder / 'stderr').open('wb') as stderr:
                    with case_process(command, stdout=stdout, stderr=stderr, env=env) as child:
                        (folder / 'pid').write_text(str(child.pid))
                        code = wait_case(child, 1800)
                        (folder / 'exit_code').write_text(str(code))
                if code:
                    raise RuntimeError(f'worker exited {code}, see {folder / "stderr"}')
                for stream in ('stdout', 'stderr'):
                    failure = re.search(r'CUDA error = [1-9]\d*.*|cudaErrorIllegalAddress.*',
                                        (folder / stream).read_text(errors='replace'))
                    if failure:
                        raise RuntimeError(f'{stream}: {failure[0]}')

                # 搬运与生成独立取证，任一失败都不能放行。
                if mode != 'baseline' or args.gib:
                    try:
                        log = (folder / 'stderr').read_text()
                        row['consumed_h2d_bytes'] = (check_gib(log, shape, mode) if args.gib
                                                     else check_transfers(log, shape))
                    except Exception as error:
                        errors.append(f'transfer: {type(error).__name__}: {error}')

                reports = json.loads((folder / 'outputs.json').read_text())
                expected = 8 if shape.startswith('decode') else 1
                if len(reports) != expected:
                    raise AssertionError(f'expected {expected} requests, got {len(reports)}')
                reference = reports if mode == 'baseline' else baseline
                if reference is None:
                    for report in reports:
                        validate_output(report, 5)
                    raise AssertionError(f'cannot compare against failed {shape}_baseline')

                row['requests'] = [compare_generation_all(actual, ref) for actual, ref in zip(reports, reference)]
                if any(r['status'] != 'PASS' for r in row['requests']):
                    raise AssertionError('generation mismatch')
                if mode == 'baseline':
                    baseline = reports
            except Exception as error:
                errors.append(f'{type(error).__name__}: {error}')
            row['reason'] = ' | '.join(errors)
            if not errors:
                row['status'] = 'PASS'
            print(name, row['status'], row['reason'][:300], flush=True)
            save_report(root, rows, metadata)
    status = save_report(root, rows, metadata)
    print(f'{status} {sum(r["status"] == "PASS" for r in rows)}/12', flush=True)
    return int(status != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
