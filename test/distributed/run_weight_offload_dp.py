#!/usr/bin/env python3
"""在四张可见 GPU 上通过模型工厂验证 DP4 和 DP2×TP2 卸载的副本隔离及生成结果。"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys
import uuid

from generation_alignment import compare_generation_top5
from run_process_tp import ROOT, capture, save_report
from run_qwen3_prefill import make_model
from run_weight_offload import ENABLE, check_dense_ranks
from fastllm_pytools.util import make_normal_llm_model, make_normal_parser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    cli = parser.parse_args()
    build = cli.build.resolve()
    directory = cli.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                        + '_offload_dp_' + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    model = directory / 'dense'
    config, weights = make_model(model, dict(layers=8, heads=8, kv=4, head_dim=8, hidden=64))
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    vocab = {f'w{i}': i for i in range(config['vocab_size'])}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token='w0')),
                                        unk_token='w0')
    tokenizer.save_pretrained(model)
    os.environ['FASTLLM_WEIGHT_OFFLOAD_TRACE'] = '1'
    modes = [('baseline', []), ('copy', ['--cpu-offload-gb', '20']),
             ('uva', ['--cpu-offload-gb', '20', '--offload-backend', 'uva']),
             ('prefetch', ['--offload-group-size', '4'])]
    metadata = dict(expected_case_count=len(modes) * 2, git=capture(['git', 'rev-parse', 'HEAD']),
                    command=shlex.join([sys.executable, *sys.argv]), warmup=0, repeats=1, iterations=1,
                    gpu=capture(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader']),
                    cuda=capture(['nvcc', '--version']), report_title='普通 DP 与混合 DP/TP 卸载',
                    build_cache=(build / 'CMakeCache.txt').read_text() if (build / 'CMakeCache.txt').exists() else None)
    rows = []
    for dp, tp in ((4, 1), (2, 2)):
        baseline = {}
        for mode, flags in modes:
            label = f'dp{dp}_tp{tp}_{mode}'
            row = dict(case=label, backend='CUDA Eager', status='FAIL', reason='')
            rows.append(row)
            try:
                opts = make_normal_parser(label).parse_args([
                    str(model), '--dp', str(dp), '--tp', str(tp), '--tp-backend', 'process',
                    '--dp-routing', 'round_robin', '--tp-binary', str(build / 'fastllm_tp_generate'),
                    '--tp-worker', str(build / 'fastllm_tp_worker'), '--tp-output', str(directory / label),
                    *([ENABLE] + flags if flags else [])])
                with make_normal_llm_model(opts) as pool:
                    row['requests'] = []
                    assigned = set()
                    for i in range(dp):
                        request = dict(token_ids=[1, i + 2], max_new_tokens=3, temperature=0, top_k=0, top_p=1,
                                       seed=0, eos_token_ids=[], trace_top5=True)
                        report = pool.generate(request)
                        rank = report['dp_rank']
                        report['text'] = tokenizer.decode(report['token_ids'], clean_up_tokenization_spaces=False)
                        (pool.output / f'offload-request-{i}.json').write_text(json.dumps(report))
                        if not flags:
                            baseline[i] = report
                        result = compare_generation_top5(report, baseline[i])
                        row['requests'].append(dict(dp_rank=rank, **result))
                        if rank != baseline[i]['dp_rank'] or result['status'] != 'PASS':
                            raise AssertionError(f'request={i} dp_rank={rank} reference mismatch')
                        assigned.add(rank)
                    if assigned != set(range(dp)) or len(pool.ready['workers']) != dp * tp:
                        raise AssertionError(f'incomplete rank coverage: {assigned}')
                    if flags:
                        for replica in pool.replicas:
                            log = (replica.session.output / 'native.stderr.log').read_text()
                            check_dense_ranks(log, mode, config, weights, tp)
                row['status'] = 'PASS'
            except Exception as error:
                row['reason'] = f'{type(error).__name__}: {error}'
            save_report(directory, rows, metadata)
    return int(any(row['status'] != 'PASS' for row in rows))


if __name__ == '__main__':
    sys.exit(main())
