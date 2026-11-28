"""正式C++ Router候选转发和缺证据拒绝；HTTP模型桩，不执行GPU推理。"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / 'tools')]
from fastllm_pytools.pd.router import Router
from fastllm_pytools.pd.routing import Registry
from fastllm_pytools.pd.retry import RetryBudget
from check_router import worker
from report import run


def check(pd, kind):
    value = dict(schema='raw_logits_top5_v1', vocab_size=32, token_id=7, selected_logprob=-2.,
                 top5=[dict(token_id=7+i, logprob=-2.-i*.01) for i in range(5)])
    if kind == 'missing':
        value = None
    elif kind == 'wrong_token':
        value['token_id'] = 8
    with ExitStack() as stack:
        target, attempts, cancels = stack.enter_context(worker('d' if pd else 'full', None, candidate=value))
        services = [target]
        if pd:
            source, _, _ = stack.enter_context(worker('p', None))
            services.insert(0, source)
        registry = Registry(policy='round_robin')
        router = Router(registry, services, token='fixture-token', model_id='model', tokenizer=None,
                        model_path=None, attempts=1, timeout=5)
        stack.callback(router.close)
        for _ in range(2):
            for role, url in services:
                router._probe(role, url)
        payload = dict(token_ids=[1, 2], max_new_tokens=1, eos_token_ids=[], return_candidates=True)
        iterator = router.generate(payload, RetryBudget(time.monotonic()+5), live=True)
        events, error = [], None
        try:
            events.extend(iterator)
        except Exception as caught:
            error = caught
        finally:
            iterator.close()
        if kind == 'valid':
            assert error is None and len(events) == 1, repr(error)
            assert events[0]['candidates'] == value, 'native Router lost candidates'
        else:
            assert error is not None and 'candidate evidence' in str(error), repr(error)
            assert not events and cancels, 'invalid candidates leaked output or skipped cleanup'
        assert len(attempts) == 1, 'candidate failure resubmitted inference'
        assert not any(item['inflight'] for item in registry.snapshot()), 'request lease leaked'
        return dict(rejected=error is not None, requests=len(attempts), scope='C++ Router + HTTP stub; no GPU')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cases = [(f"{'pd' if pd else 'full'}_{kind}", lambda pd=pd, kind=kind: check(pd, kind))
             for pd in (False, True) for kind in ('valid', 'missing', 'wrong_token')]
    return run(cases, args.output, backend='production C++ Router + HTTP candidate fixture',
               scope='6 个候选转发/拒绝/资源释放检查；不替代原生生成或KV验收')


if __name__ == '__main__':
    raise SystemExit(main())
