#!/usr/bin/env python3
"""验证正式 CLI 对显式开关、互斥模式、单位、步长以及单卡分页拓扑的处理。"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import sys
import uuid

from run_process_tp import ROOT, capture, save_report
from fastllm_pytools.util import make_normal_parser
from fastllm_pytools.weight_offload import configuration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    out = parser.parse_args().output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                                                 + '_offload_cli_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    enable = '--enable-cpu-weight-offload'
    gb = '--cpu-offload-gb 20'
    group = '--offload-group-size 4'
    page = '--enable-paged-experts'
    full = 20 << 30
    cases = [
        ('default', '', {}, ''),
        ('switch_only', enable, {}, ''),
        ('zero_without_switch', '--cpu-offload-gb 0', None, enable),
        ('group_without_switch', group, None, enable),
        ('paging_without_switch', page, None, enable),
        ('budget_group', f'{enable} {gb} {group}', None, 'conflicting'),
        ('group_paging', f'{enable} {group} {page}', None, 'conflicting'),
        ('budget_paging', f'{enable} {gb} {page}', None, 'conflicting'),
        ('orphan_filter', f'{enable} --cpu-offload-params experts', None, '--cpu-offload-gb'),
        ('paging_orphan_disk', f'{enable} --paged-experts-enable-disk', None, page),
        ('paging_filter', f'{enable} {page} --cpu-offload-params experts', None, 'conflicting'),
        ('copy_default', f'{enable} {gb}', dict(mode='copy', budget=str(full), params=[]), ''),
        ('filtered_uva', f'{enable} {gb} --cpu-offload-params experts --offload-backend uva',
         dict(mode='uva', budget=str(full), params=['experts']), ''),
        ('oversized_group_count', f'{enable} {group} --offload-num-in-group 5', None, '--offload-num-in-group'),
        ('prefetch_zero', f'{enable} {group} --offload-prefetch-step 0', None, '--offload-prefetch-step'),
        ('group_disabled', f'{enable} --offload-group-size 0', {}, ''),
        ('group_default', f'{enable} {group}', dict(mode='prefetch', group=4, count=1, step=1), ''),
        ('group_explicit', f'{enable} {group} --offload-num-in-group 2 --offload-prefetch-step 3',
         dict(mode='prefetch', group=4, count=2, step=3), ''),
        ('paging_default', f'{enable} {page}', dict(mode='paged', resident='auto', disk=False, context=-1, tokens=-1), ''),
        ('paging_dp', f'{enable} {page} --dp 2', None, 'single GPU'),
        ('paging_tp', f'{enable} {page} --tp 2', None, 'TP=1'),
        ('paging_ep', f'{enable} {page} --attention-dp 2 --ep 2', None, 'single GPU'),
        ('paging_zero_slots', f'{enable} {page} --paged-experts-num-resident 0', None, 'positive integer'),
    ]
    metadata = dict(expected_case_count=len(cases), command=shlex.join([sys.executable, *sys.argv]),
                    gpu='N/A', cuda='N/A', build_cache='N/A', git=capture(['git', 'rev-parse', 'HEAD']),
                    warmup=0, iterations=1, repeats=1, report_title='CPU 权重卸载启动参数')
    rows = []
    for label, flags, expected, message in cases:
        row = dict(case=label, backend='CLI', flags=flags, reason='', status='FAIL')
        try:
            parsed = make_normal_parser('ftllm').parse_args(shlex.split(flags))
            actual = configuration(parsed)
            row['configuration'] = actual
            if expected is None or actual != expected:
                raise AssertionError(f'configuration={actual}, expected={expected or message}')
            row['status'] = 'PASS'
        except ValueError as error:
            row['diagnostic'] = str(error)
            if message and message in str(error):
                row['status'] = 'PASS'
            else:
                row['reason'] = str(error)
        except (Exception, SystemExit) as error:
            row['reason'] = repr(error)
        rows.append(row)
        save_report(out, rows, metadata)
    return int(any(row['status'] != 'PASS' for row in rows))


if __name__ == '__main__':
    sys.exit(main())
