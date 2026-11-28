"""服务器后台编译候选接口并运行CPU控制检查；独立产物，不重启或调用已有模型服务。"""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'test/distributed/results'
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'test/distributed')]
from run_process_tp import save_report


def capture(command):
    """/** 只读采集环境；采集失败原样归档，不冒充已取得版本信息。 */"""
    try:
        return subprocess.check_output(command, cwd=ROOT, text=True, stderr=subprocess.STDOUT, timeout=30).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return str(error)


def clean_revision():
    """/** 拒绝编译未提交的跟踪文件，固定源码提交；不删除或暂存用户文件。 */"""
    subprocess.run(['git', 'diff', '--quiet'], cwd=ROOT, check=True)
    subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=ROOT, check=True)
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def configure_command(output):
    """/** 读取已验收构建的工具链和选项，在本次独立目录重建四个CPU协调/控制产物。 */"""
    source = ROOT / 'build-process-tp/CMakeCache.txt'
    text = source.read_text()
    (output / 'source.CMakeCache.txt').write_text(text)
    entries = {}
    for line in text.splitlines():
        match = re.fullmatch(r'([^#/:][^:]*):(BOOL|STRING|FILEPATH|PATH|INTERNAL)=(.*)', line)
        if match:
            entries[match[1]] = (match[2], match[3])
    for key in ('USE_CUDA', 'BUILD_PROCESS_TP'):
        if entries.get(key, ('', ''))[1].upper() not in ('ON', 'YES', 'TRUE', '1'):
            raise RuntimeError('existing CUDA/PD build configuration missing: ' + key)
    if not entries.get('CMAKE_CUDA_ARCHITECTURES', ('', ''))[1]:
        raise RuntimeError('existing build must declare CMAKE_CUDA_ARCHITECTURES')
    flags = []
    exact = {'CMAKE_BUILD_TYPE', 'CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER', 'CMAKE_CUDA_COMPILER',
             'CMAKE_CUDA_HOST_COMPILER', 'CMAKE_CUDA_ARCHITECTURES', 'CMAKE_TOOLCHAIN_FILE',
             'CUDAToolkit_ROOT', 'CUDA_TOOLKIT_ROOT_DIR', 'CMAKE_PREFIX_PATH', 'PY_API', 'UNIT_TEST',
             'CUDA_NO_TENSOR_CORE', 'CUDA_MEM_DEBUG'}
    for key, (kind, value) in entries.items():
        if kind != 'INTERNAL' and (key in exact or key.startswith(('USE_', 'BUILD_', 'FASTLLM_')) or
                                  re.fullmatch(r'CMAKE_(C|CXX|CUDA|EXE_LINKER|SHARED_LINKER|MODULE_LINKER)_FLAGS.*', key)):
            flags.append(f'-D{key}:{kind}={value}')
    flags.append('-DPython3_EXECUTABLE:FILEPATH=' + sys.executable)
    return ['cmake', '-S', str(ROOT), '-B', str(output / 'build'),
            '-G', entries['CMAKE_GENERATOR'][1], *flags], entries['CMAKE_CUDA_ARCHITECTURES'][1]


def execute(output):
    """/** 编译后运行32个采样/候选黄金用例与6个原生Router控制用例；任何故障返回非零。 */"""
    revision = json.loads((output / 'launch.json').read_text())['git']
    metadata = dict(git=revision, command=json.loads((output/'command.json').read_text()),
                    warmup=0, iterations=1, repeats=1, expected_case_count=3,
                    report_title='PD-V62 candidate build and CPU checks',
                    report_description='独立产物；32个CPU采样/候选用例和6个C++ Router桩用例见子报告。未重启服务、未运行GPU生成，不代表PD-V62验收。',
                    gpu=capture(['nvidia-smi','--query-gpu=name,uuid,compute_cap','--format=csv,noheader']),
                    cuda=capture(['nvcc','--version']), architecture='pending cache inspection')
    rows = []
    environment = os.environ.copy()
    environment['FT_PD_CORE_LIBRARY'] = str(output/'build/_pd_core.so')
    environment['PYTHONPATH'] = str(ROOT/'tools') + os.pathsep + environment.get('PYTHONPATH', '')
    environment['LD_LIBRARY_PATH'] = str(output/'build') + os.pathsep + environment.get('LD_LIBRARY_PATH', '')

    def run(name, command, *, check=True):
        (output/(name+'.command.json')).write_text(json.dumps(command, ensure_ascii=False, indent=2)+'\n')
        print(shlex.join(command), flush=True)
        with (output/(name+'.stdout.log')).open('wb') as out, (output/(name+'.stderr.log')).open('wb') as err:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=out, stderr=err)
            (output/(name+'.pid')).write_text(str(process.pid)+'\n')
            code = process.wait()
        (output/(name+'.exit_code')).write_text(str(code)+'\n')
        if code and check:
            raise RuntimeError(f'{name} exit_code={code}; inspect {name}.stderr.log')
        return code

    phase = 'isolated_build'
    try:
        if clean_revision() != revision:
            raise RuntimeError('source commit changed after launch')
        configure, metadata['architecture'] = configure_command(output)
        run('configure', configure)
        run('build', ['cmake','--build',str(output/'build'),'--parallel','4','--target',
                      'fastllm_tp_generate','fastllm_moe_generate','fastllm_pd_core','fastllm_tp_sampling_check'])
        if clean_revision() != revision:
            raise RuntimeError('source changed while compiling')
        products = [output/'build'/name for name in ('fastllm_tp_generate','fastllm_moe_generate','_pd_core.so','fastllm_tp_sampling_check')]
        metadata['products'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in products}
        (output/'artifacts.json').write_text(json.dumps(dict(git=revision, products=metadata['products']),indent=2)+'\n')
        rows.append(dict(case=phase, backend='CMake; isolated coordinator/control products', status='PASS'))

        phase = 'native_sampling_and_candidates'
        sampling_code = run('sampling', [str(output/'build/fastllm_tp_sampling_check'), '--with-candidates'], check=False)
        sampling = json.loads((output/'sampling.stdout.log').read_text())
        sample_rows = sampling['cases']
        (output/'sampling').mkdir()
        sampling_status = save_report(output/'sampling', sample_rows, dict(metadata, expected_case_count=32,
                command=json.loads((output/'sampling.command.json').read_text()), report_title='Native sampling and candidates'))
        if (sampling_code or sampling_status != 'PASS' or sampling['status'] != 'PASS' or
                len({r['case'] for r in sample_rows}) != 32):
            raise RuntimeError('native golden cases incomplete or failed; inspect sampling/summary.md')
        rows.append(dict(case=phase, backend='C++ coordinator golden inputs; no model', status='PASS',
                         detail_report=str(output/'sampling/summary.json')))

        phase = 'native_router_candidates'
        run('router', [sys.executable,str(ROOT/'test/distributed/pd/check_candidates.py'),'--output',str(output/'router')])
        report = json.loads((output/'router/summary.json').read_text())
        if report['status'] != 'PASS' or len(report['cases']) != 6:
            raise RuntimeError('incomplete native Router report')
        if clean_revision() != revision:
            raise RuntimeError('source changed during control checks')
        rows.append(dict(case=phase, backend='C++ Router + HTTP fixture; no model', status='PASS',
                         detail_report=str(output/'router/summary.json')))
    except Exception as error:
        print(f'{phase}: {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        rows.append(dict(case=phase, backend='server build/control checks', status='FAIL', reason=str(error)))
    finally:
        status = save_report(output, rows, metadata)
    return 0 if status == 'PASS' else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--supervise', type=Path)
    parser.add_argument('--execute', type=Path)
    args = parser.parse_args()
    if args.execute:
        return execute(args.execute)
    if args.supervise:
        output = args.supervise
        code = 1
        try:
            process = subprocess.Popen(json.loads((output/'command.json').read_text()), cwd=ROOT)
            (output/'test.pid').write_text(str(process.pid)+'\n')
            code = process.wait()
        finally:
            (output/'exit_code').write_text(str(code)+'\n')
        return code

    os.umask(0o077)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS/'.pd_v62_candidates_build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = sorted(RESULTS.glob('*_pd_v62_candidates_build_*'))
        if previous:
            print('已有本阶段目录，未重复启动：\n'+'\n'.join(map(str, previous)))
            return 0
        revision = clean_revision()
        if not (ROOT/'build-process-tp/CMakeCache.txt').is_file():
            raise RuntimeError('run on the GPU server with its existing build-process-tp/CMakeCache.txt')
        output = RESULTS/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_pd_v62_candidates_build_'+uuid.uuid4().hex[:8])
        output.mkdir()
        command = [sys.executable,str(Path(__file__).resolve()),'--execute',str(output)]
        (output/'command.json').write_text(json.dumps(command,indent=2)+'\n')
        (output/'command.txt').write_text(shlex.join(command)+'\n')
        (output/'launch.json').write_text(json.dumps(dict(git=revision, launcher=[sys.executable,*sys.argv]),indent=2)+'\n')
        with (output/'stdout.log').open('wb') as out, (output/'stderr.log').open('wb') as err:
            process = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--supervise',str(output)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True, pass_fds=(lock.fileno(),))
        (output/'supervisor.pid').write_text(str(process.pid)+'\n')
        print(f'本次目录：{output}\n后台PID：{process.pid}\n完成后查看 exit_code、summary.md 和 stderr.log。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
