"""服务器命令准备器的纯Python检查；所有编译与原生执行均模拟，禁止启动编译器。"""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('candidate_build', ROOT/'project/pd_test_commands/PD-V62_build_candidates.py')
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


class BuildPreparationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root/'output'
        self.output.mkdir()
        (self.root/'build-process-tp').mkdir()
        self.cache = self.root/'build-process-tp/CMakeCache.txt'
        self.cache.write_text('USE_CUDA:BOOL=ON\nBUILD_PROCESS_TP:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=70\n'
                             'CMAKE_GENERATOR:INTERNAL=Unix Makefiles\nCMAKE_CXX_COMPILER:FILEPATH=/usr/bin/g++\n'
                             'CMAKE_CACHEFILE_DIR:INTERNAL=/old/build\nUSE_NUMAS:BOOL=OFF\n')
        patch = mock.patch.object(build, 'ROOT', self.root)
        patch.start()
        self.addCleanup(patch.stop)

    def test_configure_preserves_arch_and_options_in_isolated_directory(self):
        command, architecture = build.configure_command(self.output)
        self.assertEqual(architecture, '70')
        self.assertIn('-DUSE_NUMAS:BOOL=OFF', command)
        self.assertIn('-DCMAKE_CUDA_ARCHITECTURES:STRING=70', command)
        self.assertEqual(command[command.index('-B')+1], str(self.output/'build'))
        self.assertNotIn('/old/build', ' '.join(command))
        self.assertEqual(self.cache.read_text(), (self.output/'source.CMakeCache.txt').read_text())

    def test_missing_architecture_rejected(self):
        self.cache.write_text(self.cache.read_text().replace('CMAKE_CUDA_ARCHITECTURES:STRING=70\n', ''))
        with self.assertRaisesRegex(RuntimeError, 'ARCHITECTURES'):
            build.configure_command(self.output)

    def test_cpu_only_cache_rejected(self):
        self.cache.write_text(self.cache.read_text().replace('USE_CUDA:BOOL=ON', 'USE_CUDA:BOOL=OFF'))
        with self.assertRaisesRegex(RuntimeError, 'USE_CUDA'):
            build.configure_command(self.output)

    def test_configure_failure_produces_four_formats_and_nonzero(self):
        (self.output/'launch.json').write_text(json.dumps(dict(git='fixture')))
        (self.output/'command.json').write_text('[]')
        process = mock.Mock(pid=42)
        process.wait.return_value = 9
        with mock.patch.object(build, 'clean_revision', return_value='fixture'), \
                mock.patch.object(build, 'capture', return_value='mocked; no compiler'), \
                mock.patch.object(build.subprocess, 'Popen', return_value=process) as launch:
            code = build.execute(self.output)
        self.assertEqual(code, 1)
        self.assertEqual(launch.call_count, 1)
        for suffix in ('md', 'json', 'csv', 'xlsx'):
            self.assertTrue((self.output/('summary.'+suffix)).is_file())
        self.assertEqual(json.loads((self.output/'summary.json').read_text())['cases'][0]['status'], 'FAIL')


if __name__ == '__main__':
    unittest.main()
