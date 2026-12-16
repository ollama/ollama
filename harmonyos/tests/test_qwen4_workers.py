"""The optional X90 components must be one complete, verified pair."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).resolve().parents[1] / 'tools/build_runtime.py'
spec = importlib.util.spec_from_file_location('worker_runtime', path)
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class Workers(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.payload = self.root / 'payload'
        self.target = self.payload / 'lib/ollama'
        self.target.mkdir(parents=True)
        self.short = 'ollama-qwen4-x90'
        self.long = self.short + '-long'
        self.manifest = self.root / 'qwen4-x90.json'
        self.images = {name: b'\x7fELF\x02\x01\x01'+bytes(9)+b'\x03\x00\xb7\x00'+name.encode()
                       for name in (self.short, self.long)}
        self.write_pair()

    def write_pair(self):
        items = {}
        for name, data in self.images.items():
            (self.root/name).write_bytes(data)
            items[name] = {'sha256': hashlib.sha256(data).hexdigest(),
                           'context': 32768 if name == self.short else 262144}
        self.manifest.write_text(json.dumps({'protocol': 1, 'workers': items}))

    def test_pair_only(self):
        (self.root/'private.gguf').touch()
        (self.root/'private.omc').touch()
        result = runtime.stage_qwen4_workers(self.root, self.payload, 'arm64')
        self.assertEqual(hashlib.sha256(self.manifest.read_bytes()).hexdigest(), result)
        self.assertEqual({p.name: p.read_bytes() for p in self.target.iterdir()}, self.images)
        self.assertEqual((self.payload/'licenses/QWEN4-NOTICES.txt').read_bytes(),
                         (runtime.ADAPTER/'licenses/QWEN4-NOTICES.txt').read_bytes())
        self.assertTrue(all(p.stat().st_mode & 0o111 for p in self.target.iterdir()))

    def test_optional(self):
        self.assertIsNone(runtime.stage_qwen4_workers(None, self.payload, 'x86_64'))
        with self.assertRaises(ValueError):
            runtime.stage_qwen4_workers(self.root, self.payload, 'x86_64')

    def test_no_partial_install(self):
        path = self.root / self.long
        for action in ('missing', 'corrupt', 'wrong arch', 'wrong protocol', 'wrong context', 'link'):
            with self.subTest(action=action):
                self.write_pair()
                if action == 'missing':
                    path.unlink()
                elif action == 'corrupt':
                    path.write_bytes(self.images[self.short])
                elif action == 'wrong arch':
                    original = self.images[self.long]
                    self.images[self.long] = original.replace(b'\xb7', b'\x3e')
                    self.write_pair()
                    self.images[self.long] = original
                elif action == 'link':
                    path.rename(self.root/'other')
                    path.symlink_to('other')
                else:
                    rec = json.loads(self.manifest.read_text())
                    if action == 'wrong protocol':
                        rec['protocol'] += 1
                    else:
                        rec['workers'][self.long]['context'] = 32768
                    self.manifest.write_text(json.dumps(rec))
                with self.assertRaises(ValueError):
                    runtime.stage_qwen4_workers(self.root, self.payload, 'arm64')
                self.assertEqual([], list(self.target.iterdir()))
