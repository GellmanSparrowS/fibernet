"""Exercise full and scoped registry updates through the maintenance CLI."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'update_code_registry.py'
SOURCE = b'"""New description."""\n\nclass Model:\n    pass\n\nasync def solve():\n    pass\n'


class ScopedRegistryUpdates(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        (self.root / 'fibernet').mkdir()
        (self.root / 'fibernet/model.py').write_bytes(SOURCE)
        (self.root / 'fibernet/unlisted.py').write_bytes(b'def helper(): pass\n')
        (self.root / 'scripts').mkdir()
        (self.root / 'scripts/update_code_registry.py').write_bytes(SCRIPT.read_bytes())
        (self.root / 'docs/api').mkdir(parents=True)
        self.overlay('fibernet/model.py', 'fibernet/model.py')
        self.preserved = {'purpose': 'Independent record', 'status': 'active',
                          'symbols': ['older'], 'sha256': '0' * 64}
        self.registry = self.root / 'code_registry.json'
        self.registry.write_text(json.dumps({
            'fibernet/model.py': {'purpose': 'Curated model description', 'notes': 'retain'},
            'fibernet/unlisted.py': dict(self.preserved),
            'tests/no-longer-present.py': dict(self.preserved),
        }), encoding='utf-8')

    def overlay(self, *keys):
        (self.root / 'docs/api/navigation-overlay.json').write_text(json.dumps({
            'canonicalRegistry': 'code_registry.json',
            'nodes': [{'registryKey': key} for key in keys],
        }), encoding='utf-8')

    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, str(self.root / 'scripts/update_code_registry.py'), *args],
            cwd=self.root, capture_output=True, text=True, encoding='utf-8', timeout=10,
        )

    def test_only_graph_owned_sources_are_refreshed(self):
        result = self.invoke('--api-graph')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(self.registry.read_bytes())
        self.assertEqual(data['fibernet/model.py'], {
            'purpose': 'Curated model description', 'notes': 'retain',
            'status': 'active', 'symbols': ['Model', 'solve'],
            'sha256': hashlib.sha256(SOURCE).hexdigest(),
        })
        self.assertEqual(data['fibernet/unlisted.py'], self.preserved)
        self.assertEqual(data['tests/no-longer-present.py'], self.preserved)
        previous = self.registry.read_bytes()
        again = self.invoke('--api-graph')
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(self.registry.read_bytes(), previous)

    def test_bad_graph_sources_do_not_partially_write(self):
        initial = self.registry.read_bytes()
        for key in ('fibernet/absent.py', 'fibernet/../scripts/update_code_registry.py',
                    'fibernet//model.py', 'scripts/update_code_registry.py'):
            with self.subTest(key=key):
                self.overlay('fibernet/model.py', key)
                result = self.invoke('--api-graph')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('API graph source', result.stderr)
                self.assertEqual(self.registry.read_bytes(), initial)
        self.overlay('fibernet/model.py', 'fibernet/unlisted.py')
        (self.root / 'fibernet/unlisted.py').write_bytes(b'def helper(\n')
        failed = self.invoke('--api-graph')
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn('SyntaxError', failed.stderr)
        self.assertEqual(self.registry.read_bytes(), initial)

    def test_full_scan_keeps_original_removed_record_policy(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(self.registry.read_bytes())
        self.assertEqual(data['fibernet/unlisted.py']['symbols'], ['helper'])
        self.assertEqual(data['tests/no-longer-present.py']['status'], 'removed')
