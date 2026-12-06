"""Update the library code inventory while preserving curated notes.

Run: python scripts/update_code_registry.py [--api-graph]
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath


class CodeRegistry:
    FOLDERS = ('fibernet', 'tests', 'scripts', 'examples', 'benchmarks',
               'manuscript')

    def __init__(self, root=None):
        self.root = Path(root or Path(__file__).resolve().parents[1])

    def _api_graph_sources(self):
        overlay = json.loads((self.root / 'docs/api/navigation-overlay.json')
                             .read_text(encoding='utf-8'))
        nodes = overlay.get('nodes')
        if (overlay.get('canonicalRegistry') != 'code_registry.json'
                or not isinstance(nodes, list) or not nodes):
            raise ValueError('Expected a nonempty API graph overlay for code_registry.json')
        package = (self.root / 'fibernet').resolve()
        if package != self.root.resolve() / 'fibernet':
            raise ValueError('Expected a local fibernet package directory')
        keys = set()
        for node in nodes:
            key = node.get('registryKey') if isinstance(node, dict) else None
            if not isinstance(key, str) or '\\' in key or ':' in key:
                raise ValueError(f'Invalid API graph source {key!r}')
            rel = PurePosixPath(key)
            if (rel.as_posix() != key or len(rel.parts) < 2 or rel.parts[0] != 'fibernet'
                    or '..' in rel.parts or rel.suffix != '.py'):
                raise ValueError(f'Invalid API graph source {key!r}')
            file = self.root / key
            if not file.is_file() or file.resolve() != self.root.resolve() / key:
                raise ValueError(f'API graph source is missing or not a local file: {key}')
            keys.add(key)
        return sorted(keys)

    def update(self, *, api_graph=False):
        path = self.root / 'code_registry.json'
        entries = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        found = set()
        if api_graph:
            files = (self.root / key for key in self._api_graph_sources())
        else:
            files = (file for folder in self.FOLDERS
                     for file in sorted((self.root / folder).rglob('*.py'))
                     if '__pycache__' not in file.parts)
        for file in files:
            key = file.relative_to(self.root).as_posix()
            found.add(key)
            raw = file.read_bytes()
            tree = ast.parse(raw.decode('utf-8-sig'))
            entry = entries.setdefault(key, {})
            doc = ast.get_docstring(tree) or ''
            entry.setdefault('purpose', doc.splitlines()[0] if doc else file.stem)
            entry['status'] = 'archived' if '_archived' in file.parts else 'active'
            entry['symbols'] = [node.name for node in tree.body
                                if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                                                     ast.AsyncFunctionDef))]
            entry['sha256'] = hashlib.sha256(raw).hexdigest()
        if not api_graph:
            for key in entries.keys() - found:
                entries[key]['status'] = 'removed'
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=1) + '\n',
                       encoding='utf-8')
        tmp.replace(path)
        if api_graph:
            print('[code_registry] refreshed %d API graph source files' % len(found))
        else:
            print('[code_registry] indexed %d files' % len(found))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api-graph', action='store_true',
                        help='Refresh only files selected by the public API graph overlay.')
    CodeRegistry().update(api_graph=parser.parse_args().api_graph)
