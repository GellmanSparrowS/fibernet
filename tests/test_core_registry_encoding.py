"""Registry maintenance preserves UTF-8 metadata under non-UTF-8 locales."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_registry_cli_uses_utf8_and_deterministic_lf(tmp_path):
    script = Path(__file__).resolve().parents[1] / 'scripts/check_core_registry.py'
    if not script.is_file():
        pytest.skip('maintenance script is a checkout-only resource')
    root = tmp_path / 'source'
    (root / 'fibernet').mkdir(parents=True)
    source = b'def sample():\n    return 1\n'
    (root / 'fibernet/example.py').write_bytes(source)
    registry = {'fibernet/example.py': {'purpose': 'β — café — 纤维',
                'status': 'active', 'sha256': 'old', 'symbols': []}}
    (root / 'code_registry.json').write_bytes(json.dumps(registry, ensure_ascii=False).encode('utf-8'))
    env = dict(os.environ, PYTHONUTF8='0', PYTHONCOERCECLOCALE='0', LC_ALL='C')
    output = tmp_path / 'registry.json'
    receipt = tmp_path / 'receipt.json'
    subprocess.run([sys.executable, str(script), str(root), '--output', str(output),
                    '--receipt', str(receipt)], env=env, check=True, capture_output=True)
    new = output.read_bytes()
    assert b'\r\n' not in new and new.endswith(b'\n')
    assert json.loads(new)['fibernet/example.py'] == {
        **registry['fibernet/example.py'], 'sha256': hashlib.sha256(source).hexdigest(),
        'symbols': ['sample']}
    (root / 'code_registry.json').write_bytes(new)
    result = subprocess.run([sys.executable, str(script), str(root), '--check'],
                            env=env, check=True, capture_output=True)
    assert json.loads(result.stdout) == {'different_records': [], 'current': True}
