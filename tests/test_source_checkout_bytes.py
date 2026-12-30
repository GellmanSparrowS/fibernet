"""Byte-sealed sources keep their Git bytes even in CRLF-oriented checkouts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = (
    'fibernet/_json.py',
    'tests/fixtures/release_input_contract_v1/easy_json_delta.json',
    'tests/fixtures/release_input_contract_v1/api_json_delta.json',
    'tests/fixtures/release_input_contract_v1/api_vtp_fields_delta.json',
    'tests/fixtures/release_input_contract_v1/api_metamaterial_legacy_delta.json',
    'tests/fixtures/release_input_contract_v1/easy_batch_input_delta.json',
    'tests/fixtures/release_input_contract_v1/easy_output_collision_delta.json',
    'tests/fixtures/release_input_contract_v1/easy_training_csv_delta.json',
    'tests/fixtures/release_input_contract_v1/easy_training_csv_entry_delta.json',
    'tests/fixtures/legacy_analysis_v1/api_delta.json',
    'tests/fixtures/deformed_transport_preparation_v1/arithmetic_reference.py.txt',
    'tests/fixtures/deformed_transport_preparation_v1/planar_golden.json',
    'tests/fixtures/saved_electrothermal_v1/axial_chain.json.gz.b64',
    'tests/fixtures/saved_electrothermal_v1/planar_network.json.gz.b64',
    'fibernet/core/structure_graph.py',
    'fibernet/__init__.py',
    'fibernet/sim/__init__.py',
    'fibernet/sim/saved_temperature.py',
    'fibernet/sim/thermoelastic.py',
    'fibernet/sim/_thermoelastic.py',
    'tests/fixtures/optional_facades_v2/sim_thermoelastic.py.txt',
    'tests/fixtures/optional_facades_v2/sim_lammps_capabilities_delta.json',
    'tests/fixtures/optional_facades_v2/root_fiber_network_profile_delta.json',
    'tests/fixtures/optional_facades_v2/root.py.txt',
    'tests/fixtures/optional_facades_v2/sim.py.txt',
    'tests/fixtures/optional_facades_v2/sim_nodal_controls.py.txt',
    'tests/fixtures/optional_facades_v2/sim_prior.py.txt',
    'adapters/mcp/tests/fixtures/provenance_v1_outputs.json',
    'fibernet/easy.py',
    'tests/fixtures/easy_rl_failure_v1/easy.py.txt',
    'tests/fixtures/taichi_geometry_policy_v1/easy_delta.json',
    'tests/fixtures/taichi_geometry_policy_v1/accelerated_delta.json',
    'fibernet/api.py',
    'tests/fixtures/public_api_contract_v2/fibernet/__init__.py.txt',
    'tests/fixtures/public_api_contract_v2/fibernet/easy.py.txt',
    'tests/fixtures/public_api_contract_v2/fibernet/api.py.txt',
    'tests/fixtures/public_api_contract_v2/fibernet/sim/accelerated.py.txt',
    'fibernet/sim/accelerated.py',
    'tests/fixtures/api_p0_contract_v1/accelerated_delta.json',
    'tests/fixtures/api_p0_contract_v1/easy_delta.json',
    'tests/fixtures/api_018_contract_v1/accelerated_delta.json',
    'tests/fixtures/api_spring_bool_compat_v1/accelerated_delta.json',
    'tests/fixtures/api_149_contract_v1/accelerated_delta.json',
    'tests/fixtures/api_p1_contract_v1/accelerated_delta.json',
    'tests/fixtures/api_p1_contract_v1/easy_delta.json',
    'tests/fixtures/api_easy_json_record_v1/easy_delta.json',
    'tests/fixtures/api_audit_20261229_v1/easy_delta.json',
    'tests/fixtures/api_audit_20261229_p1_v1/source_delta.json',
    'tests/fixtures/api_audit_fem_20261230_v1/easy_delta.json',
    'tests/fixtures/api_audit_fem_20261230_v1/api_delta.json',
    'tests/fixtures/result_processing_v1/accelerated_delta.json',
    'tests/fixtures/compute_detailed_validation_v1/accelerated_delta.json',
    'fibernet/integrations/_lammps_cg.py',
    'tests/fixtures/lammps_cg_fiber_only_acceptance.json',
    'tests/fixtures/lammps_cg_crosslinked_observations.json',
    'fibernet/sim/_energy_accounting.py',
    'fibernet/viz/__init__.py',
    'tests/fixtures/observer_prior71_accelerated.txt',
)
CORE_MANIFEST = json.loads(
    (ROOT / 'adapters/mcp/src/fibernet_mcp/core_manifest.json').read_text(
        encoding='utf-8'
    )
)
PROTECTED = tuple(dict.fromkeys(
    (*PROTECTED, *('fibernet/' + name for name in CORE_MANIFEST))
))

# Only bounded, explicit bulk staging has a larger I/O allowance. These are
# harness limits, not process-tree or whole-test wall-clock guarantees.
GIT_TIMEOUT_SECONDS = 15
BULK_ADD_TIMEOUT_SECONDS = 60
BULK_ADD_MAX_FILES = 300
CHECKOUT_STAGE_TARGET_FILES = 96
BULK_ADD_MAX_BYTES = 5 * 1024 * 1024
# The complete protected fixture grows independently of each Git invocation.
CHECKOUT_STAGE_MAX_BYTES = 6 * 1024 * 1024
DIAGNOSTIC_TAIL_CHARS = 4096

def _protected_checkout_groups():
    """Partition the growing complete inventory into bounded disposable repos.
    No path is omitted and the per-repo/process safety limits stay fixed.
    """
    groups=[];current=[];total=0
    target_bytes=CHECKOUT_STAGE_MAX_BYTES//2
    for name in PROTECTED:
        size=(ROOT/name).stat().st_size
        if size>target_bytes:raise ValueError('one protected source exceeds fixture partition budget')
        if current and (total+size>target_bytes or len(current)>=240):
            groups.append(tuple(current));current=[];total=0
        current.append(name);total+=size
    if current:groups.append(tuple(current))
    return tuple(groups)

CHECKOUT_GROUPS=_protected_checkout_groups()


def _staging_size(repo, names):
    if not names or len(names) > BULK_ADD_MAX_FILES:
        raise ValueError('bulk staging requires 1 to 300 explicit files')
    seen = set()
    total = 0
    for name in names:
        # Guard this fixed test-owned inventory: relative literal names, no
        # traversal/pathspec syntax or NUL/CR/LF. This is not a complete
        # Windows filename or filesystem-alias validator.
        if (not isinstance(name, str) or not name or
                any(char in name for char in '\\:*?[]\x00\r\n') or
                any(part in ('', '.', '..') or part.endswith(('.', ' '))
                    for part in name.split('/'))):
            raise ValueError('bulk staging requires literal relative file paths')
        key = name.casefold()
        if key in seen:
            raise ValueError('duplicate bulk staging path')
        seen.add(key)
        target = repo
        for part in name.split('/'):
            target = target / part
            if target.is_symlink():
                raise ValueError('bulk staging does not accept symlinks')
        if not target.is_file():
            raise ValueError('bulk staging requires existing regular files')
        try:
            target.resolve().relative_to(repo.resolve())
        except ValueError:
            raise ValueError('bulk staging path escapes temporary repository')
        total += target.stat().st_size
        if total > BULK_ADD_MAX_BYTES:
            raise ValueError('bulk staging exceeds 5 MiB')
    return total


def _diagnostic_tail(value):
    # TimeoutExpired output may be bytes even with text=True. Escape controls
    # and bound the rendered tail, rather than dumping file contents or argv.
    return ascii((value or '')[-DIAGNOSTIC_TAIL_CHARS:])[-DIAGNOSTIC_TAIL_CHARS:]


def _git(repo, env, autocrlf, *args):
    timeout = GIT_TIMEOUT_SECONDS
    staged_bytes = None
    if args and args[0] == 'add':
        if len(args) < 3 or args[1] != '--':
            raise ValueError('bulk staging requires add -- with explicit files')
        staged_bytes = _staging_size(repo, args[2:])
        timeout = BULK_ADD_TIMEOUT_SECONDS
    started = time.monotonic()
    try:
        return subprocess.run(
            ['git', '-c', 'core.autocrlf=' + autocrlf,
             '-c', 'core.safecrlf=false', '-c', 'core.attributesFile=' + os.devnull,
             *args], cwd=repo, env=env,
            check=True, capture_output=True, text=True, encoding='utf-8',
            timeout=timeout,
        ).stdout
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
        # subprocess.run handles the direct child before raising. Do not retry,
        # remove index.lock, or continue checkout on a partially staged index.
        # Failure to report diagnostics must not replace the original error.
        try:
            print('git failure: phase={} autocrlf={} files={} bytes={} '
                  'budget={}s elapsed={:.3f}s repo={} index_lock={}'.format(
                      args[0] if args else '<none>', autocrlf,
                      len(args) - 2 if staged_bytes is not None else None,
                      staged_bytes, timeout, time.monotonic() - started,
                      ascii(str(repo))[-1024:], (repo / '.git/index.lock').exists()))
            print('stdout_tail=' + _diagnostic_tail(error.stdout))
            print('stderr_tail=' + _diagnostic_tail(error.stderr))
        except Exception:
            pass
        raise


def _stage_checkout_inventory(repo, git, names):
    # This is one disposable fixture, not an atomic staging transaction.
    # Keep the total byte limit, preflight every batch before writing the
    # index, then stop on the first Git failure (before deleting any copy).
    if not 1 <= len(names) <= 2 * BULK_ADD_MAX_FILES:
        raise ValueError('checkout staging inventory exceeds the bounded file count')
    # Keep each I/O operation short on slower Windows runners without expanding
    # the allowance for a process or reducing the exact inventory checked.
    step = min(CHECKOUT_STAGE_TARGET_FILES, BULK_ADD_MAX_FILES)
    batches = [names[i:i + step] for i in range(0, len(names), step)]
    total = sum(_staging_size(repo, batch) for batch in batches)
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError('duplicate checkout staging path')
    if total > CHECKOUT_STAGE_MAX_BYTES:
        raise ValueError('checkout staging exceeds the bounded total byte count')
    for batch in batches:
        git('add', '--', *batch)
    # NUL-separated literal names: no omissions or unexpected tracked files.
    assert sorted(git('ls-files', '-z').split('\0')) == ['', *sorted(names)]


def test_checkout_inventory_covers_the_native_core_manifest():
    core = ROOT / 'fibernet'
    assert set(CORE_MANIFEST) == {
        path.relative_to(core).as_posix() for path in core.rglob('*.py')
    }
    for name, expected in CORE_MANIFEST.items():
        assert hashlib.sha256((core / name).read_bytes()).hexdigest() == expected


def test_checkout_groups_cover_complete_inventory_within_fixed_bounds():
    assert tuple(x for group in CHECKOUT_GROUPS for x in group)==PROTECTED
    assert all(len(group)+4<=2*BULK_ADD_MAX_FILES for group in CHECKOUT_GROUPS)
    assert all(sum((ROOT/name).stat().st_size for name in group)<CHECKOUT_STAGE_MAX_BYTES for group in CHECKOUT_GROUPS)


@pytest.mark.parametrize('autocrlf', ['false', 'true'])
@pytest.mark.parametrize('protected_group', CHECKOUT_GROUPS, ids=[f'group-{i}' for i in range(len(CHECKOUT_GROUPS))])
def test_byte_sealed_checkout_preserves_raw_hashes(tmp_path, autocrlf, protected_group):
    repo = tmp_path / 'repo'
    repo.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith('GIT_')}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull,
               GIT_CONFIG_NOSYSTEM='1', GIT_ATTR_NOSYSTEM='1')
    def git(*args):
        return _git(repo, env, autocrlf, *args)
    git('init', '--template=', '-q')
    (repo / '.gitattributes').write_bytes((ROOT / '.gitattributes').read_bytes())
    expected = {}
    for name in protected_group:
        raw = (ROOT / name).read_bytes()
        expected[name] = hashlib.sha256(raw).hexdigest()
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    control = b'first line\nsecond line\n'
    (repo / 'unprotected.txt').write_bytes(control)
    # New nested package sources must retain either original newline style too.
    for name, raw in (
        ('fibernet/checkout_probe/nested/raw_lf.py', control),
        ('fibernet/checkout_probe/nested/raw_crlf.py', control.replace(b'\n', b'\r\n')),
    ):
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        expected[name] = hashlib.sha256(raw).hexdigest()
    _stage_checkout_inventory(repo, git, ('.gitattributes', 'unprotected.txt', *expected))
    # Remove only these disposable working copies, then materialize from index.
    for name in (*expected, 'unprotected.txt'):
        (repo / name).unlink()
    git('checkout-index', '--all', '--force')
    for name in expected:
        raw = (repo / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected[name]
        # Byte checks are intentionally not whitespace/line-ending normalizers.
        assert hashlib.sha256(raw + b'\n').hexdigest() != expected[name]
        if b'\n' in raw:
            assert hashlib.sha256(raw.replace(b'\n', b'\r\n')).hexdigest() != expected[name]
    materialized = (repo / 'unprotected.txt').read_bytes()
    assert materialized == (control.replace(b'\n', b'\r\n') if autocrlf == 'true' else control)


@pytest.mark.parametrize('count, accepted', [(300, True), (301, False)])
def test_bulk_add_file_count_boundary(tmp_path, monkeypatch, count, accepted):
    names = tuple('file_{}.txt'.format(index) for index in range(count))
    for name in names:
        (tmp_path / name).write_bytes(b'')
    calls = []
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout='staged')
    monkeypatch.setattr(subprocess, 'run', run)
    if accepted:
        assert _git(tmp_path, {}, 'false', 'add', '--', *names) == 'staged'
        assert len(calls) == 1
        assert calls[0][0][-count:] == list(names)
        assert calls[0][1]['timeout'] == 60
    else:
        with pytest.raises(ValueError, match='300'):
            _git(tmp_path, {}, 'false', 'add', '--', *names)
        assert calls == []


@pytest.mark.parametrize('extra, accepted', [(0, True), (1, False)])
def test_bulk_add_byte_boundary(tmp_path, monkeypatch, extra, accepted):
    # Aggregate limit, not a per-file limit; include every named staging input.
    (tmp_path / '.gitattributes').write_bytes(b'a')
    (tmp_path / 'payload').write_bytes(b'x' * (5 * 1024 * 1024 - 1 + extra))
    calls = []
    def run(argv, **kwargs):
        calls.append(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout='')
    monkeypatch.setattr(subprocess, 'run', run)
    if accepted:
        _git(tmp_path, {}, 'true', 'add', '--', '.gitattributes', 'payload')
        assert len(calls) == 1
        assert calls[0]['timeout'] == 60
    else:
        with pytest.raises(ValueError, match='5 MiB'):
            _git(tmp_path, {}, 'true', 'add', '--', '.gitattributes', 'payload')
        assert calls == []


@pytest.mark.parametrize('names', [
    (), ('missing',), ('.',), ('..',), ('/absolute',), ('../escape',),
    ('a/../b',), ('a//b',), ('a/./b',), ('a\\b',), ('C:/file',),
    (':(glob)*',), ('*.py',), ('a?',), ('[ab]',), ('nul\x00byte',),
    ('line\nfeed',), ('line\rreturn',), ('a.',), ('a ',), (None,),
    ('file', 'file'), ('file', 'FILE'), ('directory',),
])
def test_bulk_add_rejects_invalid_inputs_before_git(tmp_path, monkeypatch, names):
    (tmp_path / 'file').write_bytes(b'x')
    (tmp_path / 'directory').mkdir()
    def forbidden(*args, **kwargs):
        pytest.fail('invalid staging input launched Git')
    monkeypatch.setattr(subprocess, 'run', forbidden)
    with pytest.raises(ValueError):
        _git(tmp_path, {}, 'false', 'add', '--', *names)


@pytest.mark.parametrize('args', [('add',), ('add', '.'), ('add', '-A')])
def test_bulk_add_rejects_implicit_pathspecs(tmp_path, monkeypatch, args):
    def forbidden(*args, **kwargs):
        pytest.fail('implicit staging launched Git')
    monkeypatch.setattr(subprocess, 'run', forbidden)
    with pytest.raises(ValueError):
        _git(tmp_path, {}, 'false', *args)


def test_bulk_add_rejects_symlink_component_without_launch(tmp_path, monkeypatch):
    (tmp_path / 'parent').mkdir()
    (tmp_path / 'parent/file').write_bytes(b'x')
    original = Path.is_symlink
    monkeypatch.setattr(Path, 'is_symlink',
                        lambda path: path == tmp_path / 'parent' or original(path))
    def forbidden(*args, **kwargs):
        pytest.fail('symlink staging launched Git')
    monkeypatch.setattr(subprocess, 'run', forbidden)
    with pytest.raises(ValueError, match='symlinks'):
        _git(tmp_path, {}, 'false', 'add', '--', 'parent/file')


@pytest.mark.parametrize('output', [None, '', b'', '\n\x00' * 5000, b'\n\x00' * 5000])
def test_diagnostic_tail_handles_empty_text_and_bytes(output):
    rendered = _diagnostic_tail(output)
    assert len(rendered) <= 4096
    assert '\n' not in rendered
    assert '\x00' not in rendered


@pytest.mark.parametrize('autocrlf', ['false', 'true'])
@pytest.mark.parametrize('args, budget', [
    (('init', '--template=', '-q'), 15),
    (('checkout-index', '--all', '--force'), 15),
    (('add', '--', 'file'), 60),
])
def test_git_budget_and_options(tmp_path, monkeypatch, autocrlf, args, budget):
    (tmp_path / 'file').write_bytes(b'x')
    env = {'SENTINEL': 'unchanged'}
    calls = []
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, stdout='result')
    monkeypatch.setattr(subprocess, 'run', run)
    assert _git(tmp_path, env, autocrlf, *args) == 'result'
    assert calls == [([
        'git', '-c', 'core.autocrlf=' + autocrlf,
        '-c', 'core.safecrlf=false', '-c', 'core.attributesFile=' + os.devnull,
        *args,
    ], dict(cwd=tmp_path, env=env, check=True, capture_output=True,
            text=True, encoding='utf-8', timeout=budget))]


@pytest.mark.parametrize('failure', ['timeout', 'nonzero'])
def test_bulk_add_failure_diagnostics_and_no_retry(tmp_path, monkeypatch, capsys, failure):
    (tmp_path / 'file').write_bytes(b'abc')
    (tmp_path / '.git').mkdir()
    lock = tmp_path / '.git/index.lock'
    lock.write_bytes(b'leave failed index alone')
    output = b'prefix' + b'x' * 10000 + b'\nTAIL'
    if failure == 'timeout':
        error = subprocess.TimeoutExpired(['git'], 60, output=output, stderr=output)
    else:
        error = subprocess.CalledProcessError(1, ['git'], output=output, stderr=output)
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        raise error
    monkeypatch.setattr(subprocess, 'run', run)
    ticks = iter([10.0, 70.25])
    monkeypatch.setattr(time, 'monotonic', lambda: next(ticks))
    with pytest.raises(type(error)) as caught:
        _git(tmp_path, {}, 'true', 'add', '--', 'file')
    assert caught.value is error
    assert len(calls) == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert 'phase=add autocrlf=true files=1 bytes=3 budget=60s elapsed=60.250s' in lines[0]
    assert 'index_lock=True' in lines[0]
    for line, prefix in zip(lines[1:], ('stdout_tail=', 'stderr_tail=')):
        assert line.startswith(prefix)
        assert len(line) <= len(prefix) + 4096
        assert 'prefix' not in line
        assert 'TAIL' in line
    assert lock.read_bytes() == b'leave failed index alone'
    assert (tmp_path / 'file').read_bytes() == b'abc'


def test_diagnostic_failure_preserves_original_error(tmp_path, monkeypatch):
    (tmp_path / 'file').write_bytes(b'x')
    error = subprocess.TimeoutExpired(['git'], 60)
    def run(*args, **kwargs):
        raise error
    def broken_print(*args, **kwargs):
        raise OSError('diagnostic output unavailable')
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr('builtins.print', broken_print)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        _git(tmp_path, {}, 'false', 'add', '--', 'file')
    assert caught.value is error


@pytest.mark.parametrize('autocrlf', ['false', 'true'])
@pytest.mark.parametrize('fail_batch', [1, 2])
def test_roundtrip_stops_before_checkout_when_staging_fails(tmp_path, monkeypatch,
                                                           autocrlf, fail_batch):
    error = subprocess.TimeoutExpired(['git'], 60)
    phases = []
    envs = []
    real_run = subprocess.run

    def run(argv, **kwargs):
        phases.append(argv[7])
        envs.append(kwargs['env'])
        if argv[7] == 'add' and phases.count('add') == fail_batch:
            raise error
        return real_run(argv, **kwargs)

    # Force two batches even if the protected source inventory later shrinks
    # below the production test helper's per-invocation limit.
    # This full release now exceeds 400 inputs. Use two bounded balanced
    # batches, rather than lowering the actual checkout inventory limit.
    protected_group=CHECKOUT_GROUPS[0]
    batch_cap = (len(protected_group) + 4 + 1) // 2
    assert 1 <= batch_cap <= BULK_ADD_MAX_FILES
    monkeypatch.setitem(globals(), 'BULK_ADD_MAX_FILES', batch_cap)
    monkeypatch.setitem(globals(), 'CHECKOUT_STAGE_TARGET_FILES', batch_cap)
    monkeypatch.setattr(subprocess, 'run', run)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        test_byte_sealed_checkout_preserves_raw_hashes(tmp_path, autocrlf, protected_group)
    assert caught.value is error
    assert phases == ['init'] + ['add'] * fail_batch
    repo = tmp_path / 'repo'
    assert (repo / 'unprotected.txt').read_bytes() == b'first line\nsecond line\n'
    for name in protected_group:
        assert (repo / name).read_bytes() == (ROOT / name).read_bytes()
    assert (repo / 'fibernet/checkout_probe/nested/raw_crlf.py').read_bytes() == b'first line\r\nsecond line\r\n'
    tracked = real_run(['git', 'ls-files', '-z'], cwd=repo, env=envs[0], check=True,
                       capture_output=True, timeout=GIT_TIMEOUT_SECONDS).stdout
    assert tracked.count(b'\0') == (batch_cap if fail_batch == 2 else 0)


def test_checkout_staging_prevalidates_cross_batch_duplicates_and_total_bytes(tmp_path,
                                                                             monkeypatch):
    for name in ('first', 'second', 'third', 'FIRST'):
        (tmp_path / name).write_bytes(b'xx')

    def forbidden(*args):
        pytest.fail('invalid complete inventory must fail before the first add')

    monkeypatch.setitem(globals(), 'BULK_ADD_MAX_FILES', 2)
    with pytest.raises(ValueError, match='bounded file count'):
        _stage_checkout_inventory(tmp_path, forbidden, ('first',) * 5)
    with pytest.raises(ValueError, match='duplicate checkout'):
        _stage_checkout_inventory(tmp_path, forbidden, ('first', 'second', 'FIRST'))
    monkeypatch.setitem(globals(), 'CHECKOUT_STAGE_MAX_BYTES', 5)
    with pytest.raises(ValueError, match='checkout staging exceeds'):
        _stage_checkout_inventory(tmp_path, forbidden, ('first', 'second', 'third'))



def test_checkout_accepts_bounded_total_larger_than_one_batch(tmp_path, monkeypatch):
    names = ('first', 'second', 'third')
    for name in names:
        (tmp_path / name).write_bytes(b'xx')

    monkeypatch.setitem(globals(), 'CHECKOUT_STAGE_TARGET_FILES', 2)
    monkeypatch.setitem(globals(), 'BULK_ADD_MAX_BYTES', 4)
    monkeypatch.setitem(globals(), 'CHECKOUT_STAGE_MAX_BYTES', 6)
    calls = []

    def git(*args):
        calls.append(args)
        if args == ('ls-files', '-z'):
            return '\0'.join((*names, ''))
        assert _staging_size(tmp_path, args[2:]) <= 4

    _stage_checkout_inventory(tmp_path, git, names)
    assert calls == [('add', '--', *names[:2]), ('add', '--', names[2]),
                     ('ls-files', '-z')]


def test_checkout_staging_keeps_exact_inventory_in_small_batches(tmp_path):
    names = tuple('item_{:03d}.txt'.format(i) for i in range(225))
    for name in names:
        (tmp_path / name).write_bytes(b'x')
    commands = []

    def git(*args):
        commands.append(args)
        if args == ('ls-files', '-z'):
            return '\0'.join((*sorted(names), ''))
        return ''

    _stage_checkout_inventory(tmp_path, git, names)
    assert [len(cmd) - 2 for cmd in commands[:-1]] == [96, 96, 33]
    assert tuple(name for cmd in commands[:-1] for name in cmd[2:]) == names
    assert commands[-1] == ('ls-files', '-z')
