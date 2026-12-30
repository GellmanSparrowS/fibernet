"""AST-isolated event/state checks; never import FiberNet or Taichi.

The forced 3.9-signature route is a compatibility test double. Actual supported
Python 3.9 import/runtime coverage remains a separate CI requirement.
"""
from __future__ import annotations
import ast
import builtins
import copy
import dataclasses
from functools import lru_cache
import inspect
import hashlib
import json
from pathlib import Path
import pickle
import sys
import types
import unittest
import weakref
from _source_check_support import run_source_check
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'fibernet/sim/accelerated.py'
WANTED={'_native_axial_event_dataclass','NativeAxialObserverEvent','_emit_axial_observation',
 '_finite_real_array','_strict_state_ids','_state_units','_validated_fixed_rows',
 '_resolve_nodal_masses','_checked_kinetic_energy','_validate_mass_inputs',
 '_validate_dynamics_state','_validate_result_state','_dynamics_state_summary','SimResult',
 '_spring_coefficient_record','_spring_provenance','_validate_spring_provenance','_populate_spring_result'}

def isolated(legacy=False):
    tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
    selected=[n for n in tree.body if getattr(n,'name',None) in WANTED or
              (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and
               t.id=='_SPRING_PROVENANCE' for t in n.targets))]
    module=types.ModuleType('_taichi_event_compat_legacy' if legacy else '_taichi_event_compat_current')
    sys.modules[module.__name__]=module
    def dataclass39(*,frozen=False):
        # Deliberately rejects the post-3.9 slots keyword.
        return dataclasses.dataclass(frozen=frozen)
    module.__dict__.update(np=np,json=json,dataclass=dataclass39 if legacy else dataclasses.dataclass,
        field=dataclasses.field,sys=types.SimpleNamespace(version_info=(3,9)) if legacy else sys)
    # SimResult uses bare @dataclass, unlike the event compatibility decorator.
    if legacy:
        def dc39(cls=None,*,frozen=False):
            decorate=dataclass39(frozen=frozen)
            return decorate if cls is None else decorate(cls)
        module.dataclass=dc39
    selected.insert(0,ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[])),str(SOURCE),'exec'),module.__dict__)
    return module

class EventCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.variants=[isolated(False),isolated(True)]

    def event(self,m):
        events=[]
        x=np.array([[0.,0.,0.],[1.,0.,0.]])
        v=np.zeros_like(x)
        m._emit_axial_observation(events.append,0,.125,(17,83),(('length','m'),),x,v)
        return events[0],x,v

    def test_field_order_signature_and_slots(self):
        expected=('schema','step','time','node_ids','units','positions','velocities')
        signatures=[]
        for m in self.variants:
            c=m.NativeAxialObserverEvent;e,*_=self.event(m)
            self.assertEqual(tuple(c.__dataclass_fields__),expected)
            self.assertEqual(tuple(c.__slots__),expected)
            self.assertFalse(hasattr(e,'__dict__'))
            with self.assertRaises(TypeError):
                weakref.ref(e)
            signatures.append(str(inspect.signature(c)))
        self.assertEqual(signatures[0],signatures[1])

    def test_frozen_fields_and_forbidden_arbitrary_attributes(self):
        for m in self.variants:
            e,*_=self.event(m)
            for name in ('step','positions'):
                with self.assertRaises(dataclasses.FrozenInstanceError):setattr(e,name,90)
                with self.assertRaises(dataclasses.FrozenInstanceError):delattr(e,name)
            with self.assertRaises((dataclasses.FrozenInstanceError,TypeError,AttributeError)):e.extra=90

    def test_arrays_detached_and_immutable(self):
        for m in self.variants:
            e,x,v=self.event(m);x[:]=99;v[:]=99
            self.assertEqual(e.positions[1,0],1.)
            self.assertEqual(e.velocities.sum(),0.)
            for a in (e.positions,e.velocities):
                self.assertEqual(a.dtype,np.dtype('float64'))
                self.assertEqual(a.shape,(2,3))
                self.assertFalse(np.shares_memory(a,x));self.assertFalse(np.shares_memory(a,v))
                with self.assertRaises(ValueError):a.setflags(write=True)
                with self.assertRaises(ValueError):a[0,0]=99

    def test_repr_equality_hash_exclude_arrays(self):
        for m in self.variants:
            e,*_=self.event(m)
            other=m.NativeAxialObserverEvent(e.schema,e.step,e.time,e.node_ids,e.units,np.ones((2,3)),np.ones((2,3)))
            self.assertEqual(e,other);self.assertEqual(hash(e),hash(other))
            self.assertNotIn('positions=',repr(e));self.assertNotIn('velocities=',repr(e))
            self.assertNotEqual(e,dataclasses.replace(e,step=1))

    def test_copy_pickle_state_shape_matches_standard_slots(self):
        for m in self.variants:
            e,*_=self.event(m)
            self.assertEqual(len(e.__getstate__()),7)
            for other in (copy.copy(e),copy.deepcopy(e),pickle.loads(pickle.dumps(e))):
                self.assertEqual(e,other)
                np.testing.assert_array_equal(e.positions,other.positions)
                np.testing.assert_array_equal(e.velocities,other.velocities)
                self.assertFalse(hasattr(other,'__dict__'))
            # Reconstruction is normal dataclass behavior, not a security API;
            # copying/pickling does not promise immutable NumPy buffer flags.

    def test_callback_error_identity(self):
        for m in self.variants:
            failure=RuntimeError('callback sentinel')
            def fail(event):raise failure
            with self.assertRaises(RuntimeError) as caught:
                m._emit_axial_observation(fail,0,.125,(17,83),None,np.zeros((2,3)),np.zeros((2,3)))
            self.assertIs(caught.exception,failure)

    def test_native_imports_absent(self):
        if not getattr(sys, '_fibernet_source_check_child', False):
            run_source_check(__file__, test_names=('EventCompatibility.test_native_imports_absent',))
            return
        self.assertNotIn('taichi',sys.modules)
        self.assertFalse(any(n=='fibernet' or n.startswith('fibernet.') for n in sys.modules))

class StateContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.m=isolated(False)
    def state(self):
        x=[[[0.,0.,0.],[1.,0.,0.]]];v=[[[0.,0.,0.],[0.,0.,0.]]]
        final=dict(step=0,time=0.,kinetic_energy=0.,potential_energy=0.,total_energy=0.,near_cutoff=False,positions=x[0],velocities=v[0])
        return dict(schema='native_axial_state/1',representation='sampled',availability='available',
            units=dict(length='m',time='s',mass='kg',frame='world'),dt=.125,final=final,
            work_ledger=dict(status='unavailable',value=None,reason='not_collected'),cutoff_check='sampled_only',
            node_ids=[17,83],masses=[2.,3.],steps=[0],times=[0.],positions=x,velocities=v,
            kinetic_energy=[0.],potential_energy=[0.],total_energy=[0.],near_cutoff=[False])

    def test_mass_identity_units_and_fixed_row_validation(self):
        m=self.m
        np.testing.assert_array_equal(m._resolve_nodal_masses([17,83],None,{83:3.,17:2.}),[2.,3.])
        for ids,masses in [([17,83],{17:2.}),([17,83],{17:0.,83:3.}),([17,83],{17:2.,83:np.nan})]:
            with self.assertRaises(ValueError):m._resolve_nodal_masses(ids,None,masses)
        for units in ({'length':'m'},dict(length='',time='s',mass='kg',frame='world')):
            with self.assertRaises(ValueError):m._state_units(units)
        for rows in ([True],[2],[-1]):
            with self.assertRaises(ValueError):m._validated_fixed_rows(rows,2)
        self.assertEqual(m._validated_fixed_rows([1],2),[1])
        self.assertEqual(m._validated_fixed_rows([0,0],2),[0,0])

    def test_state_detachment_summary_and_actual_result(self):
        m=self.m;s=self.state();actual=m._validate_dynamics_state(s,2,[17,83])
        s['velocities'][0][0][0]=99
        self.assertEqual(actual['velocities'][0][0][0],0.)
        result=m.SimResult(n_nodes=2,energy=0.,metadata={'node_ids':[17,83]},dynamics_state=actual,
            deformed_positions=np.array(actual['final']['positions']),positions_trajectory=[np.array(actual['positions'][0])])
        detailed=result.to_dict(True);summary=result.to_dict(False)
        self.assertEqual(detailed['dynamics_state']['velocities'],actual['velocities'])
        self.assertEqual(summary['dynamics_state']['availability'],'summary_only')
        self.assertNotIn('velocities',summary['dynamics_state']['final'])
        self.assertNotIn('dynamics_state',m.SimResult().to_dict(True))

    def test_state_rejects_identity_mass_nonfinite_energy_mismatch(self):
        m=self.m
        for change in ('ids','mass','nonfinite','energy'):
            s=self.state()
            if change=='ids':s['node_ids']=[83,17]
            elif change=='mass':s['masses'][0]=0.
            elif change=='nonfinite':s['velocities'][0][0][0]=float('nan')
            else:s['total_energy'][0]=1.
            with self.assertRaises(ValueError):m._validate_dynamics_state(s,2,[17,83])

class LazyFacade(unittest.TestCase):
    def test_lazy_name_resolution_identity_and_failure(self):
        import importlib
        for relative,name in [('fibernet/__init__.py','render_graph'),('fibernet/easy.py','render_deformation'),('fibernet/viz/__init__.py','render_network_2d')]:
            tree=ast.parse((ROOT/relative).read_text(encoding='utf-8'));selected=[]
            for n in tree.body:
                if getattr(n,'name',None) in {'__getattr__','__dir__'}:selected.append(n)
                if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'_RENDER_EXPORTS','_LAZY_EXPORTS','_LAZY_MODULES'} for t in n.targets):selected.append(n)
            ns={'__name__':'source_facade'};exec(compile(ast.Module(body=selected,type_ignores=[]),relative,'exec'),ns)
            self.assertIn(name,ns['__dir__']())
            failure=ModuleNotFoundError('missing plot dependency')
            with patch.object(importlib,'import_module',side_effect=failure):
                with self.assertRaises(ModuleNotFoundError) as caught:ns['__getattr__'](name)
                self.assertIs(caught.exception,failure);self.assertNotIn(name,ns)
            sentinel=object()
            with patch.object(importlib,'import_module',return_value=types.SimpleNamespace(**{name:sentinel})):
                self.assertIs(ns['__getattr__'](name),sentinel);self.assertIs(ns[name],sentinel)
            with self.assertRaises(AttributeError):ns['__getattr__']('no_such_name')


# Deliberately usable on 3.9: empty newer AST bookkeeping fields are omitted.
def canonical_ast(value):
    if isinstance(value,ast.AST):
        return [type(value).__name__,[(key,canonical_ast(item)) for key,item in ast.iter_fields(value)
            if not (key=='type_params' and not item)]]
    if isinstance(value,list):return [canonical_ast(item) for item in value]
    if isinstance(value,bytes):return ['bytes',value.hex()]
    if isinstance(value,complex):return ['complex',value.real,value.imag]
    if value is Ellipsis:return ['ellipsis']
    return value

PUBLIC_MODULES=(
    'fibernet/__init__.py', 'fibernet/easy.py', 'fibernet/api.py',
    'fibernet/viz/__init__.py', 'fibernet/sim/accelerated.py',
    'fibernet/sim/_energy_accounting.py',
)

API_V2_MODULES = frozenset((PUBLIC_MODULES[0], PUBLIC_MODULES[1], PUBLIC_MODULES[2], PUBLIC_MODULES[4]))

def public_baseline(relative):
    if relative not in PUBLIC_MODULES:
        raise ValueError('unknown public source contract')
    directory = 'public_api_contract_v2' if relative in API_V2_MODULES else 'public_source_contract'
    return ROOT/'tests/fixtures'/directory/Path(relative).with_suffix('.py.txt')

# Whole-file reviewed facade versions only. No normalization of arbitrary regions.
FACADE_PINS = {
    'fibernet/__init__.py': ('root.py.txt', '5a4b85e0d6b5faa6c2008014ea766a98dd260f01ec9616fcca8856005c22028b'),
    'fibernet/sim/__init__.py': ('sim.py.txt', '7fa239798226e30c4541213bb079043b6fdedff3fbe7e26f53f84e2302c3caa8'),
}

def reviewed_facade(relative):
    name, digest = FACADE_PINS[relative]
    raw = (ROOT/'tests/fixtures/optional_facades_v2'/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest, 'reviewed facade fixture changed'
    return raw


def prior_sim_facade():
    raw = (ROOT/'tests/fixtures/optional_facades_v2/sim_prior.py.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '0078e02e3492792774843f0b2f86a23a86d78553327191ff79dc5b2d2b0d7036', 'prior sim facade fixture changed'
    return raw


# Reviewed result-detail method only; historical API-v2 fixtures stay immutable.
RESULT_IDENTITY_METHOD_PIN = '705e63bd4dc84b86ed2cd2a85b4fc4db1050f84a69eabc34624488f324bc77e5'


def result_detail_method(raw):
    tree = ast.parse(raw.decode('utf-8'))
    results = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SimResult']
    assert len(results) == 1, 'expected one SimResult class'
    methods = [n for n in results[0].body if isinstance(n, ast.FunctionDef) and n.name == 'compute_detailed']
    assert len(methods) == 1, 'expected one compute_detailed method'
    return methods[0]


@lru_cache(maxsize=1)
def _result_detail_span(raw):
    """Reuse only immutable line bounds for the exact bytes already parsed."""
    method = result_detail_method(raw)
    return method.lineno, method.end_lineno


@lru_cache(maxsize=256)
def _sha256_hex(raw):
    """Hash exact immutable bytes, never file paths or mutable AST objects."""
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=256)
def _replace_unique_bytes(raw, before, after, error):
    """Locate exactly one hunk and construct an immutable replacement."""
    if not before or raw.count(before) != 1:
        raise AssertionError(error)
    return raw.replace(before, after, 1)


@lru_cache(maxsize=4)
def _identity_source_bytes(raw, method, start, end):
    lines = raw.splitlines(keepends=True)
    return b''.join(lines[:start-1]) + method + b''.join(lines[end:])


def reviewed_result_identity_method():
    raw = (ROOT/'tests/fixtures/result_identity_contract_v1/compute_detailed.py.txt').read_bytes()
    assert _sha256_hex(raw) == RESULT_IDENTITY_METHOD_PIN, 'reviewed result identity method fixture changed'
    return raw


def reviewed_result_identity_source():
    """Reconstruct only the approved method and two field-comment changes."""
    raw = public_baseline('fibernet/sim/accelerated.py').read_bytes()
    start, end = _result_detail_span(raw)
    approved = _identity_source_bytes(raw, reviewed_result_identity_method(), start, end)
    for before, after in (
        (b'    edge_forces: np.ndarray = None       # per-edge axial force magnitude\n',
         b'    edge_forces: np.ndarray = None       # signed per-edge axial force\n'),
        (b'    max_force: float = 0.0              # maximum edge force\n',
         b'    max_force: float = 0.0              # maximum absolute axial edge force\n'),
    ):
        approved = _replace_unique_bytes(approved, before, after, 'historical result field comment changed')
    return approved


# Only the reviewed provenance delta is applied to the prior method-qualified
# source. Historical fixtures and all unrelated code retain their byte identity.
SPRING_PROVENANCE_DELTA_PIN = '3654c03ab5b13c5773b5fa8aa665e50819006ddc6a6093aad7389e230f2faf42'


def reviewed_spring_provenance_source():
    raw = (ROOT/'tests/fixtures/spring_coefficient_provenance_v1/accelerated_delta.json').read_bytes()
    assert _sha256_hex(raw) == SPRING_PROVENANCE_DELTA_PIN, 'reviewed spring source delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_spring_source_delta/1', 'unsupported spring source delta'
    source = reviewed_result_identity_source()
    assert _sha256_hex(source) == delta['base_sha256'], 'spring source delta base changed'
    for hunk in delta['hunks']:
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        source = _replace_unique_bytes(source, before, after, 'spring source delta is not uniquely located')
    assert _sha256_hex(source) == delta['result_sha256'], 'spring source delta result changed'
    return source


RESULT_PROCESSING_DELTA_PIN = 'f9af4731055f6a07c1d691cf562998b5c69a1eafe89a4498c1f55bf81a74cc98'


def candidate_result_processing_source(reverse=None):
    raw = (ROOT/'tests/fixtures/result_processing_v1/accelerated_delta.json').read_bytes()
    assert _sha256_hex(raw) == RESULT_PROCESSING_DELTA_PIN, 'result processing delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'candidate_result_processing_delta/1'
    source = reviewed_lammps_reference_source()
    assert _sha256_hex(source) == delta['base_sha256'], 'result processing base changed'
    for hunk in delta['hunks']:
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        source = _replace_unique_bytes(source, before, after, 'result processing delta not uniquely located')
    assert _sha256_hex(source) == delta['result_sha256'], 'result processing source changed'
    if reverse is None:
        return source
    if reverse != source:
        raise AssertionError('unreviewed result processing source')
    for hunk in reversed(delta['hunks']):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        reverse = _replace_unique_bytes(reverse, after, before, 'result processing inverse not uniquely located')
    assert reverse == reviewed_lammps_reference_source(), 'result processing inverse changed prior source'
    return reverse


COMPUTE_DETAILED_VALIDATION_DELTA_PIN = '825a92957ab57531433aa54a29a0101470b7808e7430ad9c659f704f7a53bbb6'


def candidate_compute_detailed_validation_source(reverse=None):
    raw = (ROOT/'tests/fixtures/compute_detailed_validation_v1/accelerated_delta.json').read_bytes()
    assert _sha256_hex(raw) == COMPUTE_DETAILED_VALIDATION_DELTA_PIN, 'compute detailed validation delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'candidate_compute_detailed_validation_delta/1'
    source = candidate_result_processing_source()
    assert _sha256_hex(source) == delta['base_sha256'], 'compute detailed validation base changed'
    for hunk in delta['hunks']:
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        source = _replace_unique_bytes(source, before, after, 'compute detailed validation delta not uniquely located')
    assert _sha256_hex(source) == delta['result_sha256'], 'compute detailed validation source changed'
    if reverse is None:
        return source
    if reverse != source:
        raise AssertionError('unreviewed compute detailed validation source')
    for hunk in reversed(delta['hunks']):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        reverse = _replace_unique_bytes(reverse, after, before, 'compute detailed validation inverse not uniquely located')
    assert reverse == candidate_result_processing_source(), 'compute detailed validation inverse changed prior source'
    return reverse


# Current-main composition reuses the immutable historical hunks, not its old source identity.
CURRENT_COMPUTE_DETAILED_BASE_SHA256 = '68da6a68016ef7e13e45c3b2b42ac7d9b772fb849f65a6a1252d5617abe0f8dc'
CURRENT_COMPUTE_DETAILED_RESULT_SHA256 = 'cd8c99669b511bbdbbf1c913974ae739959103402119f910051e0e853554ff16'


def reviewed_compute_detailed_validation_source(reverse=None):
    # Revalidate the original pinned fixture and its historical forward/inverse contract.
    historical = candidate_compute_detailed_validation_source()
    assert candidate_compute_detailed_validation_source(reverse=historical) == candidate_result_processing_source()
    raw = (ROOT/'tests/fixtures/compute_detailed_validation_v1/accelerated_delta.json').read_bytes()
    assert _sha256_hex(raw) == COMPUTE_DETAILED_VALIDATION_DELTA_PIN, 'compute detailed validation delta changed'
    delta = json.loads(raw)
    prior = reviewed_taichi_import_source()
    assert _sha256_hex(prior) == CURRENT_COMPUTE_DETAILED_BASE_SHA256, 'current detailed validation base changed'
    source = prior
    for hunk in delta['hunks']:
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        source = _replace_unique_bytes(source, before, after, 'current detailed validation delta not uniquely located')
    assert _sha256_hex(source) == CURRENT_COMPUTE_DETAILED_RESULT_SHA256, 'current detailed validation source changed'
    if reverse is None:
        return source
    if reverse != source:
        raise AssertionError('unreviewed current detailed validation source')
    for hunk in reversed(delta['hunks']):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        reverse = _replace_unique_bytes(reverse, after, before, 'current detailed validation inverse not uniquely located')
    assert reverse == prior, 'current detailed validation inverse changed prior source'
    return reverse


@lru_cache(maxsize=8)
def _result_detail_class_source(raw):
    """Cache immutable method source after exact full-source AST qualification."""
    method = result_detail_method(raw)
    start = min([method.lineno] + [node.lineno for node in method.decorator_list])
    lines = raw.splitlines(keepends=True)
    return b'class SimResult:\n' + b''.join(lines[start - 1:method.end_lineno])


def _fresh_result_detail_method(raw):
    # Never share mutable AST nodes. Each caller receives a new parse of the
    # fully qualified method, including any decorators and signature.
    return result_detail_method(_result_detail_class_source(raw))


@lru_cache(maxsize=8)
def _result_detail_signature(raw):
    """Cache only immutable canonical method bytes and statement count.

    The caller still reconstructs each historically pinned byte source from
    fresh fixture reads. No path, mutable AST, or review decision is cached.
    """
    method = _fresh_result_detail_method(raw)
    return (len(method.body), repr(canonical_ast(method)))


def normalize_result_identity_method(function):
    """Qualify the complete reviewed prefix; retain every appended statement."""
    historical = public_baseline('fibernet/sim/accelerated.py').read_bytes()
    approved = b'class SimResult:\n' + reviewed_result_identity_method()
    provenance = reviewed_spring_provenance_source()
    validated = reviewed_compute_detailed_validation_source()
    p0 = reviewed_api_p0_source('fibernet/sim/accelerated.py')
    p1 = reviewed_api_p1_source('fibernet/sim/accelerated.py')
    latest = reviewed_api_audit_20261229_p1_source('fibernet/sim/accelerated.py')
    for raw in (latest, p1, p0, validated, provenance, approved, historical):
        count, signature = _result_detail_signature(raw)
        prefix = copy.copy(function)
        prefix.body = function.body[:count]
        if repr(canonical_ast(prefix)) == signature:
            normalized = _fresh_result_detail_method(historical)
            normalized.body.extend(copy.deepcopy(function.body[count:]))
            return normalized
    raise AssertionError('unreviewed result identity method change')


EASY_STRETCH_RATIO_PIN = 'fe9cde78f9618555c22cdac2e63c1998c2af781c970596fc192d362857b469ff'


def reviewed_easy_stretch_ratio_source():
    raw = (ROOT/'tests/fixtures/easy_stretch_ratio_v1/easy.py.txt').read_bytes()
    assert _sha256_hex(raw) == EASY_STRETCH_RATIO_PIN, 'reviewed stretch ratio source changed'
    return raw



EASY_RL_FAILURE_PIN = 'a2303068861cf198148c7cb1f6eb78f46aa35f3f8eb648fa1d72c85d430cd73e'


def reviewed_easy_rl_failure_source():
    raw = (ROOT/'tests/fixtures/easy_rl_failure_v1/easy.py.txt').read_bytes()
    assert _sha256_hex(raw) == EASY_RL_FAILURE_PIN, 'reviewed RL failure source changed'
    return raw


def reviewed_nodal_controls_facade():
    raw = (ROOT/'tests/fixtures/optional_facades_v2/sim_nodal_controls.py.txt').read_bytes()
    assert _sha256_hex(raw) == '268c34a2446a4ca46aab8c29c39053502f8d343f9b25a9f77ee2ddc66161ddc1', 'reviewed nodal controls facade changed'
    return raw


def reviewed_thermoelastic_facade():
    raw = (ROOT/'tests/fixtures/optional_facades_v2/sim_thermoelastic.py.txt').read_bytes()
    assert _sha256_hex(raw) == 'a86c885e655b3833ba292bf89f76d481c849bc9c9f7a204d3d46896ac839c6aa', 'reviewed thermoelastic facade changed'
    return raw



def reviewed_fiber_network_profile_facade(reverse=None):
    """Admit only the pinned profile exports, with an exact historical inverse."""
    raw = (ROOT/'tests/fixtures/optional_facades_v2/root_fiber_network_profile_delta.json').read_bytes()
    assert _sha256_hex(raw) == 'c1d7e4c0825bad86bf19ed22d93ebefa3776f5682f0a8d1b71ba393c7b2c45be', 'reviewed FiberNetwork profile facade delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_fiber_network_profile_facade_delta/1'
    assert delta['source'] == 'fibernet/__init__.py'
    assert delta['baseline_main'] == 'e6b9bd31aab88f861879e79e906aea4387686e6f'
    base = reviewed_facade('fibernet/__init__.py')
    assert _sha256_hex(base) == delta['base_sha256'], 'profile facade delta base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'profile facade inverse input changed'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'profile facade delta is not uniquely located')
    digest = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == digest, 'profile facade delta result changed'
    if reverse is not None:
        assert source == base, 'profile facade inverse changed historical bytes'
    return source


def reviewed_octet_fcc_facade(reverse=None):
    """Admit only the pinned additive octet export; retain its exact inverse."""
    raw = (ROOT/'tests/fixtures/standard_octet_v1/root_facade_delta.json').read_bytes()
    assert _sha256_hex(raw) == '56aa9fe12ce9fc46fc0f9b6a8243802e4aa0d79423034b20da4b7f21773d23e0', 'reviewed octet FCC facade delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_octet_fcc_facade_delta/1'
    assert delta['source'] == 'fibernet/__init__.py'
    assert delta['baseline_main'] == '1a5e69c031810126a56e2a87a25a70748ba4c4bf'
    base = reviewed_fiber_network_profile_facade()
    assert _sha256_hex(base) == delta['base_sha256'], 'octet facade delta base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'octet facade inverse input changed'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'octet facade delta is not uniquely located')
    digest = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == digest, 'octet facade delta result changed'
    if reverse is not None:
        assert source == base, 'octet facade inverse changed historical bytes'
    return source


def reviewed_lammps_capability_facade(reverse=None):
    """Admit only the pinned lazy alias delta, with an exact historical inverse."""
    raw = (ROOT/'tests/fixtures/optional_facades_v2/sim_lammps_capabilities_delta.json').read_bytes()
    assert _sha256_hex(raw) == 'f0a9e038e15e8eec98c74096bb0d5262147ee71d27e9ed235fdff66537790ba7', 'reviewed LAMMPS facade delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_lammps_capability_facade_delta/1'
    assert delta['source'] == 'fibernet/sim/__init__.py'
    assert delta['baseline_main'] == 'cfb220026e906c34e68ec41f784a65abe3524291'
    base = reviewed_thermoelastic_facade()
    assert _sha256_hex(base) == delta['base_sha256'], 'LAMMPS facade delta base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'LAMMPS facade inverse input changed'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'LAMMPS facade delta is not uniquely located')
    digest = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == digest, 'LAMMPS facade delta result changed'
    if reverse is not None:
        assert source == base, 'LAMMPS facade inverse changed historical bytes'
    return source


def reviewed_archived_ge_facade(reverse=None):
    """Admit only the pinned lazy alias delta, with an exact historical inverse."""
    raw = (ROOT/'tests/fixtures/optional_facades_v2/sim_archived_ge_delta.json').read_bytes()
    assert _sha256_hex(raw) == '2fa6da528f3d52363d6ce94708f54d8788bfc2bcba45d964a599437216e51adf', 'reviewed archived GE facade delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_archived_ge_facade_delta/1'
    assert delta['source'] == 'fibernet/sim/__init__.py'
    assert delta['baseline_main'] == 'ef6a83ddb72021295c126610d21f96113de4a218'
    base = reviewed_lammps_capability_facade()
    assert _sha256_hex(base) == delta['base_sha256'], 'archived GE facade delta base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'archived GE facade inverse input changed'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'archived GE facade delta is not uniquely located')
    digest = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == digest, 'archived GE facade delta result changed'
    if reverse is not None:
        assert source == base, 'archived GE facade inverse changed historical bytes'
    return source


def reviewed_easy_show_source(reverse=None):
    """Admit only the pinned show/import delta, with an exact historical inverse."""
    raw = (ROOT/'tests/fixtures/easy_show_dimension_v1/easy_delta.json').read_bytes()
    assert _sha256_hex(raw) == 'f7f619fb7982682a6a2998db83e909a0531f2ea7d48ac3e1c450dbd3f2bcb2c8', 'reviewed dimension-aware show source delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_easy_show_source_delta/1'
    assert delta['source'] == 'fibernet/easy.py'
    assert delta['baseline_main'] == 'a39cc3b0806abe2978f3c7e6ad6ad87aff87c2d3'
    base = reviewed_taichi_geometry_source('fibernet/easy.py')
    assert _sha256_hex(base) == delta['base_sha256'], 'dimension-aware show source delta base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'dimension-aware show source inverse input changed'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'dimension-aware show source delta is not uniquely located')
    digest = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == digest, 'dimension-aware show source delta result changed'
    if reverse is not None:
        assert source == base, 'dimension-aware show source inverse changed historical bytes'
    return source


def reviewed_easy_batch_report_source(reverse=None):
    """Admit only the pinned batch report delta, with an exact historical inverse."""
    raw = (ROOT/'tests/fixtures/easy_batch_report_v1/easy_delta.json').read_bytes()
    assert _sha256_hex(raw) == '21479533442333ce88a5a4a19bbcb55627f747bce7828fd12714e0d765bb2383', 'reviewed batch report source delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_easy_batch_report_source_delta/1'
    assert delta['source'] == 'fibernet/easy.py'
    assert delta['baseline_main'] == '427c98bed8ce98bb78bd2bf05d63cd5d7585d373'
    base = reviewed_easy_show_source()
    assert _sha256_hex(base) == delta['base_sha256'], 'batch report source delta base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'batch report source inverse input changed'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'batch report source delta is not uniquely located')
    digest = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == digest, 'batch report source delta result changed'
    if reverse is not None:
        assert source == base, 'batch report source inverse changed historical bytes'
    return source


def reviewed_native_io_source(reverse=None):
    """Admit only the pinned native IO/import delta, with an exact historical inverse."""
    raw = (ROOT/'tests/fixtures/native_io_dispatch_v1/api_delta.json').read_bytes()
    assert _sha256_hex(raw) == '68455aeb2e1f3a0b3f55c123e7c8ca192f5503444bd98e9a1b5851654b485f9d', 'reviewed native IO source delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_native_io_source_delta/1'
    assert delta['source'] == 'fibernet/api.py'
    assert delta['baseline_main'] == 'a39cc3b0806abe2978f3c7e6ad6ad87aff87c2d3'
    base = public_baseline('fibernet/api.py').read_bytes()
    assert _sha256_hex(base) == delta['base_sha256'], 'native IO source delta base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'native IO source inverse input changed'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'native IO source delta is not uniquely located')
    digest = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == digest, 'native IO source delta result changed'
    if reverse is not None:
        assert source == base, 'native IO source inverse changed historical bytes'
    return source


def reviewed_legacy_analysis_source(reverse=None):
    """Admit only the pinned legacy summary delta, with an exact historical inverse."""
    raw = (ROOT/'tests/fixtures/legacy_analysis_v1/api_delta.json').read_bytes()
    assert _sha256_hex(raw) == 'b15343961605399630fb5acc5f8b988b32f1d4449684d87ef78fb68de3384662', 'reviewed legacy summary source delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_legacy_analysis_source_delta/1'
    assert delta['source'] == 'fibernet/api.py'
    assert delta['baseline_main'] == '59a160f7959144656dd8b2b249faf80cf5395c5f'
    base = reviewed_native_io_source()
    assert _sha256_hex(base) == delta['base_sha256'], 'legacy summary source delta base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'legacy summary source inverse input changed'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'legacy summary source delta is not uniquely located')
    digest = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == digest, 'legacy summary source delta result changed'
    if reverse is not None:
        assert source == base, 'legacy summary source inverse changed historical bytes'
    return source


# Byte-pinned deltas from the immutable public-main source chain. Historical
# fixtures are retained verbatim; only these two exact candidate versions enter.
TAICHI_GEOMETRY_SOURCE_PINS = {
    'fibernet/easy.py': ('easy_delta.json', 'f29c4619d8ff2e5cd118aa59a21ab65ec0a43470f4032f1881136ddb4e07943c'),
    'fibernet/sim/accelerated.py': ('accelerated_delta.json', '17271606f8dfaa9deecef7446beb8b0b98cfe7d1b01af37718475c700d63afe1'),
}


def reviewed_taichi_geometry_source(relative):
    if relative not in TAICHI_GEOMETRY_SOURCE_PINS:
        raise ValueError('unknown geometry source contract')
    name, digest = TAICHI_GEOMETRY_SOURCE_PINS[relative]
    raw = (ROOT/'tests/fixtures/taichi_geometry_policy_v1'/name).read_bytes()
    assert _sha256_hex(raw) == digest, 'reviewed geometry source delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_taichi_geometry_source_delta/1', 'unsupported geometry source delta'
    assert delta['source'] == relative, 'geometry source delta target changed'
    assert delta['baseline_main'] == '30f29eb4c574a25b7d15b8540ad2d98b9cbcef36', 'geometry source baseline changed'
    source = (reviewed_easy_rl_failure_source() if relative == 'fibernet/easy.py'
              else reviewed_spring_provenance_source())
    assert _sha256_hex(source) == delta['base_sha256'], 'geometry source delta base changed'
    for hunk in delta['hunks']:
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        source = _replace_unique_bytes(source, before, after, 'geometry source delta is not uniquely located')
    assert _sha256_hex(source) == delta['result_sha256'], 'geometry source delta result changed'
    return source


# One exact additive saved-result method; no generic method exclusion.
SAVED_ENERGY_DIAGNOSTICS_METHOD = '    def viscoelastic_energy_diagnostics(self) -> Dict:\n        """Inspect cumulative energy residuals at saved material endpoints.\n\n        Returns detached lists/dictionaries in joules, without simulation or\n        material advancement. Residuals are observations, not a cumulative\n        consistency certificate or a solver-accuracy test. Sparse samples do\n        not reconstruct omitted intervals. Only native axial viscoelastic v1\n        results are supported; the separate elastic ledger is not interpreted.\n        """\n        from ._taichi_viscoelastic import energy_diagnostics\n        return energy_diagnostics(self)\n\n'


def reviewed_saved_energy_diagnostics_source():
    base = reviewed_taichi_geometry_source('fibernet/sim/accelerated.py')
    assert _sha256_hex(base) == '12ea0357e026a6b4713e55bf4d19a786f318da00617cfb4645a95bf27d3846ba', 'saved diagnostics baseline changed'
    anchor = b'    def to_dict(self, detailed: bool = False) -> Dict:\n'
    assert base.count(anchor) == 1, 'saved diagnostics insertion is not unique'
    result = base.replace(anchor, SAVED_ENERGY_DIAGNOSTICS_METHOD.encode('utf-8') + anchor, 1)
    assert _sha256_hex(result) == 'a5bdc54048c2012f4582c79e514b835c1967746276236d093b0d0ea353985e71', 'reviewed saved diagnostics source changed'
    return result


def lammps_metadata_source_delta():
    raw = (ROOT/'tests/fixtures/lammps_metadata_persistence_v1/accelerated_delta.json').read_bytes()
    assert _sha256_hex(raw) == '80c3393734c3cf0081bb820c2a07ea6bbe61111ed02db6d713b394c4d9d46bca', 'reviewed LAMMPS metadata delta changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_lammps_metadata_source_delta/1'
    assert delta['source'] == 'fibernet/sim/accelerated.py'
    assert delta['baseline_main'] == 'a3e77458415f741fa19af79913e2707cefd6b002'
    assert len(delta['hunks']) == 2, 'LAMMPS metadata delta requires two insertions'
    return delta


def reviewed_lammps_metadata_source():
    delta = lammps_metadata_source_delta()
    source = reviewed_saved_energy_diagnostics_source()
    assert _sha256_hex(source) == delta['base_sha256'], 'LAMMPS metadata delta base changed'
    for hunk in delta['hunks']:
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        source = _replace_unique_bytes(source, before, after, 'LAMMPS metadata insertion is not unique')
    assert _sha256_hex(source) == delta['result_sha256'], 'reviewed LAMMPS metadata source changed'
    return source


def restore_reviewed_lammps_metadata_source(source):
    delta = lammps_metadata_source_delta()
    assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed LAMMPS metadata source'
    for hunk in reversed(delta['hunks']):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        source = _replace_unique_bytes(source, after, before, 'LAMMPS metadata removal is not unique')
    assert source == reviewed_saved_energy_diagnostics_source(), 'LAMMPS metadata inverse changed prior source'
    return source


# Exact host-control validation change; no native kernel or result normalization.
_TAICHI_CONTROLS_BEFORE = "        if explicit_mass or record_state or units is not None:\n            fixed_nodes = _validated_fixed_rows(fixed_nodes, num_nodes)\n            _strict_state_ids(list(node_ids))\n            for name, value in (('dt', dt), ('dashpot', dashpot), ('drag', drag)):\n                scalar = _finite_real_array(value, name, ())\n                if (name == 'dt' and scalar <= 0) or (name != 'dt' and scalar < 0):\n                    raise ValueError(f'{name} is outside the supported mass/state range')\n            if external_force is not None:\n                external_force = _finite_real_array(external_force, 'external_force', (num_nodes, dim))\n"
_TAICHI_CONTROLS_AFTER = "        if explicit_mass or record_state or units is not None:\n            _strict_state_ids(list(node_ids))\n\n        # Caller controls have the same contract with or without mass/state output.\n        fixed_nodes = _validated_fixed_rows(fixed_nodes, num_nodes)\n        for name, value in (('dt', dt), ('dashpot', dashpot), ('drag', drag)):\n            scalar = _finite_real_array(value, name, ())\n            if (name == 'dt' and scalar <= 0) or (name != 'dt' and scalar < 0):\n                raise ValueError(f'{name} is outside the supported range')\n        if external_force is not None:\n            external_force = _finite_real_array(external_force, 'external_force', (num_nodes, dim))\n"


def reviewed_taichi_controls_source(reverse=None):
    base = reviewed_lammps_metadata_source()
    assert _sha256_hex(base) == 'b77aaa7b37216174d97805b4529f1dbaec3d3099106f630221b60147124ccf82', 'controls baseline changed'
    before = _TAICHI_CONTROLS_BEFORE.encode('utf-8')
    after = _TAICHI_CONTROLS_AFTER.encode('utf-8')
    current = _replace_unique_bytes(base, before, after, 'controls insertion is not unique')
    assert _sha256_hex(current) == '59c8761ccef2840a4437aebbacece9e93c94f3f4f6a051d74c31c114381c4a65', 'reviewed controls source changed'
    if reverse is None:
        return current
    if reverse != current:
        raise AssertionError('unreviewed controls source')
    restored = _replace_unique_bytes(reverse, after, before, 'controls removal is not unique')
    assert restored == base, 'controls inverse changed prior source'
    return restored


def remove_reviewed_saved_energy_diagnostics(result_node):
    node = copy.deepcopy(result_node)
    methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name == 'viscoelastic_energy_diagnostics']
    assert len(methods) <= 1, 'duplicate saved diagnostics method'
    if methods:
        expected = ast.parse('class SimResult:\n' + SAVED_ENERGY_DIAGNOSTICS_METHOD).body[0].body[0]
        assert canonical_ast(methods[0]) == canonical_ast(expected), 'saved diagnostics method changed'
        node.body.remove(methods[0])
    return node


# Exact PR101-controls then saved-reference lineage. The separately qualified
# main53-only reference fixture is not an alternative branch admitted here.
LAMMPS_REFERENCE_METHOD = '    def lammps_displacement_relationship(self) -> Dict:\n        """Inspect saved displacement/reference consistency, not native accuracy.\n\n        Missing historical/no-state references remain unavailable and are never\n        synthesized. Malformed declared references raise rather than downgrade.\n        """\n        from ._lammps_result import displacement_relationship_status\n        return displacement_relationship_status(self)\n\n'
LAMMPS_REFERENCE_PARENT_SHA256 = '59c8761ccef2840a4437aebbacece9e93c94f3f4f6a051d74c31c114381c4a65'
LAMMPS_REFERENCE_RESULT_SHA256 = 'e86c85d10d8e05057b1752df189ab8cb210c15a1269a2a1a21a70ae7a680f48f'
LAMMPS_REFERENCE_METHOD_SHA256 = '749ae4b05c3945e04f6e65a29f4572fe07bb22a35030e203c72090b63ee6451a'


def reviewed_lammps_reference_source(reverse=None):
    method = LAMMPS_REFERENCE_METHOD.encode('utf-8')
    assert _sha256_hex(method) == LAMMPS_REFERENCE_METHOD_SHA256, 'reviewed reference method literal changed'
    anchor = b'    def viscoelastic_energy_diagnostics(self) -> Dict:'
    prior = reviewed_taichi_controls_source()
    assert _sha256_hex(prior) == LAMMPS_REFERENCE_PARENT_SHA256, 'reference delta parent changed'
    assert prior.count(anchor) == 1 and method not in prior, 'reference insertion is not unique'
    current = prior.replace(anchor, method + anchor, 1)
    assert _sha256_hex(current) == LAMMPS_REFERENCE_RESULT_SHA256, 'reviewed reference source changed'
    if reverse is None:
        return current
    if reverse != current:
        raise AssertionError('unreviewed reference source')
    assert reverse.count(method + anchor) == 1, 'reference removal is not unique'
    restored = reverse.replace(method + anchor, anchor, 1)
    assert restored == prior, 'reference inverse changed prior source'
    return restored


def remove_reviewed_lammps_reference(result_node, *, require_present=False):
    # Absence is permitted only for historical ASTs. Current-source admission
    # separately requires the complete pinned new bytes, including this method.
    reviewed_lammps_reference_source()
    node = copy.deepcopy(result_node)
    methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name == 'lammps_displacement_relationship']
    assert len(methods) <= 1, 'duplicate reference status method'
    assert methods or not require_present, 'missing reference status method'
    if methods:
        expected = ast.parse('class SimResult:\n' + LAMMPS_REFERENCE_METHOD).body[0].body[0]
        assert canonical_ast(methods[0]) == canonical_ast(expected), 'reference status method changed'
        node.body.remove(methods[0])
    return node


# Reviewed optional-import layer over the existing batch-report source.
EASY_OPTIONAL_IMPORT_BASE_SHA256 = 'fea8496a65d68b9ee706418b538a242fad22992fa41763beefb6f21df1736c85'
EASY_OPTIONAL_IMPORT_SHA256 = '55bb90fa65932457cd8b552522c17d459f33dae06e221373ca04707a0f94c762'
_EASY_OPTIONAL_IMPORT_HUNKS = (
    (
        (
            b'import numpy as np\n'
            b'\n'
            b'from fibernet.core.structure_graph import StructureGraph\n'
            b'from fibernet.gen.pattern import pattern_2d, pattern_3d\n'
            b'from fibernet.sim.accelerated import TaichiEngine, SimResult\n'
            b'from fibernet.sim._viscoelastic_fem import ViscoelasticResult as _ViscoelasticResult\n'
            b'from fibernet.sim._taichi_geometry import (\n'
            b'    preflight_taichi_geometry as _preflight_taichi_geometry,\n'
            b'    validate_geometry_policy as _validate_geometry_policy,\n'
            b')\n'
            b'\n'
            b'\n'
            b'def show(\n'
        ),
        (
            b'import numpy as np\n'
            b'\n'
            b'from fibernet.core.structure_graph import StructureGraph\n'
            b'import fibernet.sim as _sim\n'
            b'from fibernet.gen.pattern import pattern_2d, pattern_3d\n'
            b'from fibernet.sim._viscoelastic_fem import ViscoelasticResult as _ViscoelasticResult\n'
            b'from fibernet.sim._taichi_geometry import (\n'
            b'    preflight_taichi_geometry as _preflight_taichi_geometry,\n'
            b'    validate_geometry_policy as _validate_geometry_policy,\n'
            b')\n'
            b'\n'
            b'\n'
            b'# Keep provider-independent utilities usable without probing a native engine.\n'
            b'# Explicit alias access still returns the original implementation object.\n'
            b'_LAZY_EXPORTS = {\n'
            b'    "TaichiEngine": "fibernet.sim.accelerated",\n'
            b'    "SimResult": "fibernet.sim.accelerated",\n'
            b'    "render_graph": "fibernet.viz.render",\n'
            b'    "render_deformation": "fibernet.viz.render",\n'
            b'}\n'
            b'for _name in _LAZY_EXPORTS:\n'
            b'    globals().pop(_name, None)\n'
            b'del _name\n'
            b'\n'
            b'\n'
            b'def _taichi_engine_class():\n'
            b'    # Preserve caller/test overrides of the historical module-level alias.\n'
            b'    if "TaichiEngine" in globals():\n'
            b'        return globals()["TaichiEngine"]\n'
            b'    return __getattr__("TaichiEngine")\n'
            b'\n'
            b'\n'
            b'def show(\n'
        ),
    ),
    (
        (
            b'    *,\n'
            b'    stretch_ratio: Optional[float] = None,\n'
            b'    **kwargs,\n'
            b') -> Union[SimResult, _ViscoelasticResult]:\n'
            b'    """Run spring dynamics, beam-frame stretch or a viscoelastic frame history.\n'
            b'\n'
            b'    Parameters\n'
        ),
        (
            b'    *,\n'
            b'    stretch_ratio: Optional[float] = None,\n'
            b'    **kwargs,\n'
            b') -> Union[_sim.SimResult, _ViscoelasticResult]:\n'
            b'    """Run spring dynamics, beam-frame stretch or a viscoelastic frame history.\n'
            b'\n'
            b'    Parameters\n'
        ),
    ),
    (
        (
            b'        if (isinstance(num_threads, (bool, np.bool_)) or\n'
            b'                not isinstance(num_threads, (int, np.integer)) or num_threads <= 0):\n'
            b'            raise ValueError("num_threads must be a positive integer")\n'
            b'        method = TaichiEngine.stretch_test if mode == "stretch" else TaichiEngine.dynamics\n'
            b'        kwargs.setdefault("geometry_policy", "reject_internal_points")\n'
            b'        method_kwargs = dict(kwargs)\n'
            b'        if mode == "stretch":\n'
        ),
        (
            b'        if (isinstance(num_threads, (bool, np.bool_)) or\n'
            b'                not isinstance(num_threads, (int, np.integer)) or num_threads <= 0):\n'
            b'            raise ValueError("num_threads must be a positive integer")\n'
            b'        engine_class = _taichi_engine_class()\n'
            b'        method = engine_class.stretch_test if mode == "stretch" else engine_class.dynamics\n'
            b'        kwargs.setdefault("geometry_policy", "reject_internal_points")\n'
            b'        method_kwargs = dict(kwargs)\n'
            b'        if mode == "stretch":\n'
        ),
    ),
    (
        (
            b'            method_kwargs["target_stretch"] = strain\n'
            b'        signature(method).bind(None, graph, **method_kwargs)\n'
            b'        _preflight_taichi_geometry(graph, geometry_policy=kwargs["geometry_policy"])\n'
            b'        engine = TaichiEngine(arch=arch, num_threads=int(num_threads))\n'
            b'        if mode == "stretch":\n'
            b'            result = engine.stretch_test(graph, target_stretch=strain, **kwargs)\n'
            b'        else:\n'
        ),
        (
            b'            method_kwargs["target_stretch"] = strain\n'
            b'        signature(method).bind(None, graph, **method_kwargs)\n'
            b'        _preflight_taichi_geometry(graph, geometry_policy=kwargs["geometry_policy"])\n'
            b'        engine = engine_class(arch=arch, num_threads=int(num_threads))\n'
            b'        if mode == "stretch":\n'
            b'            result = engine.stretch_test(graph, target_stretch=strain, **kwargs)\n'
            b'        else:\n'
        ),
    ),
    (
        (
            b'    if not pending:\n'
            b'        return str(csv_file)\n'
            b'\n'
            b'    engine = TaichiEngine()\n'
            b'    output_path.mkdir(parents=True, exist_ok=True)\n'
            b'\n'
            b'    def write_checkpoint():\n'
        ),
        (
            b'    if not pending:\n'
            b'        return str(csv_file)\n'
            b'\n'
            b'    engine = _taichi_engine_class()()\n'
            b'    output_path.mkdir(parents=True, exist_ok=True)\n'
            b'\n'
            b'    def write_checkpoint():\n'
        ),
    ),
    (
        (
            b'\n'
            b'\n'
            b'def __getattr__(name):\n'
            b'    # Preserve the historical easy-module re-exports without loading plotting\n'
            b'    # for simulate(), training helpers, or importing the top-level package.\n'
            b'    if name in {"render_graph", "render_deformation"}:\n'
            b'        from importlib import import_module\n'
            b'        value = getattr(import_module("fibernet.viz.render"), name)\n'
            b'        globals()[name] = value\n'
            b'        return value\n'
            b'    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")\n'
            b'\n'
            b'\n'
            b'def __dir__():\n'
            b'    return sorted(set(globals()) | {"render_graph", "render_deformation"})\n'
            b'\n'
            b'\n'
            b'# Preserve the historical wildcard surface, including incidental public imports.\n'
            b'# A wildcard explicitly requests the renderers; importing this module does not.\n'
            b'__all__ = [name for name in globals() if not name.startswith("_")]\n'
            b'__all__ += ["render_graph", "render_deformation"]\n'
        ),
        (
            b'\n'
            b'\n'
            b'def __getattr__(name):\n'
            b"    # Preserve historical aliases; propagate the owning implementation's error.\n"
            b'    if name in _LAZY_EXPORTS:\n'
            b'        from importlib import import_module\n'
            b'        value = getattr(import_module(_LAZY_EXPORTS[name]), name)\n'
            b'        globals()[name] = value\n'
            b'        return value\n'
            b'    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")\n'
            b'\n'
            b'\n'
            b'def __dir__():\n'
            b'    return sorted(set(globals()) | set(_LAZY_EXPORTS))\n'
            b'\n'
            b'\n'
            b'# Preserve the historical wildcard surface, including incidental public imports.\n'
            b'# A wildcard explicitly requests the renderers; importing this module does not.\n'
            b'__all__ = [name for name in globals() if not name.startswith("_")]\n'
            b'# Retain the original wildcard order as well as its public names.\n'
            b'_index = __all__.index("pattern_3d") + 1\n'
            b'__all__[_index:_index] = ["TaichiEngine", "SimResult"]\n'
            b'del _index\n'
            b'__all__ += ["render_graph", "render_deformation"]\n'
        ),
    ),
)


def reviewed_easy_optional_import_source(reverse=None):
    """Admit one exact lazy-import delta and restore its exact historical base."""
    base = reviewed_easy_batch_report_source()
    assert _sha256_hex(base) == EASY_OPTIONAL_IMPORT_BASE_SHA256, 'optional-import base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == EASY_OPTIONAL_IMPORT_SHA256, 'unreviewed optional-import inverse input'
    for before, after in (_EASY_OPTIONAL_IMPORT_HUNKS if reverse is None
                          else reversed(_EASY_OPTIONAL_IMPORT_HUNKS)):
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'optional-import delta is not uniquely located')
    expected = EASY_OPTIONAL_IMPORT_SHA256 if reverse is None else EASY_OPTIONAL_IMPORT_BASE_SHA256
    assert _sha256_hex(source) == expected, 'optional-import delta result changed'
    if reverse is not None:
        assert source == base, 'optional-import inverse changed historical bytes'
    return source


# Exact reviewed PR108 additions, after (never instead of) the frozen lineages.
def _reviewed_pr108_source_delta(relative, filename, fixture_pin, base, reverse=None):
    raw = (ROOT/'tests/fixtures/pr108_reviewed_source_v1'/filename).read_bytes()
    assert _sha256_hex(raw) == fixture_pin, 'reviewed PR108 delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_pr108_source_delta/1'
    assert delta['source'] == relative, 'reviewed PR108 delta source changed'
    assert _sha256_hex(base) == delta['base_sha256'], 'reviewed PR108 delta base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed PR108 inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed PR108 delta is not uniquely located')
    expected = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == expected, 'reviewed PR108 delta result changed'
    if reverse is not None:
        assert source == base, 'reviewed PR108 inverse changed historical bytes'
    return source


def reviewed_root_train_policy_source(reverse=None):
    return _reviewed_pr108_source_delta(
        'fibernet/__init__.py', 'root_train_policy_delta.json',
        '3880421d6c46ef4337fc8da7a9d17b902eb776ad06dd02ade0fd427c33882d4f',
        reviewed_octet_fcc_facade(), reverse=reverse)


def reviewed_easy_train_policy_source(reverse=None):
    return _reviewed_pr108_source_delta(
        'fibernet/easy.py', 'easy_train_policy_delta.json',
        '2294f50bfe7ae438dc350e684c922bf5a79487a99940e6427ab94cf8a41b2784',
        reviewed_easy_optional_import_source(), reverse=reverse)


def reviewed_mechanical_json_scalar_source(reverse=None):
    return _reviewed_pr108_source_delta(
        'fibernet/sim/accelerated.py', 'mechanical_json_scalar_delta.json',
        '76fafbc61fca606ebbe1f7bb9f8f61b03913a93f80b993301efbe63ab64b136b',
        candidate_result_processing_source(), reverse=reverse)


# Exact optional-provider import boundary, appended after the frozen lineages.
TAICHI_IMPORT_BASE_SHA256 = '00ed5c3cdea3315e171b0e798e7a0ab177ef6e66ee22821e2d287084dc2de6fc'
TAICHI_IMPORT_RESULT_SHA256 = '68da6a68016ef7e13e45c3b2b42ac7d9b772fb849f65a6a1252d5617abe0f8dc'
_TAICHI_IMPORT_BEFORE = 'except ImportError:\n    HAS_TAICHI = False\n'
_TAICHI_IMPORT_AFTER = 'except ModuleNotFoundError as exc:\n    if exc.name != "taichi":\n        raise\n    HAS_TAICHI = False\n'


def reviewed_taichi_import_source(reverse=None):
    base = reviewed_mechanical_json_scalar_source()
    assert _sha256_hex(base) == TAICHI_IMPORT_BASE_SHA256, 'Taichi import base changed'
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == TAICHI_IMPORT_RESULT_SHA256, 'unreviewed Taichi import inverse input'
    before, after = _TAICHI_IMPORT_BEFORE.encode('utf-8'), _TAICHI_IMPORT_AFTER.encode('utf-8')
    if reverse is not None:
        before, after = after, before
    result = _replace_unique_bytes(source, before, after, 'Taichi import delta is not unique')
    expected = TAICHI_IMPORT_RESULT_SHA256 if reverse is None else TAICHI_IMPORT_BASE_SHA256
    assert _sha256_hex(result) == expected, 'Taichi import result changed'
    if reverse is not None:
        assert result == base, 'Taichi import inverse changed historical bytes'
    return result


# Exact accepted JSON and batch-input layers follow the frozen historical deltas.
# Their owners are unchanged from the separately reviewed source candidates.
JSON_HELPER_SHA256 = '4dd0c0b493e950762525c80f5e0f1b5dd116b96d3c39b1d01b1342de467aef27'


def reviewed_json_helper_source():
    raw = (ROOT/'fibernet/_json.py').read_bytes()
    assert _sha256_hex(raw) == JSON_HELPER_SHA256, 'reviewed JSON helper source changed'
    return raw


def _reviewed_release_input_delta(relative, filename, fixture_pin, base, reverse=None):
    raw = (ROOT/'tests/fixtures/release_input_contract_v1'/filename).read_bytes()
    assert _sha256_hex(raw) == fixture_pin, 'reviewed release input delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_release_input_source_delta/1'
    assert delta['source'] == relative, 'reviewed release input delta source changed'
    assert _sha256_hex(base) == delta['base_sha256'], 'reviewed release input delta base changed'
    reviewed_json_helper_source()
    source = base if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed release input inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed release input delta is not uniquely located')
    expected = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == expected, 'reviewed release input delta result changed'
    if reverse is not None:
        assert source == base, 'reviewed release input inverse changed historical bytes'
    return source


def reviewed_easy_json_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/easy.py', 'easy_json_delta.json',
        '1f998f4c1479bb263fbc01a5d88069f44fe6f0c96da7d68fea27dc23c6eabd5e', reviewed_easy_train_policy_source(), reverse=reverse)


def reviewed_api_json_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/api.py', 'api_json_delta.json',
        'a5257157afdb1603fe8ee37fbdbfe4ef4a6474ceac569462705ce9a4fee16287', reviewed_legacy_analysis_source(), reverse=reverse)


def reviewed_api_vtp_fields_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/api.py', 'api_vtp_fields_delta.json',
        'c5d7e9d36ca48f2ff38a30d3430080b796b2fa3af4086f13f6d1f5101c7759bc', reviewed_api_json_source(), reverse=reverse)


def reviewed_api_metamaterial_legacy_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/api.py', 'api_metamaterial_legacy_delta.json',
        'f82108a2c07533d620e86b8458b6071a4936d44a69dd9b76e197aa19d339a074', reviewed_api_vtp_fields_source(), reverse=reverse)


def reviewed_easy_batch_input_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/easy.py', 'easy_batch_input_delta.json',
        'a547b80934f858c5f379b9ec70168ee75831e042efac849d2cb4efcdaa9fbb10', reviewed_easy_json_source(), reverse=reverse)


def reviewed_easy_collision_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/easy.py', 'easy_output_collision_delta.json',
        '760844c40c4f3bd3f3547da98aca228a85df87e9f67ff100ea962ea95e520b6c', reviewed_easy_batch_input_source(), reverse=reverse)


def reviewed_easy_training_csv_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/easy.py', 'easy_training_csv_delta.json',
        '6361599c47d7021b2681397379da370d95e92d8bd130675b70def650b74b6a4a', reviewed_easy_collision_source(), reverse=reverse)


def reviewed_easy_training_csv_entry_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/easy.py', 'easy_training_csv_entry_delta.json',
        '5ea3fff7fbf252a51d1d225c5f0d37d7de116437eae66a10ca23bfa850c774dc', reviewed_easy_training_csv_source(), reverse=reverse)


def reviewed_easy_fem_material_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/easy.py', 'easy_fem_material_delta.json',
        '864ab51fb8391fcb244cfd9ecce1b208aad5be2b91634a3e94a11921c137381b', reviewed_easy_training_csv_entry_source(), reverse=reverse)


def reviewed_easy_batch_resume_collision_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/easy.py', 'easy_batch_resume_collision_delta.json',
        'e0324404630766cf22074a08c2ce41bea2e1f06b412d60f57b44cc6bbde9ff54', reviewed_easy_fem_material_source(), reverse=reverse)


def reviewed_easy_batch_saved_result_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/easy.py', 'easy_batch_saved_result_delta.json',
        '6bca57e639419c6855717e9a25a14c6ddb9bf2bb4ade99929376f97a6802ecd3', reviewed_easy_batch_resume_collision_source(), reverse=reverse)


def reviewed_easy_mapped_history_source(reverse=None):
    return _reviewed_release_input_delta(
        'fibernet/easy.py', 'easy_mapped_history_delta.json',
        '67a712e5a3387121f61ae06eb7c5016526c448d3c226a80d2ac9549d46160d9b', reviewed_easy_batch_saved_result_source(), reverse=reverse)


def restore_reviewed_release_easy_source(source):
    if source == reviewed_api_audit_batch_grips_20261230_source():
        source = reviewed_api_audit_batch_grips_20261230_source(reverse=source)
    if source == reviewed_api_audit_fem_20261230_easy_source():
        source = reviewed_api_audit_fem_20261230_easy_source(reverse=source)
    if source == reviewed_api_audit_20261229_p1_source('fibernet/easy.py'):
        source = reviewed_api_audit_20261229_p1_source('fibernet/easy.py', reverse=source)
    if source == reviewed_api_audit_20261229_easy_source():
        source = reviewed_api_audit_20261229_easy_source(reverse=source)
    if source == reviewed_easy_json_record_source():
        source = reviewed_easy_json_record_source(reverse=source)
    if source == reviewed_api_p1_source('fibernet/easy.py'):
        source = reviewed_api_p1_source('fibernet/easy.py', reverse=source)
    if source == reviewed_api_p0_source('fibernet/easy.py'):
        source = reviewed_api_p0_source('fibernet/easy.py', reverse=source)
    if source == reviewed_easy_mapped_history_source():
        source = reviewed_easy_mapped_history_source(reverse=source)
    if source == reviewed_easy_batch_saved_result_source():
        source = reviewed_easy_batch_saved_result_source(reverse=source)
    if source == reviewed_easy_batch_resume_collision_source():
        source = reviewed_easy_batch_resume_collision_source(reverse=source)
    source = reviewed_easy_fem_material_source(reverse=source)
    return reviewed_easy_json_source(reverse=reviewed_easy_batch_input_source(
        reverse=reviewed_easy_collision_source(
            reverse=reviewed_easy_training_csv_source(
                reverse=reviewed_easy_training_csv_entry_source(reverse=source)))))


# Exact API P0 corrections layer. Historical fixture bytes and pins are not
# modified: each admitted latest file has a unique, hash-pinned inverse to
# the complete immediately preceding reviewed source.
def reviewed_api_p0_source(relative, reverse=None):
    if relative == 'fibernet/sim/accelerated.py':
        filename = 'accelerated_delta.json'
        fixture_pin = 'f5ed09b2b9e7f2210e3e6122a53befc118a5e992c5eb6c9d04eba3a0d2ba3b11'
        prior = reviewed_compute_detailed_validation_source()
    elif relative == 'fibernet/easy.py':
        filename = 'easy_delta.json'
        fixture_pin = 'fbbf6ed37d23fadbf549531ef11d7f70caa764939390714714705f9b7ba2d24b'
        prior = reviewed_easy_mapped_history_source()
    else:
        raise ValueError('unreviewed API P0 source path')
    raw = (ROOT/'tests/fixtures/api_p0_contract_v1'/filename).read_bytes()
    assert _sha256_hex(raw) == fixture_pin, 'reviewed API P0 delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_p0_source_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256'], 'reviewed API P0 base changed'
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed API P0 inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed API P0 delta is not uniquely located')
    expected = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == expected, 'reviewed API P0 delta result changed'
    if reverse is not None:
        assert source == prior, 'reviewed API P0 inverse changed historical bytes'
    return source


def reviewed_api_p1_source(relative, reverse=None):
    if relative == 'fibernet/sim/accelerated.py':
        filename = 'accelerated_delta.json'
        fixture_pin = 'e6a6ac72ed1bbc74445f5f405f7995b92f2c70244ad95ff5e0cfe9ec345a6033'
        prior = reviewed_api_p0_source(relative)
    elif relative == 'fibernet/easy.py':
        filename = 'easy_delta.json'
        fixture_pin = 'e1da34a213ae13b91e570921bc28e86e37a138a0205cb27226722aad93fb6b31'
        prior = reviewed_api_p0_source(relative)
    else:
        raise ValueError('unreviewed API P1 source path')
    raw = (ROOT/'tests/fixtures/api_p1_contract_v1'/filename).read_bytes()
    assert _sha256_hex(raw) == fixture_pin, 'reviewed API P1 delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_p1_source_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256'], 'reviewed API P1 base changed'
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed API P1 inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed API P1 delta is not uniquely located')
    expected = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == expected, 'reviewed API P1 delta result changed'
    if reverse is not None:
        assert source == prior, 'reviewed API P1 inverse changed historical bytes'
    return source


def reviewed_easy_json_record_source(reverse=None):
    """Reconstruct or invert the exact shared native-record admission over reviewed P1."""
    relative = 'fibernet/easy.py'
    filename = 'easy_delta.json'
    fixture_pin = '183aa3f5841db79e57a984f71c39998d1413052b5dc0d16576740dbb0736e60e'
    prior = reviewed_api_p1_source(relative)
    raw = (ROOT/'tests/fixtures/api_easy_json_record_v1'/filename).read_bytes()
    assert _sha256_hex(raw) == fixture_pin, 'reviewed easy JSON record delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_easy_json_record_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256'], 'reviewed easy JSON record base changed'
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed easy JSON record inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed easy JSON record delta is not uniquely located')
    expected = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == expected, 'reviewed easy JSON record delta result changed'
    if reverse is not None:
        assert source == prior, 'reviewed easy JSON record inverse changed historical bytes'
    return source



def reviewed_api_audit_20261229_easy_source(reverse=None):
    """Exactly reconstruct the reviewed CSV extraction and batch path ownership."""
    relative = 'fibernet/easy.py'
    prior = reviewed_easy_json_record_source()
    raw = (ROOT/'tests/fixtures/api_audit_20261229_v1/easy_delta.json').read_bytes()
    assert _sha256_hex(raw) == '885909af271f45c8600e424c2a6509341ab89a8a64bc1380cc02a65841d936e8', 'reviewed audit easy delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_audit_20261229_easy_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256']
    # The CSV validator was moved out of easy.py; its newly reviewed owner
    # must also be the exact bytes, not an unverified substitute.
    helper = restore_audit_data_validator_source()
    assert _sha256_hex(helper) == '4e87b43633caa92fbd111991cdea00a33f5168fdfce6bd1de35c014b62543872', 'reviewed audit data validator changed'
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed audit easy inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed audit easy delta is not uniquely located')
    expected = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == expected
    if reverse is not None:
        assert source == prior
    return source


def _reviewed_api_audit_20261229_p1_delta(relative, source, *, reverse=False):
    raw = (ROOT/'tests/fixtures/api_audit_20261229_p1_v1/source_delta.json').read_bytes()
    assert _sha256_hex(raw) == '4bb19905c4e22aa3f47d517f78bbf2429d3a8de8fb630842b6db9151b6cc971c', 'reviewed audit P1 source delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_audit_20261229_p1_delta/1'
    record = delta['sources'][relative]
    source_key, result_key = ('result_sha256', 'base_sha256') if reverse else ('base_sha256', 'result_sha256')
    assert _sha256_hex(source) == record[source_key], 'unreviewed audit P1 source delta input: ' + relative
    for hunk in (reversed(record['hunks']) if reverse else record['hunks']):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed audit P1 delta not uniquely located')
    assert _sha256_hex(source) == record[result_key], 'reviewed audit P1 delta result changed: ' + relative
    return source


def restore_audit_data_validator_source():
    relative = 'fibernet/utils/_data_validation.py'
    raw = (ROOT/relative).read_bytes()
    if _sha256_hex(raw) == '4e87b43633caa92fbd111991cdea00a33f5168fdfce6bd1de35c014b62543872':
        return raw
    assert _sha256_hex(raw) == 'e3b215e8ebbac6814ae355804ea35693656ec353049454b1304e64e0f9c99804', 'reviewed audit data validator changed'
    prior = _reviewed_api_audit_20261229_p1_delta(relative, raw, reverse=True)
    assert _sha256_hex(prior) == '4e87b43633caa92fbd111991cdea00a33f5168fdfce6bd1de35c014b62543872'
    return prior


def reviewed_api_audit_fem_20261230_easy_source(reverse=None):
    """Pin the explicit physical FEM loading/fixture correction over the exact prior."""
    relative = 'fibernet/easy.py'
    prior = reviewed_api_audit_20261229_p1_source(relative)
    raw = (ROOT/'tests/fixtures/api_audit_fem_20261230_v1/easy_delta.json').read_bytes()
    assert _sha256_hex(raw) == 'e8d1e2ef12d9da612b8ad97183500fc872983412be61b9fd493131320709d8ae', 'reviewed FEM audit easy delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_audit_fem_20261230_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256']
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed FEM audit inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed FEM audit delta not uniquely located')
    assert _sha256_hex(source) == delta['result_sha256' if reverse is None else 'base_sha256']
    if reverse is not None:
        assert source == prior
    return source


def reviewed_api_audit_batch_grips_20261230_source(reverse=None):
    """Pin the high-level automatic spring-grip result admission over exact FEM audit source."""
    relative = 'fibernet/easy.py'
    prior = reviewed_api_audit_fem_20261230_easy_source()
    raw = (ROOT/'tests/fixtures/api_audit_batch_grips_20261230_v1/easy_delta.json').read_bytes()
    assert _sha256_hex(raw) == '5db1a1cb61cdf78a693f06584e20c5d3ca148ec6823baa1b59d37cab814c68f7', 'reviewed batch grip audit delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_audit_batch_grips_20261230_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256']
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed batch grip audit inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed batch grip audit delta not uniquely located')
    assert _sha256_hex(source) == delta['result_sha256' if reverse is None else 'base_sha256']
    if reverse is not None:
        assert source == prior
    return source


def reviewed_api_audit_dynamics_20261230_source(reverse=None):
    """Pin the unsupported legacy dynamics guard over the exact prior."""
    relative = 'fibernet/api.py'
    prior = reviewed_api_audit_20261229_p1_source(relative)
    raw = (ROOT/'tests/fixtures/api_audit_fem_20261230_v1/api_delta.json').read_bytes()
    assert _sha256_hex(raw) == 'b41df895d07bc96c93668c4e78f920b6455fa92e7a4fc6144432ed1299e6562a', 'reviewed dynamics audit API delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_audit_fem_20261230_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256']
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed dynamics audit inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed dynamics audit delta not uniquely located')
    assert _sha256_hex(source) == delta['result_sha256' if reverse is None else 'base_sha256']
    if reverse is not None:
        assert source == prior
    return source


def reviewed_api_audit_20261229_p1_source(relative, reverse=None):
    if relative == 'fibernet/api.py':
        prior = reviewed_api_metamaterial_legacy_source()
    elif relative == 'fibernet/easy.py':
        prior = reviewed_api_audit_20261229_easy_source()
        # The new numerical/column guards depend on the exact helper owner.
        reviewed_api_audit_20261229_p1_source('fibernet/utils/_data_validation.py')
    elif relative == 'fibernet/utils/_data_validation.py':
        prior = restore_audit_data_validator_source()
    elif relative == 'fibernet/sim/accelerated.py':
        prior = reviewed_spring_bool_compat_source()
        reviewed_api_audit_20261229_p1_source('fibernet/core/_fem_row_identity.py')
    elif relative == 'fibernet/core/_fem_row_identity.py':
        current = (ROOT/relative).read_bytes()
        prior = _reviewed_api_audit_20261229_p1_delta(relative, current, reverse=True)
    else:
        raise ValueError('unreviewed audit P1 source path')
    if reverse is None:
        result = _reviewed_api_audit_20261229_p1_delta(relative, prior)
        if relative in ('fibernet/utils/_data_validation.py', 'fibernet/core/_fem_row_identity.py'):
            assert result == (ROOT/relative).read_bytes(), 'reviewed audit P1 helper changed: '+relative
        return result
    if relative == 'fibernet/easy.py' and reverse == reviewed_api_audit_batch_grips_20261230_source():
        reverse = reviewed_api_audit_batch_grips_20261230_source(reverse=reverse)
    if relative == 'fibernet/easy.py' and reverse == reviewed_api_audit_fem_20261230_easy_source():
        reverse = reviewed_api_audit_fem_20261230_easy_source(reverse=reverse)
    if relative == 'fibernet/api.py' and reverse == reviewed_api_audit_dynamics_20261230_source():
        reverse = reviewed_api_audit_dynamics_20261230_source(reverse=reverse)
    restored = _reviewed_api_audit_20261229_p1_delta(relative, reverse, reverse=True)
    assert restored == prior
    return restored

def reviewed_api_149_source(reverse=None):
    """Reconstruct or invert the exact input-domain correction over reviewed P1."""
    relative = 'fibernet/sim/accelerated.py'
    filename = 'accelerated_delta.json'
    fixture_pin = 'b0889e8dd3faab1aab7a786e4758ddda6fac47f98fb3b8dc7eb4e5d174da1c04'
    prior = reviewed_api_p1_source(relative)
    raw = (ROOT/'tests/fixtures/api_149_contract_v1'/filename).read_bytes()
    assert _sha256_hex(raw) == fixture_pin, 'reviewed API 149 delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_149_source_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256'], 'reviewed API 149 base changed'
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed API 149 inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed API 149 delta is not uniquely located')
    expected = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == expected, 'reviewed API 149 delta result changed'
    if reverse is not None:
        assert source == prior, 'reviewed API 149 inverse changed historical bytes'
    return source


def reviewed_api_018_source(reverse=None):
    """Reconstruct or invert the exact grip-provenance correction over reviewed 149."""
    relative = 'fibernet/sim/accelerated.py'
    filename = 'accelerated_delta.json'
    fixture_pin = '0c49ba4b4f18a224a6c0846ccb5d5a33fe001e9577c86a236477e42b3d1e3aaf'
    prior = reviewed_api_149_source()
    raw = (ROOT/'tests/fixtures/api_018_contract_v1'/filename).read_bytes()
    assert _sha256_hex(raw) == fixture_pin, 'reviewed API 018 delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_api_018_source_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256'], 'reviewed API 018 base changed'
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed API 018 inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed API 018 delta is not uniquely located')
    expected = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == expected, 'reviewed API 018 delta result changed'
    if reverse is not None:
        assert source == prior, 'reviewed API 018 inverse changed historical bytes'
    return source


def reviewed_spring_bool_compat_source(reverse=None):
    """Reconstruct or invert only legacy boolean spring stiffness compatibility over reviewed 018."""
    relative = 'fibernet/sim/accelerated.py'
    filename = 'accelerated_delta.json'
    fixture_pin = '6ba681f9ab9e6061f025abec97343eadfbf6038ccf95094ba68c5b0db0549ac7'
    prior = reviewed_api_018_source()
    raw = (ROOT/'tests/fixtures/api_spring_bool_compat_v1'/filename).read_bytes()
    assert _sha256_hex(raw) == fixture_pin, 'reviewed spring boolean compatibility delta fixture changed'
    delta = json.loads(raw)
    assert delta['schema'] == 'reviewed_spring_bool_compat_source_delta/1'
    assert delta['source'] == relative
    assert _sha256_hex(prior) == delta['base_sha256'], 'reviewed spring boolean compatibility base changed'
    source = prior if reverse is None else reverse
    if reverse is not None:
        assert _sha256_hex(source) == delta['result_sha256'], 'unreviewed spring boolean compatibility inverse input'
    for hunk in (delta['hunks'] if reverse is None else reversed(delta['hunks'])):
        before, after = hunk['before'].encode('utf-8'), hunk['after'].encode('utf-8')
        if reverse is not None:
            before, after = after, before
        source = _replace_unique_bytes(source, before, after, 'reviewed spring boolean compatibility delta is not uniquely located')
    expected = delta['result_sha256'] if reverse is None else delta['base_sha256']
    assert _sha256_hex(source) == expected, 'reviewed spring boolean compatibility delta result changed'
    if reverse is not None:
        assert source == prior, 'reviewed spring boolean compatibility inverse changed historical bytes'
    return source


def restore_api_p0_accelerated(source):
    if source == reviewed_api_audit_20261229_p1_source('fibernet/sim/accelerated.py'):
        source = reviewed_api_audit_20261229_p1_source('fibernet/sim/accelerated.py', reverse=source)
    if source == reviewed_spring_bool_compat_source():
        source = reviewed_spring_bool_compat_source(reverse=source)
    if source == reviewed_api_018_source():
        source = reviewed_api_018_source(reverse=source)
    if source == reviewed_api_149_source():
        source = reviewed_api_149_source(reverse=source)
    if source == reviewed_api_p1_source('fibernet/sim/accelerated.py'):
        source = reviewed_api_p1_source('fibernet/sim/accelerated.py', reverse=source)
    return reviewed_api_p0_source('fibernet/sim/accelerated.py', reverse=source)


API_P1_HELPER_PINS = {
    'fibernet/sim/_spring_runtime_contract.py': 'bab6e15bcef23682a505ab675ba1ec2fce0b7e9ced4e87527dd4a9d043d56cd9',
    'fibernet/sim/_fem_result_validation.py': 'fce13a68ab2eb621d0c83fdf37bb0f0fa24a9d1d341204c2e8ac84618c92b8d7',
}


def require_public_source(relative, raw):
    if relative == 'fibernet/core/_fem_row_identity.py':
        assert raw in (reviewed_api_audit_20261229_p1_source(relative),
                       reviewed_api_audit_20261229_p1_source(relative, reverse=(ROOT/relative).read_bytes())), 'public source bytes changed: '+relative
        return
    if relative == 'fibernet/utils/_data_validation.py':
        assert raw in (restore_audit_data_validator_source(),
                       reviewed_api_audit_20261229_p1_source(relative)), 'public source bytes changed: '+relative
        return
    if relative in API_P1_HELPER_PINS:
        assert hashlib.sha256(raw).hexdigest() == API_P1_HELPER_PINS[relative], 'public source bytes changed: '+relative
        return
    if relative == 'fibernet/_json.py':
        assert raw == reviewed_json_helper_source(), 'public source bytes changed: '+relative
        return
    if relative == 'fibernet/__init__.py':
        assert raw in (public_baseline(relative).read_bytes(), reviewed_facade(relative), reviewed_fiber_network_profile_facade(), reviewed_octet_fcc_facade(), reviewed_root_train_policy_source()), 'public source bytes changed: '+relative
        return
    if relative == 'fibernet/sim/__init__.py':
        assert raw in (prior_sim_facade(), reviewed_facade(relative), reviewed_nodal_controls_facade(), reviewed_thermoelastic_facade(), reviewed_lammps_capability_facade(), reviewed_archived_ge_facade()), 'public source bytes changed: '+relative
        return
    if relative == 'fibernet/easy.py':
        assert raw in (public_baseline(relative).read_bytes(), reviewed_easy_stretch_ratio_source(), reviewed_easy_rl_failure_source(), reviewed_taichi_geometry_source(relative), reviewed_easy_show_source(), reviewed_easy_batch_report_source(), reviewed_easy_optional_import_source(), reviewed_easy_train_policy_source(), reviewed_easy_json_source(), reviewed_easy_batch_input_source(), reviewed_easy_collision_source(), reviewed_easy_training_csv_source(), reviewed_easy_training_csv_entry_source(), reviewed_easy_fem_material_source(), reviewed_easy_batch_resume_collision_source(), reviewed_easy_batch_saved_result_source(), reviewed_easy_mapped_history_source(), reviewed_api_p0_source(relative), reviewed_api_p1_source(relative), reviewed_easy_json_record_source(), reviewed_api_audit_20261229_easy_source(), reviewed_api_audit_20261229_p1_source(relative), reviewed_api_audit_fem_20261230_easy_source(), reviewed_api_audit_batch_grips_20261230_source()), 'public source bytes changed: '+relative
        return
    if relative == 'fibernet/api.py':
        assert raw in (public_baseline(relative).read_bytes(), reviewed_native_io_source(), reviewed_legacy_analysis_source(), reviewed_api_json_source(), reviewed_api_vtp_fields_source(), reviewed_api_metamaterial_legacy_source(), reviewed_api_audit_20261229_p1_source(relative), reviewed_api_audit_dynamics_20261230_source()), 'public source bytes changed: '+relative
        return
    if relative in FACADE_PINS:
        prior = prior_sim_facade() if relative == 'fibernet/sim/__init__.py' else public_baseline(relative).read_bytes()
        assert raw in (prior, reviewed_facade(relative)), 'public source bytes changed: '+relative
        return
    expected=public_baseline(relative).read_bytes()
    if relative == 'fibernet/sim/accelerated.py':
        # Negative cases compare full source files. Keep exact matching, but do
        # not ask pytest to render the intentionally rejected byte payloads.
        allowed = (expected, reviewed_result_identity_source(), reviewed_spring_provenance_source(), reviewed_taichi_geometry_source(relative), reviewed_saved_energy_diagnostics_source(), reviewed_lammps_metadata_source(), reviewed_taichi_controls_source(), reviewed_lammps_reference_source(), candidate_result_processing_source(), reviewed_mechanical_json_scalar_source(), reviewed_taichi_import_source(), candidate_compute_detailed_validation_source(), reviewed_compute_detailed_validation_source(), reviewed_api_p0_source(relative), reviewed_api_p1_source(relative), reviewed_api_149_source(), reviewed_api_018_source(), reviewed_spring_bool_compat_source(), reviewed_api_audit_20261229_p1_source(relative))
        if raw not in allowed:
            raise AssertionError('public source bytes changed: '+relative)
        return
    if relative in PUBLIC_MODULES[3:] or relative in API_V2_MODULES:
        assert raw==expected, 'public source bytes changed: '+relative
        return
    if raw==expected:
        return
    assert canonical_ast(ast.parse(raw.decode('utf-8')))==canonical_ast(
        ast.parse(expected.decode('utf-8'))), 'public source structure changed: '+relative

def isolated_spring_runtime_symbols():
    """Execute the exact reviewed stdlib-only helper, never mock the guard."""
    relative = 'fibernet/sim/_spring_runtime_contract.py'
    raw = (ROOT/relative).read_bytes()
    require_public_source(relative, raw)
    namespace = {'__name__': '_isolated_spring_runtime_contract'}
    exec(compile(raw, relative, 'exec'), namespace)
    return {'_nonreentrant_dynamics': namespace['nonreentrant_dynamics'],
            'PreparedSchedule': namespace['PreparedSchedule']}


LAMMPS_PREFIXES={
    '_validate_result_state': """if isinstance(result.dynamics_state, dict) and result.dynamics_state.get("schema") in ("lammps_harmonic_state/1", "lammps_cg_state/1"):
    from ._lammps_result import validate_result
    return validate_result(result)
""",
    '_dynamics_state_summary': """if isinstance(value, dict) and value.get("schema") in ("lammps_harmonic_state/1", "lammps_cg_state/1"):
    from ._lammps_result import state_summary
    return state_summary(value)
""",
    'SimResult.compute_detailed': """if self.metadata.get('backend') == 'lammps':
    raise ValueError('LAMMPS results use explicit equilibrium lengths; geometric-rest recomputation is unsupported')
""",
}

def remove_public_lammps_branch(function, key):
    """Check the readable routing contract before removing its one prefix."""
    node=copy.deepcopy(function)
    if key == 'SimResult.compute_detailed':
        node = normalize_result_identity_method(node)
    index=1 if (node.body and isinstance(node.body[0],ast.Expr) and
                isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str)) else 0
    if key == 'SimResult.compute_detailed':
        reference=ast.parse(public_baseline('fibernet/sim/accelerated.py').read_text(encoding='utf-8'))
        result=next(n for n in reference.body if getattr(n,'name',None)=='SimResult')
        method=next(n for n in result.body if getattr(n,'name',None)=='compute_detailed')
        assert canonical_ast(node.body[index])==canonical_ast(method.body[index]), 'material result prefix changed'
        del node.body[index]
    expected=ast.parse(LAMMPS_PREFIXES[key]).body[0]
    assert canonical_ast(node.body[index])==canonical_ast(expected), key
    del node.body[index]
    return node


@lru_cache(maxsize=16)
def _qualified_simresult_source(raw):
    """Retain exact class bytes only after checking the entire source AST."""
    tree = ast.parse(raw)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SimResult']
    assert len(classes) == 1, 'expected one SimResult class'
    cls = classes[0]
    start = min([cls.lineno] + [n.lineno for n in cls.decorator_list])
    lines = raw.splitlines(keepends=True)
    return b''.join(lines[start-1:cls.end_lineno])


def _fresh_simresult(raw):
    return next(n for n in ast.parse(_qualified_simresult_source(raw)).body
                if isinstance(n, ast.ClassDef) and n.name == 'SimResult')


def restore_historical_save(result_node):
    """Validate the public result contract before comparing the old remainder."""
    node = copy.deepcopy(result_node)
    current018 = _fresh_simresult(reviewed_api_018_source())
    prior149 = _fresh_simresult(reviewed_api_149_source())
    method018 = next(n for n in current018.body if getattr(n, 'name', None) == 'to_dict')
    method149 = next(n for n in prior149.body if getattr(n, 'name', None) == 'to_dict')
    writer = next(n for n in node.body if getattr(n, 'name', None) == 'to_dict')
    if canonical_ast(writer) == canonical_ast(method018):
        node.body[node.body.index(writer)] = method149
    p1_result = _fresh_simresult(reviewed_api_p1_source('fibernet/sim/accelerated.py'))
    p0_result = _fresh_simresult(reviewed_api_p0_source('fibernet/sim/accelerated.py'))
    for index, child in enumerate(node.body):
        name = getattr(child, 'name', None)
        if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name) and child.target.id == 'max_force':
            matching = lambda n: isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == 'max_force'
        elif name in ('to_dict', 'load'):
            matching = lambda n: getattr(n, 'name', None) == name
        else:
            continue
        current = next(n for n in p1_result.body if matching(n))
        previous = next(n for n in p0_result.body if matching(n))
        if canonical_ast(child) == canonical_ast(current):
            node.body[index] = previous
    node=remove_reviewed_saved_energy_diagnostics(remove_reviewed_lammps_reference(node))
    expected_result=_fresh_simresult(public_baseline('fibernet/sim/accelerated.py').read_bytes())
    save=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='save')
    expected_save=next(n for n in expected_result.body if isinstance(n,ast.FunctionDef) and n.name=='save')
    assert canonical_ast(save)==canonical_ast(expected_save), 'public result writer changed'
    baseline=(ROOT/'tests/fixtures/observer_prior71_accelerated.txt').read_bytes()
    old_result=_fresh_simresult(baseline)
    old_save=next(n for n in old_result.body if isinstance(n,ast.FunctionDef) and n.name=='save')
    node.body[node.body.index(save)]=old_save
    # Match full approved methods, including the independently reviewed spring
    # metadata delta, before comparing the historical engine. No loose removal.
    provenance_result = _fresh_simresult(reviewed_spring_provenance_source())
    metadata_result = _fresh_simresult(reviewed_lammps_metadata_source())
    processing_result = _fresh_simresult(candidate_result_processing_source())
    for name in ('to_dict', 'load'):
        method=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==name)
        expected_method=next(n for n in expected_result.body if isinstance(n,ast.FunctionDef) and n.name==name)
        provenance_method=next(n for n in provenance_result.body if isinstance(n,ast.FunctionDef) and n.name==name)
        metadata_method=next(n for n in metadata_result.body if isinstance(n,ast.FunctionDef) and n.name==name)
        processing_method = next(n for n in processing_result.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert canonical_ast(method) in (canonical_ast(expected_method), canonical_ast(provenance_method), canonical_ast(metadata_method), canonical_ast(processing_method)), 'public result method changed: '+name
        old_method=next(n for n in old_result.body if isinstance(n,ast.FunctionDef) and n.name==name)
        node.body[node.body.index(method)]=old_method
    detailed=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='compute_detailed')
    node.body[node.body.index(detailed)]=remove_public_lammps_branch(detailed,'SimResult.compute_detailed')
    return node


class ReleaseInputSourceAdmission(unittest.TestCase):
    CASES = (
        ('fibernet/easy.py', reviewed_easy_json_source, reviewed_easy_train_policy_source, 'easy_json_delta.json'),
        ('fibernet/api.py', reviewed_api_json_source, reviewed_legacy_analysis_source, 'api_json_delta.json'),
        ('fibernet/api.py', reviewed_api_vtp_fields_source, reviewed_api_json_source, 'api_vtp_fields_delta.json'),
        ('fibernet/api.py', reviewed_api_metamaterial_legacy_source, reviewed_api_vtp_fields_source, 'api_metamaterial_legacy_delta.json'),
        ('fibernet/easy.py', reviewed_easy_batch_input_source, reviewed_easy_json_source, 'easy_batch_input_delta.json'),
        ('fibernet/easy.py', reviewed_easy_collision_source, reviewed_easy_batch_input_source, 'easy_output_collision_delta.json'),
        ('fibernet/easy.py', reviewed_easy_training_csv_source, reviewed_easy_collision_source, 'easy_training_csv_delta.json'),
        ('fibernet/easy.py', reviewed_easy_training_csv_entry_source, reviewed_easy_training_csv_source, 'easy_training_csv_entry_delta.json'),
        ('fibernet/easy.py', reviewed_easy_fem_material_source, reviewed_easy_training_csv_entry_source, 'easy_fem_material_delta.json'),
        ('fibernet/easy.py', reviewed_easy_batch_resume_collision_source, reviewed_easy_fem_material_source, 'easy_batch_resume_collision_delta.json'),
        ('fibernet/easy.py', reviewed_easy_batch_saved_result_source, reviewed_easy_batch_resume_collision_source, 'easy_batch_saved_result_delta.json'),
        ('fibernet/easy.py', reviewed_easy_mapped_history_source, reviewed_easy_batch_saved_result_source, 'easy_mapped_history_delta.json'),
    )

    def test_exact_accepted_layers_and_historical_versions(self):
        for relative, build, previous, filename in self.CASES:
            with self.subTest(source=relative, layer=filename):
                current, prior = build(), previous()
                self.assertNotEqual(current, prior)
                self.assertEqual(build(reverse=current), prior)
                require_public_source(relative, current)
                require_public_source(relative, prior)
                with self.assertRaises(AssertionError):
                    build(reverse=prior)
        self.assertEqual(reviewed_easy_mapped_history_source(), reviewed_api_p0_source('fibernet/easy.py', reverse=reviewed_api_p1_source('fibernet/easy.py', reverse=reviewed_easy_json_record_source(reverse=reviewed_api_audit_20261229_easy_source(reverse=reviewed_api_audit_20261229_p1_source('fibernet/easy.py', reverse=(ROOT/'fibernet/easy.py').read_bytes()))))))
        self.assertEqual(reviewed_api_metamaterial_legacy_source(), reviewed_api_audit_20261229_p1_source('fibernet/api.py', reverse=(ROOT/'fibernet/api.py').read_bytes()))
        self.assertEqual(restore_reviewed_release_easy_source((ROOT/'fibernet/easy.py').read_bytes()),
                         reviewed_easy_train_policy_source())
        require_public_source('fibernet/_json.py', reviewed_json_helper_source())

    def test_unreviewed_source_bytes_are_rejected(self):
        for relative, build, previous, filename in self.CASES:
            raw = build()
            mutations = [raw + b'\npass\n', raw + b'\n# unreviewed\n',
                         raw.replace(b'\n', b'\r\n'),
                         raw.replace(b'object_pairs_hook=_unique_json_object_pairs',
                                     b'object_pairs_hook=dict', 1)]
            if filename == 'api_vtp_fields_delta.json':
                # Removing this layer exactly restores an admitted historical
                # source; the inverse-input check above already rejects that
                # prior source as an inverse input for this newer layer.
                mutations.append(raw.replace(
                    b'to_vtk_xml(network, filename, **kwargs)',
                    b'to_vtk_xml(network, filename, **{})', 1))
            if filename == 'api_metamaterial_legacy_delta.json':
                before = b'factory = getattr(gen, unit_cell)'
                self.assertEqual(raw.count(before), 1)
                mutations.append(raw.replace(before, b'factory = gen.metamaterial_2d', 1))
            if filename == 'easy_batch_input_delta.json':
                mutations.append(raw.replace(b'configs = _batch_config_inputs(configs)',
                                             b'configs = list(configs)', 1))
            if filename == 'easy_batch_resume_collision_delta.json':
                for before, after in (
                    (b'outputs = [csv_file] + [output_path / f"{path.stem}_result.json" for path in json_files]',
                     b'outputs = [csv_file] + [output_path / f"{path.stem}_result.json" for path in pending]'),
                    (b'    if not pending:\n        return str(csv_file)\n',
                     b'    if False:\n        return str(csv_file)\n'),
                    (b'"keep input and output directories separate")',
                     b'"choose a different output directory")'),
                ):
                    self.assertEqual(raw.count(before), 1)
                    mutations.append(raw.replace(before, after, 1))
            if filename == 'easy_batch_saved_result_delta.json':
                for before, after in (
                    (b'if _batch_saved_sim_result(raw):', b'if False:'),
                    (b'if row["success"] != "True" or name in input_hashes:', b'if False:'),
                    (b"{'version', 'nodes', 'edges'} & value.keys()", b"False"),
                ):
                    self.assertEqual(raw.count(before), 1)
                    mutations.append(raw.replace(before, after, 1))
            if filename == 'easy_mapped_history_delta.json':
                for before, after in (
                    (b'save_path and isinstance(kwargs.get("material"), dict)',
                     b'save_path or isinstance(kwargs.get("material"), dict)'),
                    (b'raise ValueError("mapped history persistence is unsupported; use in-memory continuation")',
                     b'pass'),
                ):
                    self.assertEqual(raw.count(before), 1)
                    mutations.append(raw.replace(before, after, 1))
            if filename == 'easy_fem_material_delta.json':
                for before, after in (
                    (b'kwargs.get("material_mode") == "graph"', b'False'),
                    (b'("E" in kwargs or "nu" in kwargs)', b'("E" in kwargs and "nu" in kwargs)'),
                    (b'("E" in kwargs or "nu" in kwargs)', b'("E" in kwargs)'),
                    (b'("E" in kwargs or "nu" in kwargs)', b'("nu" in kwargs)'),
                    (b'raise ValueError("graph material mode cannot be combined with explicit E or nu")', b'pass'),
                    (b'E = kwargs.pop("E", 1e9)', b'E = kwargs.pop("E", 2e9)'),
                ):
                    self.assertEqual(raw.count(before), 1)
                    mutations.append(raw.replace(before, after, 1))
            for changed in mutations:
                with self.subTest(layer=filename, tail=changed[-40:]):
                    self.assertNotEqual(raw, changed)
                    with self.assertRaises(AssertionError):
                        require_public_source(relative, changed)
                    with self.assertRaises(AssertionError):
                        build(reverse=changed)

    def test_each_delta_fixture_is_not_self_accepting(self):
        original = Path.read_bytes
        for relative, build, previous, filename in self.CASES:
            fixture = ROOT/'tests/fixtures/release_input_contract_v1'/filename
            def changed_read(path):
                raw = original(path)
                return raw + b'\n' if path == fixture else raw
            with self.subTest(layer=filename), patch.object(Path, 'read_bytes', changed_read):
                with self.assertRaisesRegex(AssertionError, 'release input delta fixture changed'):
                    build()

    def test_new_json_dependency_is_exact_and_not_self_accepting(self):
        original = Path.read_bytes
        fixture = ROOT/'fibernet/_json.py'
        def changed_read(path):
            raw = original(path)
            return raw + b'\n# changed helper\n' if path == fixture else raw
        with patch.object(Path, 'read_bytes', changed_read):
            for relative, build, previous, filename in self.CASES:
                with self.subTest(layer=filename), self.assertRaisesRegex(
                        AssertionError, 'reviewed JSON helper source changed'):
                    build()
        with self.assertRaises(AssertionError):
            require_public_source('fibernet/_json.py', original(fixture) + b'\n')

    def test_public_signatures_and_unrelated_definitions_are_unchanged(self):
        expected_changes = {
            'easy_json_delta.json': ({'_batch_graph_from_bytes'}, set()),
            'api_json_delta.json': ({'load'}, set()),
            'api_vtp_fields_delta.json': ({'export'}, set()),
            'api_metamaterial_legacy_delta.json': ({'create_metamaterial'}, set()),
            'easy_batch_input_delta.json': ({'batch_simulate'}, {'_batch_config_inputs'}),
            'easy_output_collision_delta.json': ({'batch_simulate_from_json'}, set()),
            'easy_training_csv_delta.json': ({'train_model'}, set()),
            'easy_training_csv_entry_delta.json': ({'train_model'}, {'_model_save_overwrites_csv'}),
            'easy_fem_material_delta.json': ({'simulate'}, set()),
            'easy_mapped_history_delta.json': ({'simulate'}, set()),
            'easy_batch_resume_collision_delta.json': ({'batch_simulate_from_json'}, set()),
            'easy_batch_saved_result_delta.json': ({'batch_simulate_from_json'}, {'_batch_saved_sim_result'}),
        }
        for relative, build, previous, filename in self.CASES:
            old, new = ast.parse(previous()), ast.parse(build())
            old_defs = {n.name: n for n in old.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            new_defs = {n.name: n for n in new.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            changed, added = expected_changes[filename]
            with self.subTest(layer=filename):
                self.assertEqual(set(old_defs) - set(new_defs), set())
                self.assertEqual(set(new_defs) - set(old_defs), added)
                self.assertEqual({name for name in old_defs if canonical_ast(old_defs[name]) !=
                                  canonical_ast(new_defs[name])}, changed)
                for name in old_defs:
                    if isinstance(old_defs[name], ast.FunctionDef):
                        self.assertEqual(canonical_ast(old_defs[name].args), canonical_ast(new_defs[name].args))
                        self.assertEqual(canonical_ast(old_defs[name].returns), canonical_ast(new_defs[name].returns))


class PR108ReviewedSourceAdmission(unittest.TestCase):
    CASES = (
        ('fibernet/__init__.py', reviewed_root_train_policy_source, reviewed_octet_fcc_facade, 'root_train_policy_delta.json'),
        ('fibernet/easy.py', reviewed_easy_train_policy_source, reviewed_easy_optional_import_source, 'easy_train_policy_delta.json'),
        ('fibernet/sim/accelerated.py', reviewed_mechanical_json_scalar_source, candidate_result_processing_source, 'mechanical_json_scalar_delta.json'),
    )

    def test_exact_forward_inverse_and_historical_admission(self):
        for relative, build, previous, filename in self.CASES:
            with self.subTest(source=relative):
                current = build()
                prior = previous()
                actual = (ROOT/relative).read_bytes()
                if relative == 'fibernet/sim/accelerated.py':
                    actual = reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(actual)))
                elif relative == 'fibernet/easy.py':
                    actual = restore_reviewed_release_easy_source(actual)
                self.assertEqual(current, actual)
                self.assertEqual(build(reverse=current), prior)
                self.assertNotEqual(current, prior)
                require_public_source(relative, current)
                require_public_source(relative, prior)
                with self.assertRaises(AssertionError):
                    build(reverse=prior)

    def test_exact_current_easy_wildcard_extension(self):
        tree = ast.parse(reviewed_easy_train_policy_source())
        extra = [n for n in tree.body if isinstance(n, ast.AugAssign)
                 and isinstance(n.target, ast.Name) and n.target.id == '__all__']
        self.assertEqual(len(extra), 1)
        self.assertEqual(ast.literal_eval(extra[0].value),
                         ['render_graph', 'render_deformation', 'train_policy'])

    def test_unreviewed_addition_mutations_are_rejected(self):
        for relative, build, previous, filename in self.CASES:
            raw = build()
            mutations = [raw + b'\npass\n', raw + b'\n# unreviewed\n', raw.replace(b'\n', b'\r\n')]
            if relative == 'fibernet/sim/accelerated.py':
                changes = (
                    (b'finite = np.isfinite(float(value))', b'finite = True'),
                    (b'except (OverflowError, TypeError, ValueError):', b'except (TypeError, ValueError):'),
                    (b'finite = False', b'finite = True'),
                    (b'if not finite:', b'if False:'),
                    (b'# JSON integers can exceed NumPy integer dtypes yet remain finite', b'# changed'),
                )
            else:
                changes = (
                    (b'"train_policy": "fibernet.rl.algorithms"', b'"train_policy": "fibernet.easy"'),
                    (b'"train_rl" if name == "train_policy" else name', b'"train_policy" if name == "train_policy" else name'),
                    (b'"train_policy", "predict_named"' if relative == 'fibernet/__init__.py' else b'"render_deformation", "train_policy"]',
                     b'"predict_named"' if relative == 'fibernet/__init__.py' else b'"render_deformation"]'),
                )
                if relative == 'fibernet/easy.py':
                    changes += (('（与 ``from fibernet.rl import train_rl`` 为同一训练器）'.encode('utf-8'), b'changed'),)
            for before, after in changes:
                self.assertEqual(raw.count(before), 1)
                mutations.append(raw.replace(before, after, 1))
            for changed in mutations:
                with self.subTest(source=relative, tail=changed[-40:]):
                    with self.assertRaises(AssertionError):
                        require_public_source(relative, changed)
                    with self.assertRaises(AssertionError):
                        build(reverse=changed)

    def test_each_delta_fixture_is_not_self_accepting(self):
        original = Path.read_bytes
        for relative, build, previous, filename in self.CASES:
            fixture = ROOT/'tests/fixtures/pr108_reviewed_source_v1'/filename
            def changed_read(path):
                value = original(path)
                return value + b'\n' if path == fixture else value
            with self.subTest(source=relative), patch.object(Path, 'read_bytes', changed_read):
                with self.assertRaisesRegex(AssertionError, 'reviewed PR108 delta fixture changed'):
                    build()


class EasyOptionalImportSourceAdmission(unittest.TestCase):
    def test_exact_candidate_and_ordered_inverse(self):
        current = reviewed_easy_optional_import_source()
        self.assertEqual(current, reviewed_easy_train_policy_source(reverse=restore_reviewed_release_easy_source((ROOT/'fibernet/easy.py').read_bytes())))
        require_public_source('fibernet/easy.py', current)
        self.assertEqual(reviewed_easy_optional_import_source(reverse=current),
                         reviewed_easy_batch_report_source())
        with self.assertRaises(AssertionError):
            reviewed_easy_optional_import_source(reverse=reviewed_easy_batch_report_source())

    def test_unreviewed_lazy_layer_mutations_are_refused(self):
        raw = reviewed_easy_optional_import_source()
        changes = (
            (b'"TaichiEngine": "fibernet.sim.accelerated"', b'"TaichiEngine": "fibernet.sim"'),
            (b'"SimResult": "fibernet.sim.accelerated"', b'"SimResult": "fibernet.easy"'),
            (b'if "TaichiEngine" in globals():', b'if False:'),
            (b'return globals()["TaichiEngine"]', b'return None'),
            (b'return __getattr__("TaichiEngine")', b'return __getattr__("SimResult")'),
            (b'globals().pop(_name, None)', b'pass'),
            (b'engine = engine_class(arch=arch, num_threads=int(num_threads))',
             b'engine = engine_class(arch=arch, num_threads=1)'),
            (b'engine = _taichi_engine_class()()', b'engine = None'),
            (b'__all__[_index:_index] = ["TaichiEngine", "SimResult"]',
             b'__all__[_index:_index] = ["SimResult", "TaichiEngine"]'),
        )
        mutations = [raw + b'\npass\n', raw + b'\n# unreviewed\n',
                     raw.replace(b'\n', b'\r\n')]
        for before, after in changes:
            self.assertEqual(raw.count(before), 1)
            mutations.append(raw.replace(before, after, 1))
        for changed in mutations:
            with self.subTest(tail=changed[-40:]):
                with self.assertRaises(AssertionError):
                    require_public_source('fibernet/easy.py', changed)
                with self.assertRaises(AssertionError):
                    reviewed_easy_optional_import_source(reverse=changed)

    def test_inline_delta_is_not_self_accepting(self):
        before, after = _EASY_OPTIONAL_IMPORT_HUNKS[0]
        corrupted = ((before, after + b'\npass\n'), *_EASY_OPTIONAL_IMPORT_HUNKS[1:])
        with patch.dict(globals(), {'_EASY_OPTIONAL_IMPORT_HUNKS': corrupted}):
            with self.assertRaises(AssertionError):
                reviewed_easy_optional_import_source()


class StretchRatioSourceAdmission(unittest.TestCase):
    def test_exact_old_and_new_versions_are_admitted(self):
        old = public_baseline('fibernet/easy.py').read_bytes()
        new = reviewed_easy_stretch_ratio_source()
        self.assertIn(reviewed_easy_train_policy_source(reverse=restore_reviewed_release_easy_source((ROOT/'fibernet/easy.py').read_bytes())),
                      (new, reviewed_easy_rl_failure_source(), reviewed_taichi_geometry_source('fibernet/easy.py'), reviewed_easy_show_source(), reviewed_easy_batch_report_source(), reviewed_easy_optional_import_source()))
        self.assertNotEqual(old, new)
        require_public_source('fibernet/easy.py', old)
        require_public_source('fibernet/easy.py', new)

    def test_source_outside_simulate_is_unchanged(self):
        def without_simulate(raw):
            tree = ast.parse(raw)
            tree.body = [node for node in tree.body
                         if not (isinstance(node, ast.FunctionDef) and node.name == 'simulate')]
            return canonical_ast(tree)
        self.assertEqual(without_simulate(public_baseline('fibernet/easy.py').read_bytes()),
                         without_simulate(reviewed_easy_stretch_ratio_source()))

    def test_unreviewed_mutations_are_refused(self):
        raw = reviewed_easy_stretch_ratio_source()
        changes = (
            (b'if strain is not None:', b'if False:'),
            (b'strain = 2.0', b'strain = 1.02'),
            (b'stretch_ratio > 0', b'stretch_ratio >= 0'),
            (b'np.isfinite(stretch_ratio)', b'True'),
            (b'    *,\n    stretch_ratio:', b'    stretch_ratio:'),
            (b'strain = stretch_ratio', b'strain = stretch_ratio + 1'),
            (b'target: str = "max_force"', b'target: str = "energy"'),
        )
        for before, after in changes:
            with self.subTest(mutation=before):
                self.assertIn(before, raw)
                changed = raw.replace(before, after, 1)
                with self.assertRaises(AssertionError):
                    require_public_source('fibernet/easy.py', changed)
        for changed in (raw + b'\npass\n', raw + b'\n# unreviewed\n',
                        raw.replace(b'\n', b'\r\n')):
            with self.subTest(suffix=changed[-40:]), self.assertRaises(AssertionError):
                require_public_source('fibernet/easy.py', changed)

    def test_fixture_bytes_survive_crlf_checkout(self):
        import subprocess
        import tempfile
        name = 'tests/fixtures/easy_stretch_ratio_v1/easy.py.txt'
        raw = reviewed_easy_stretch_ratio_source()
        for autocrlf in ('false', 'true'):
            with self.subTest(autocrlf=autocrlf), tempfile.TemporaryDirectory() as directory:
                repo = Path(directory)
                def git(*args):
                    return subprocess.run(['git', '-c', 'core.autocrlf=' + autocrlf,
                                           '-c', 'core.safecrlf=false', *args],
                                          cwd=repo, check=True, capture_output=True, timeout=10)
                git('init', '-q')
                (repo/'.gitattributes').write_bytes((ROOT/'.gitattributes').read_bytes())
                target = repo/name
                target.parent.mkdir(parents=True)
                target.write_bytes(raw)
                git('add', '--', '.gitattributes', name)
                target.unlink()
                git('checkout-index', '--all', '--force')
                self.assertEqual(target.read_bytes(), raw)

    def test_fixture_digest_is_not_self_accepting(self):
        fixture = ROOT/'tests/fixtures/easy_stretch_ratio_v1/easy.py.txt'
        original = Path.read_bytes
        def changed_read(path):
            raw = original(path)
            return raw + b'\n# changed fixture\n' if path == fixture else raw
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed stretch ratio source changed'):
                reviewed_easy_stretch_ratio_source()



class RLFailureSourceAdmission(unittest.TestCase):
    def test_exact_historical_versions_and_current_are_admitted(self):
        old = public_baseline('fibernet/easy.py').read_bytes()
        stretch = reviewed_easy_stretch_ratio_source()
        failure = reviewed_easy_rl_failure_source()
        current = reviewed_taichi_geometry_source('fibernet/easy.py')
        self.assertEqual(reviewed_easy_show_source(reverse=reviewed_easy_batch_report_source(reverse=reviewed_easy_optional_import_source(reverse=reviewed_easy_train_policy_source(reverse=restore_reviewed_release_easy_source((ROOT/'fibernet/easy.py').read_bytes()))))), current)
        require_public_source('fibernet/easy.py', current)
        self.assertEqual(len({old, stretch, failure}), 3)
        for raw in (old, stretch, failure):
            require_public_source('fibernet/easy.py', raw)

    def test_source_outside_rollout_and_summary_is_unchanged(self):
        def without_rollout_and_summary(raw):
            tree = ast.parse(raw)
            self.assertIsInstance(tree.body[0], ast.Expr)
            self.assertIsInstance(tree.body[0].value, ast.Constant)
            self.assertIsInstance(tree.body[0].value.value, str)
            tree.body = [node for node in tree.body[1:]
                         if not (isinstance(node, ast.FunctionDef) and node.name == 'train_rl')]
            return canonical_ast(tree)
        self.assertEqual(without_rollout_and_summary(reviewed_easy_stretch_ratio_source()),
                         without_rollout_and_summary(reviewed_easy_rl_failure_source()))

    def test_unreviewed_mutations_are_refused(self):
        raw = reviewed_easy_rl_failure_source()
        changes = (
            (b'n_episodes <= 0', b'n_episodes < 0'),
            (b'not math.isfinite(reward)', b'False'),
            (b'if "error" in info:', b'if False:'),
            (b'env.close()', b'pass'),
            (b'allow_nan=False', b'allow_nan=True'),
            (b'os.replace(temporary, destination)', b'pass'),
            (b'if strain is not None:', b'if False:'),
            (b'strain = 2.0', b'strain = 1.02'),
            (b'target: str = "max_force"', b'target: str = "energy"'),
        )
        for before, after in changes:
            with self.subTest(mutation=before):
                self.assertIn(before, raw)
                with self.assertRaises(AssertionError):
                    require_public_source('fibernet/easy.py', raw.replace(before, after, 1))
        for changed in (raw + b'\npass\n', raw + b'\n# unreviewed\n',
                        raw.replace(b'\n', b'\r\n')):
            with self.subTest(suffix=changed[-40:]), self.assertRaises(AssertionError):
                require_public_source('fibernet/easy.py', changed)

    def test_fixture_digest_is_not_self_accepting(self):
        fixture = ROOT/'tests/fixtures/easy_rl_failure_v1/easy.py.txt'
        original = Path.read_bytes
        def changed_read(path):
            raw = original(path)
            return raw + b'\n# changed fixture\n' if path == fixture else raw
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed RL failure source changed'):
                reviewed_easy_rl_failure_source()


class GeometryPolicySourceAdmission(unittest.TestCase):
    def test_current_sources_match_only_the_exact_reviewed_deltas(self):
        for relative in TAICHI_GEOMETRY_SOURCE_PINS:
            with self.subTest(source=relative):
                expected = (reviewed_taichi_controls_source() if relative == 'fibernet/sim/accelerated.py'
                            else reviewed_easy_optional_import_source())
                self.assertEqual(reviewed_lammps_reference_source(reverse=candidate_result_processing_source(reverse=reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated((ROOT/relative).read_bytes()))))))
                                 if relative == 'fibernet/sim/accelerated.py' else reviewed_easy_train_policy_source(reverse=restore_reviewed_release_easy_source((ROOT/relative).read_bytes())), expected)
                require_public_source(relative, expected)
                for changed in (expected+b'\n# unreviewed\n',
                                expected.replace(b'\n', b'\r\n')):
                    with self.assertRaises(AssertionError):
                        require_public_source(relative, changed)

    def test_easy_delta_leaves_all_other_definitions_and_exports_unchanged(self):
        old = ast.parse(reviewed_easy_rl_failure_source())
        new = ast.parse(reviewed_taichi_geometry_source('fibernet/easy.py'))
        expected_import = ast.parse(
            'from fibernet.sim._taichi_geometry import '
            'preflight_taichi_geometry as _preflight_taichi_geometry, '
            'validate_geometry_policy as _validate_geometry_policy').body[0]
        imports = [node for node in new.body if isinstance(node, ast.ImportFrom)
                   and node.module == 'fibernet.sim._taichi_geometry']
        self.assertEqual([canonical_ast(node) for node in imports],
                         [canonical_ast(expected_import)])
        new.body.remove(imports[0])
        allowed = {'simulate', '_batch_parameters', 'batch_simulate_from_json'}
        old_functions = {node.name: node for node in old.body
                         if isinstance(node, ast.FunctionDef)}
        for index, node in enumerate(new.body):
            if isinstance(node, ast.FunctionDef) and node.name in allowed:
                new.body[index] = copy.deepcopy(old_functions[node.name])
        def sources(tree):
            return next(node for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and
                                target.id == '_BATCH_SOURCE_FILES' for target in node.targets))
        old_sources, new_sources = sources(old), sources(new)
        expected = list(ast.literal_eval(old_sources.value))
        expected.insert(2, 'fibernet/sim/_taichi_geometry.py')
        self.assertEqual(ast.literal_eval(new_sources.value), tuple(expected))
        new.body[new.body.index(new_sources)] = copy.deepcopy(old_sources)
        self.assertEqual(canonical_ast(old), canonical_ast(new))

    def test_accelerated_delta_leaves_serializers_and_native_kernels_unchanged(self):
        old = ast.parse(reviewed_spring_provenance_source())
        new = ast.parse(reviewed_taichi_geometry_source('fibernet/sim/accelerated.py'))
        expected_import = ast.parse(
            'from ._taichi_geometry import preflight_taichi_geometry').body[0]
        imports = [node for node in new.body if isinstance(node, ast.ImportFrom)
                   and node.module == '_taichi_geometry']
        self.assertEqual([canonical_ast(node) for node in imports],
                         [canonical_ast(expected_import)])
        new.body.remove(imports[0])
        old_engine = next(node for node in old.body if isinstance(node, ast.ClassDef)
                          and node.name == 'TaichiEngine')
        new_engine = next(node for node in new.body if isinstance(node, ast.ClassDef)
                          and node.name == 'TaichiEngine')
        old_methods = {node.name: node for node in old_engine.body
                       if isinstance(node, ast.FunctionDef)}
        for index, node in enumerate(new_engine.body):
            if isinstance(node, ast.FunctionDef) and node.name in {'dynamics', 'stretch_test'}:
                new_engine.body[index] = copy.deepcopy(old_methods[node.name])
        self.assertEqual(canonical_ast(old), canonical_ast(new))

    def test_policy_changes_cannot_be_silently_normalized(self):
        cases = {
            'fibernet/easy.py': (
                (b'kwargs.setdefault("geometry_policy", "reject_internal_points")',
                 b'kwargs.setdefault("geometry_policy", "endpoint_chord")'),
                (b'_preflight_taichi_geometry(graph, geometry_policy=kwargs["geometry_policy"])',
                 b'pass'),
                (b'"fibernet/sim/_taichi_geometry.py",', b''),
            ),
            'fibernet/sim/accelerated.py': (
                (b'geometry_policy: str = "reject_internal_points"',
                 b'geometry_policy: str = "endpoint_chord"'),
                (b'"taichi_geometry": geometry_record', b'"taichi_geometry": {}'),
                (b'geometry_record = preflight_taichi_geometry(',
                 b'geometry_record = ignored_preflight('),
            ),
        }
        for relative, replacements in cases.items():
            raw = reviewed_taichi_geometry_source(relative)
            for before, after in replacements:
                with self.subTest(source=relative, mutation=before):
                    self.assertIn(before, raw)
                    with self.assertRaises(AssertionError):
                        require_public_source(relative, raw.replace(before, after, 1))

    def test_delta_fixture_digest_is_not_self_accepting(self):
        original = Path.read_bytes
        for relative, (name, _) in TAICHI_GEOMETRY_SOURCE_PINS.items():
            fixture = ROOT/'tests/fixtures/taichi_geometry_policy_v1'/name
            def changed_read(path):
                raw = original(path)
                return raw+b'\n' if path == fixture else raw
            with self.subTest(source=relative), patch.object(Path, 'read_bytes', changed_read):
                with self.assertRaisesRegex(AssertionError, 'reviewed geometry source delta changed'):
                    reviewed_taichi_geometry_source(relative)

    def test_delta_source_path_is_allowlisted(self):
        for relative in ('../outside', '/etc/passwd', 'fibernet/api.py'):
            with self.assertRaises(ValueError):
                reviewed_taichi_geometry_source(relative)


class SavedEnergyDiagnosticsSourceAdmission(unittest.TestCase):
    def test_only_the_exact_additive_method_is_admitted(self):
        prior = reviewed_taichi_geometry_source('fibernet/sim/accelerated.py')
        current = reviewed_saved_energy_diagnostics_source()
        self.assertEqual(current, restore_reviewed_lammps_metadata_source(
            reviewed_taichi_controls_source(reverse=reviewed_lammps_reference_source(reverse=candidate_result_processing_source(reverse=reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes())))))))))
        require_public_source('fibernet/sim/accelerated.py', prior)
        require_public_source('fibernet/sim/accelerated.py', current)
        old, new = ast.parse(prior), ast.parse(current)
        index = next(i for i, n in enumerate(new.body) if isinstance(n, ast.ClassDef) and n.name == 'SimResult')
        new.body[index] = remove_reviewed_saved_energy_diagnostics(new.body[index])
        self.assertEqual(canonical_ast(old), canonical_ast(new))

    def test_changed_method_and_unrelated_source_are_refused(self):
        raw = reviewed_saved_energy_diagnostics_source()
        for before, after in ((b'viscoelastic_energy_diagnostics(self)', b'viscoelastic_energy_diagnostics(self, tolerance=1.)'),
                              (b'from ._taichi_viscoelastic import energy_diagnostics', b'from ._taichi_viscoelastic import source_capabilities as energy_diagnostics'),
                              (b'return energy_diagnostics(self)', b'return energy_diagnostics(None)')):
            self.assertIn(before, raw)
            changed = raw.replace(before, after, 1)
            with self.subTest(mutation=before), self.assertRaises(AssertionError):
                require_public_source('fibernet/sim/accelerated.py', changed)
            result = next(n for n in ast.parse(changed).body if isinstance(n, ast.ClassDef) and n.name == 'SimResult')
            with self.subTest(normalization=before), self.assertRaises(AssertionError):
                restore_historical_save(result)
        for changed in (raw+b'\n# unreviewed\n', raw.replace(b'\n', b'\r\n')):
            with self.assertRaises(AssertionError):
                require_public_source('fibernet/sim/accelerated.py', changed)

    def test_duplicate_method_and_fixture_literal_tampering_are_refused(self):
        result = next(n for n in ast.parse(reviewed_saved_energy_diagnostics_source()).body
                      if isinstance(n, ast.ClassDef) and n.name == 'SimResult')
        method = next(n for n in result.body if isinstance(n, ast.FunctionDef) and n.name == 'viscoelastic_energy_diagnostics')
        result.body.append(copy.deepcopy(method))
        with self.assertRaisesRegex(AssertionError, 'duplicate saved diagnostics'):
            restore_historical_save(result)
        with patch.dict(globals(), SAVED_ENERGY_DIAGNOSTICS_METHOD=SAVED_ENERGY_DIAGNOSTICS_METHOD+'    # unreviewed\n'):
            with self.assertRaisesRegex(AssertionError, 'reviewed saved diagnostics source changed'):
                reviewed_saved_energy_diagnostics_source()


class LammpsMetadataSourceAdmission(unittest.TestCase):
    def result_node(self, raw):
        return next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == 'SimResult')

    def test_exact_reversible_delta_changes_only_two_methods(self):
        prior = reviewed_saved_energy_diagnostics_source()
        current = reviewed_lammps_metadata_source()
        self.assertEqual(current, reviewed_taichi_controls_source(reverse=reviewed_lammps_reference_source(reverse=candidate_result_processing_source(reverse=reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes()))))))))
        self.assertEqual(restore_reviewed_lammps_metadata_source(current), prior)
        require_public_source('fibernet/sim/accelerated.py', prior)
        require_public_source('fibernet/sim/accelerated.py', current)
        old, new = ast.parse(prior), ast.parse(current)
        old_result, new_result = self.result_node(prior), self.result_node(current)
        old_methods = {n.name:n for n in old_result.body if isinstance(n, ast.FunctionDef)}
        new_methods = {n.name:n for n in new_result.body if isinstance(n, ast.FunctionDef)}
        self.assertEqual(set(old_methods), set(new_methods))
        self.assertEqual({name for name in old_methods if canonical_ast(old_methods[name]) != canonical_ast(new_methods[name])}, {'to_dict', 'load'})
        for name in ('to_dict', 'load'):
            new_result.body[new_result.body.index(new_methods[name])] = old_methods[name]
        new.body[next(i for i,n in enumerate(new.body) if isinstance(n,ast.ClassDef) and n.name == 'SimResult')] = new_result
        self.assertEqual(canonical_ast(old), canonical_ast(new))
        self.assertEqual(canonical_ast(restore_historical_save(self.result_node(prior))),
                         canonical_ast(restore_historical_save(self.result_node(current))))

    def test_guard_import_name_target_and_unrelated_statements_are_rejected(self):
        current = reviewed_lammps_metadata_source()
        for name, target in (('to_dict', 'self.metadata'), ('load', 'data')):
            method = next(n for n in self.result_node(current).body if isinstance(n,ast.FunctionDef) and n.name == name)
            start, end = method.lineno-1, method.end_lineno
            lines = current.decode('utf-8').splitlines(keepends=True)
            original = ''.join(lines[start:end])
            mutations = (
                (target + ".get('backend') == 'lammps'", target + ".get('backend') == 'spring'"),
                ('from ._lammps_result import validate_persisted_metadata', 'from ._other_result import validate_persisted_metadata'),
                ('from ._lammps_result import validate_persisted_metadata', 'from ._lammps_result import validate_other_metadata as validate_persisted_metadata'),
                ('validate_persisted_metadata(' + target + ')', 'validate_other_metadata(' + target + ')'),
                ('validate_persisted_metadata(' + target + ')', 'validate_persisted_metadata(None)'),
                ('validate_persisted_metadata(' + target + ')', 'pass'),
            )
            for before, after in mutations:
                with self.subTest(method=name, mutation=before, replacement=after):
                    self.assertEqual(original.count(before), 1)
                    changed = (''.join(lines[:start])+original.replace(before,after,1)+''.join(lines[end:])).encode('utf-8')
                    with self.assertRaises(AssertionError): require_public_source('fibernet/sim/accelerated.py', changed)
                    with self.assertRaises(AssertionError): restore_reviewed_lammps_metadata_source(changed)
                    with self.assertRaises(AssertionError): restore_historical_save(self.result_node(changed))
            changed = self.result_node(current)
            changed_method = next(n for n in changed.body if isinstance(n,ast.FunctionDef) and n.name == name)
            changed_method.body.append(ast.Pass())
            with self.subTest(method=name, mutation='unrelated appended statement'), self.assertRaises(AssertionError):
                restore_historical_save(changed)

    def test_fixture_and_source_bytes_are_not_self_accepting(self):
        fixture = ROOT/'tests/fixtures/lammps_metadata_persistence_v1/accelerated_delta.json'
        original = Path.read_bytes
        def changed_read(path):
            raw = original(path)
            return raw+b'\n' if path == fixture else raw
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed LAMMPS metadata delta changed'):
                reviewed_lammps_metadata_source()
        raw = reviewed_lammps_metadata_source()
        for changed in (raw+b'\n# unreviewed\n', raw.replace(b'\n',b'\r\n'),
                        raw.replace(b'def _interpolate_schedule(schedule, step, total_steps):',
                                    b'def _interpolate_schedule(schedule, step, total_steps, extra=None):',1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError): require_public_source('fibernet/sim/accelerated.py', changed)
            with self.assertRaises(AssertionError): restore_reviewed_lammps_metadata_source(changed)

    def test_new_fixture_has_an_exact_byte_preserving_attribute(self):
        rule = 'tests/fixtures/lammps_metadata_persistence_v1/accelerated_delta.json -text'
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(rule), 1)


class TaichiControlsSourceAdmission(unittest.TestCase):
    def test_exact_reversible_delta_changes_only_dynamics_body(self):
        prior = reviewed_lammps_metadata_source()
        current = reviewed_taichi_controls_source()
        self.assertEqual(current, reviewed_lammps_reference_source(reverse=candidate_result_processing_source(reverse=reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes())))))))
        self.assertEqual(reviewed_taichi_controls_source(reverse=current), prior)
        require_public_source('fibernet/sim/accelerated.py', prior)
        require_public_source('fibernet/sim/accelerated.py', current)
        old, new = ast.parse(prior), ast.parse(current)
        def dynamics(tree):
            engine = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                          and n.name == 'TaichiEngine')
            return next(n for n in engine.body if isinstance(n, ast.FunctionDef)
                        and n.name == 'dynamics')
        old_method, new_method = dynamics(old), dynamics(new)
        self.assertEqual(canonical_ast(old_method.args), canonical_ast(new_method.args))
        new_method.body = old_method.body
        self.assertEqual(canonical_ast(old), canonical_ast(new))

    def test_controls_and_unrelated_mutations_are_refused(self):
        raw = reviewed_taichi_controls_source()
        mutations = (
            (b'_validated_fixed_rows(fixed_nodes, num_nodes)', b'list(fixed_nodes or [])'),
            (b"name == 'dt' and scalar <= 0", b"name == 'dt' and scalar < 0"),
            (b"scalar = _finite_real_array(value, name, ())", b'scalar = value'),
            (b"_finite_real_array(external_force, 'external_force', (num_nodes, dim))",
             b'np.asarray(external_force)'),
            (b'fixed_arr[ni] = 1', b'fixed_arr[ni] = 0'),
            (b'def _interpolate_schedule(schedule, step, total_steps):',
             b'def _interpolate_schedule(schedule, step, total_steps, extra=None):'),
        )
        changed_sources = [raw + b'\npass\n', raw.replace(b'\n', b'\r\n')]
        for before, after in mutations:
            self.assertIn(before, raw)
            changed_sources.append(raw.replace(before, after, 1))
        for changed in changed_sources:
            with self.subTest(digest=hashlib.sha256(changed).hexdigest()):
                with self.assertRaises(AssertionError):
                    require_public_source('fibernet/sim/accelerated.py', changed)
                with self.assertRaises(AssertionError):
                    reviewed_taichi_controls_source(reverse=changed)

    def test_delta_literals_are_not_self_accepting(self):
        for name in ('_TAICHI_CONTROLS_BEFORE', '_TAICHI_CONTROLS_AFTER'):
            with self.subTest(name=name), patch.dict(globals(), {name: globals()[name] + '\npass\n'}):
                with self.assertRaises(AssertionError):
                    reviewed_taichi_controls_source()


class LammpsReferenceSourceAdmission(unittest.TestCase):
    @staticmethod
    def result_node(raw):
        return next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == 'SimResult')

    def test_exact_current_forward_inverse_and_historical_admission(self):
        prior = reviewed_taichi_controls_source()
        current = reviewed_lammps_reference_source()
        self.assertEqual(current, candidate_result_processing_source(reverse=reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes()))))))
        self.assertEqual(reviewed_lammps_reference_source(reverse=current), prior)
        for raw in (prior, current):
            require_public_source('fibernet/sim/accelerated.py', raw)
        with self.assertRaises(AssertionError):
            reviewed_lammps_reference_source(reverse=prior)

    def test_one_method_only_and_all_old_nodes_kernels_unchanged(self):
        old = ast.parse(reviewed_taichi_controls_source())
        new = ast.parse(reviewed_lammps_reference_source())
        old_result = self.result_node(reviewed_taichi_controls_source())
        result = self.result_node(reviewed_lammps_reference_source())
        old_names = [n.name for n in old_result.body if isinstance(n, ast.FunctionDef)]
        names = [n.name for n in result.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual(set(names)-set(old_names), {'lammps_displacement_relationship'})
        self.assertEqual(len(names), len(old_names)+1)
        index = next(i for i,n in enumerate(new.body) if isinstance(n, ast.ClassDef) and n.name == 'SimResult')
        new.body[index] = remove_reviewed_lammps_reference(new.body[index], require_present=True)
        self.assertEqual(canonical_ast(old), canonical_ast(new))
        self.assertEqual(canonical_ast(restore_historical_save(old_result)),
                         canonical_ast(restore_historical_save(result)))

    def test_method_and_unrelated_byte_mutations_rejected(self):
        raw = reviewed_lammps_reference_source()
        changes = (
            ('lammps_displacement_relationship(self)', 'renamed_relationship(self)'),
            ('lammps_displacement_relationship(self)', 'lammps_displacement_relationship(self, extra=None)'),
            ('from ._lammps_result import displacement_relationship_status', 'from ._other_result import displacement_relationship_status'),
            ('from ._lammps_result import displacement_relationship_status', 'from ._lammps_result import other_status as displacement_relationship_status'),
            ('return displacement_relationship_status(self)', 'return displacement_relationship_status(None)'),
            ('return displacement_relationship_status(self)', 'return other_status(self)'),
            ('return displacement_relationship_status(self)', "return {'availability': 'consistent'}"),
            ('def _interpolate_schedule(schedule, step, total_steps):', 'def _interpolate_schedule(schedule, step, total_steps, extra=None):'),
        )
        variants = []
        for before, after in changes:
            self.assertEqual(raw.count(before.encode()), 1)
            variants.append(raw.replace(before.encode(), after.encode(), 1))
        variants.extend((raw+b'\n# unreviewed\n', raw.replace(b'\n', b'\r\n')))
        for changed in variants:
            with self.subTest(changed=hashlib.sha256(changed).hexdigest()):
                with self.assertRaises(AssertionError):
                    require_public_source('fibernet/sim/accelerated.py', changed)
                with self.assertRaises(AssertionError):
                    reviewed_lammps_reference_source(reverse=changed)

    def test_strict_ast_mutations_duplicates_and_missing_are_not_removed(self):
        raw = reviewed_lammps_reference_source()
        original = self.result_node(raw)
        for mutation in ('missing', 'duplicate', 'rename', 'signature', 'decorator', 'doc', 'import', 'return', 'append'):
            result = copy.deepcopy(original)
            method = next(n for n in result.body if isinstance(n, ast.FunctionDef) and n.name == 'lammps_displacement_relationship')
            if mutation == 'missing': result.body.remove(method)
            elif mutation == 'duplicate': result.body.append(copy.deepcopy(method))
            elif mutation == 'rename': method.name = 'other_status'
            elif mutation == 'signature': method.args.args.append(ast.arg(arg='extra'))
            elif mutation == 'decorator': method.decorator_list.append(ast.Name(id='staticmethod', ctx=ast.Load()))
            elif mutation == 'doc': method.body[0].value.value += ' changed'
            elif mutation == 'import': method.body[1].module = '_other_result'
            elif mutation == 'return': method.body[-1].value = ast.Constant(value=True)
            else: method.body.append(ast.Pass())
            with self.subTest(mutation=mutation), self.assertRaises(AssertionError):
                remove_reviewed_lammps_reference(result, require_present=True)
        # Historical absence is readable, but an unrecognized extra method is
        # retained for the surrounding full-AST comparison, never silently lost.
        renamed = copy.deepcopy(original)
        next(n for n in renamed.body if getattr(n, 'name', None) == 'lammps_displacement_relationship').name = 'other_status'
        normalized = remove_reviewed_lammps_reference(renamed)
        self.assertTrue(any(getattr(n, 'name', None) == 'other_status' for n in normalized.body))

    def test_literal_tampering_is_not_self_accepting(self):
        for changed in (LAMMPS_REFERENCE_METHOD+'    # unreviewed\n',
                        LAMMPS_REFERENCE_METHOD.replace('return displacement_relationship_status(self)', 'return True')):
            with self.subTest(literal=changed[-40:]), patch.dict(globals(), LAMMPS_REFERENCE_METHOD=changed):
                with self.assertRaisesRegex(AssertionError, 'reference method literal changed'):
                    reviewed_lammps_reference_source()


class LammpsReferenceControlsComposition(unittest.TestCase):
    def test_exact_ordered_inverse_reaches_main53(self):
        combined = reviewed_lammps_reference_source()
        controls = reviewed_lammps_reference_source(reverse=combined)
        baseline = reviewed_taichi_controls_source(reverse=controls)
        self.assertEqual(combined, candidate_result_processing_source(reverse=reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes()))))))
        self.assertEqual(baseline, reviewed_lammps_metadata_source())
        self.assertEqual(hashlib.sha256(baseline).hexdigest(),
                         'b77aaa7b37216174d97805b4529f1dbaec3d3099106f630221b60147124ccf82')
        with self.assertRaises(AssertionError):
            reviewed_taichi_controls_source(reverse=combined)
        with self.assertRaises(AssertionError):
            reviewed_lammps_reference_source(reverse=controls)

    def test_standalone_reference_is_not_an_alternate_admitted_lineage(self):
        baseline = reviewed_lammps_metadata_source()
        anchor = b'    def viscoelastic_energy_diagnostics(self) -> Dict:'
        standalone = baseline.replace(anchor, LAMMPS_REFERENCE_METHOD.encode('utf-8') + anchor, 1)
        self.assertEqual(hashlib.sha256(standalone).hexdigest(),
                         '13eaa179822bdbc8fc48f686f2bcee0b072eed1ead381a85763bc2e27910adbc')
        with self.assertRaises(AssertionError):
            require_public_source('fibernet/sim/accelerated.py', standalone)
        with self.assertRaises(AssertionError):
            reviewed_lammps_reference_source(reverse=standalone)

    def test_combined_source_rejects_control_mutation_and_parent_literal_tamper(self):
        combined = reviewed_lammps_reference_source()
        original = _TAICHI_CONTROLS_AFTER.encode('utf-8')
        self.assertEqual(combined.count(original), 1)
        for before, after in (
                ('fixed_nodes = _validated_fixed_rows(fixed_nodes, num_nodes)', 'fixed_nodes = list(fixed_nodes or [])'),
                ("name == 'dt' and scalar <= 0", "name == 'dt' and scalar < 0"),
                ("scalar = _finite_real_array(value, name, ())", 'scalar = value')):
            changed_block = original.replace(before.encode(), after.encode(), 1)
            self.assertNotEqual(changed_block, original)
            changed = combined.replace(original, changed_block, 1)
            with self.subTest(control=before):
                with self.assertRaises(AssertionError):
                    require_public_source('fibernet/sim/accelerated.py', changed)
                with self.assertRaises(AssertionError):
                    reviewed_lammps_reference_source(reverse=changed)
        for name in ('_TAICHI_CONTROLS_BEFORE', '_TAICHI_CONTROLS_AFTER'):
            with self.subTest(literal=name), patch.dict(globals(), {name: globals()[name] + '\npass\n'}):
                with self.assertRaises(AssertionError):
                    reviewed_lammps_reference_source()


class TaichiOptionalImportSourceAdmission(unittest.TestCase):
    def test_exact_forward_inverse_and_historical_admission(self):
        prior = reviewed_mechanical_json_scalar_source()
        current = reviewed_taichi_import_source()
        self.assertEqual(current, reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes())))
        self.assertEqual(reviewed_taichi_import_source(reverse=current), prior)
        self.assertNotEqual(current, prior)
        for raw in (prior, current):
            require_public_source('fibernet/sim/accelerated.py', raw)
        with self.assertRaises(AssertionError):
            reviewed_taichi_import_source(reverse=prior)

    def test_only_exact_guard_bytes_change(self):
        prior = reviewed_mechanical_json_scalar_source()
        current = reviewed_taichi_import_source()
        before = _TAICHI_IMPORT_BEFORE.encode('utf-8')
        after = _TAICHI_IMPORT_AFTER.encode('utf-8')
        self.assertEqual(prior.count(before), 1)
        self.assertEqual(current.count(after), 1)
        self.assertEqual(current.replace(after, before, 1), prior)

    def test_unreviewed_guard_and_unrelated_mutations_are_rejected(self):
        raw = reviewed_taichi_import_source()
        changes = (
            (b'except ModuleNotFoundError as exc:', b'except ImportError as exc:'),
            (b'if exc.name != "taichi":', b'if exc.name == "taichi":'),
            (b'if exc.name != "taichi":', b'if exc.name != "taichi._lib.core":'),
            (b'        raise\n    HAS_TAICHI = False', b'        pass\n    HAS_TAICHI = False'),
            (b'    HAS_TAICHI = False', b'    HAS_TAICHI = True'),
        )
        mutations = [raw+b'\npass\n', raw+b'\n# changed\n', raw.replace(b'\n', b'\r\n')]
        for before, after in changes:
            self.assertEqual(raw.count(before), 1)
            mutations.append(raw.replace(before, after, 1))
        for changed in mutations:
            with self.subTest(digest=hashlib.sha256(changed).hexdigest()):
                with self.assertRaises(AssertionError):
                    require_public_source('fibernet/sim/accelerated.py', changed)
                with self.assertRaises(AssertionError):
                    reviewed_taichi_import_source(reverse=changed)

    def test_inline_delta_is_not_self_accepting(self):
        for name in ('_TAICHI_IMPORT_BEFORE', '_TAICHI_IMPORT_AFTER'):
            with self.subTest(literal=name), patch.dict(globals(), {name: globals()[name]+'\npass\n'}):
                with self.assertRaises(AssertionError):
                    reviewed_taichi_import_source()
                with self.assertRaises(AssertionError):
                    reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes())))


class BackendLazySourceComposition(unittest.TestCase):
    def test_current_pair_preserves_both_ordered_lineages(self):
        accelerated = reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes()))))
        easy = reviewed_easy_train_policy_source(reverse=restore_reviewed_release_easy_source((ROOT/'fibernet/easy.py').read_bytes()))
        self.assertEqual(hashlib.sha256(candidate_result_processing_source(reverse=accelerated)).hexdigest(), LAMMPS_REFERENCE_RESULT_SHA256)
        self.assertEqual(hashlib.sha256(easy).hexdigest(), EASY_OPTIONAL_IMPORT_SHA256)
        self.assertEqual(accelerated, candidate_result_processing_source())
        self.assertEqual(easy, reviewed_easy_optional_import_source())
        require_public_source('fibernet/sim/accelerated.py', accelerated)
        require_public_source('fibernet/easy.py', easy)
        self.assertEqual(reviewed_taichi_controls_source(
            reverse=reviewed_lammps_reference_source(reverse=candidate_result_processing_source(reverse=accelerated))),
            reviewed_lammps_metadata_source())
        self.assertEqual(reviewed_easy_optional_import_source(reverse=easy),
                         reviewed_easy_batch_report_source())

    def test_mixed_owners_and_unreviewed_pair_members_are_rejected(self):
        accelerated = SOURCE.read_bytes()
        easy = (ROOT/'fibernet/easy.py').read_bytes()
        for relative, expected, other in (
                ('fibernet/sim/accelerated.py', accelerated, easy),
                ('fibernet/easy.py', easy, accelerated)):
            for changed in (other, expected+b'\npass\n', expected.replace(b'\n', b'\r\n')):
                with self.subTest(source=relative, digest=hashlib.sha256(changed).hexdigest()):
                    with self.assertRaises(AssertionError):
                        require_public_source(relative, changed)


class ResultProcessingSourceAdmission(unittest.TestCase):
    def test_exact_candidate_and_prior_sources_are_admitted(self):
        current = candidate_result_processing_source()
        self.assertEqual(current, reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes())))))
        self.assertEqual(candidate_result_processing_source(reverse=current), reviewed_lammps_reference_source())
        with self.assertRaises(AssertionError):
            candidate_result_processing_source(reverse=reviewed_lammps_reference_source())
        for raw in (reviewed_lammps_reference_source(), current):
            require_public_source('fibernet/sim/accelerated.py', raw)

    def test_only_to_dict_differs(self):
        def without_to_dict(raw):
            tree = ast.parse(raw)
            result = next(n for n in tree.body if getattr(n, 'name', None)=='SimResult')
            result.body = [n for n in result.body if getattr(n, 'name', None)!='to_dict']
            return canonical_ast(tree)
        self.assertEqual(without_to_dict(reviewed_lammps_reference_source()),
                         without_to_dict(candidate_result_processing_source()))

    def test_unapproved_shortcuts_and_unrelated_changes_refused(self):
        raw = candidate_result_processing_source()
        replacements = (
            (b'if _plain_full_history_export(self, detailed):', b'if True:'),
            (b'record = validate_result(self)', b'record = self.dynamics_state'),
            (b'if record is None:', b'if False:'),
            (b'            validate_persisted_metadata(self.metadata)', b'            pass'),
            (b"hp.json_bytes(d, profile['export_bytes'], indent=2)", b'pass'),
            (b'json.dump(data, f, indent=2, default=convert)', b'pass'),
        )
        for before, after in replacements:
            self.assertEqual(raw.count(before), 1)
            with self.subTest(mutation=before), self.assertRaises(AssertionError):
                require_public_source('fibernet/sim/accelerated.py', raw.replace(before, after, 1))
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n')):
            with self.assertRaises(AssertionError):
                require_public_source('fibernet/sim/accelerated.py', changed)

    def test_delta_digest_is_not_self_accepting(self):
        fixture = ROOT/'tests/fixtures/result_processing_v1/accelerated_delta.json'
        original = Path.read_bytes
        def changed_read(path):
            raw = original(path)
            return raw+b'\n' if path==fixture else raw
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'result processing delta changed'):
                candidate_result_processing_source()


class ComputeDetailedValidationSourceAdmission(unittest.TestCase):
    def test_exact_candidate_and_prior_roundtrip(self):
        current = reviewed_compute_detailed_validation_source()
        prior = reviewed_taichi_import_source()
        self.assertEqual(current, restore_api_p0_accelerated(SOURCE.read_bytes()))
        self.assertEqual(reviewed_compute_detailed_validation_source(reverse=current), prior)
        with self.assertRaises(AssertionError):
            reviewed_compute_detailed_validation_source(reverse=prior)
        for raw in (prior, current):
            require_public_source('fibernet/sim/accelerated.py', raw)

    def test_only_compute_detailed_differs(self):
        def without_compute_detailed(raw):
            tree = ast.parse(raw)
            result = next(n for n in tree.body if getattr(n, 'name', None)=='SimResult')
            result.body = [n for n in result.body if getattr(n, 'name', None)!='compute_detailed']
            return canonical_ast(tree)
        self.assertEqual(without_compute_detailed(reviewed_taichi_import_source()),
                         without_compute_detailed(reviewed_compute_detailed_validation_source()))

    def test_unreviewed_identity_geometry_and_unrelated_changes_rejected(self):
        raw = reviewed_compute_detailed_validation_source()
        replacements = (
            (b'if record_nodes != graph_node_ids or record_edges != edge_ids:', b'if False:'),
            (b"_strict_state_ids(list(graph.nodes), 'graph node keys')", b'list(graph.nodes)'),
            (b'if np.any(np.all(pos_orig[elements[:, 0]] == pos_orig[elements[:, 1]], axis=1)):', b'if False:'),
            (b'if _plain_full_history_export(self, detailed):', b'if True:'),
        )
        for before, after in replacements:
            self.assertEqual(raw.count(before), 1)
            changed = raw.replace(before, after, 1)
            with self.subTest(mutation=before):
                with self.assertRaises(AssertionError):
                    require_public_source('fibernet/sim/accelerated.py', changed)
                with self.assertRaises(AssertionError):
                    reviewed_compute_detailed_validation_source(reverse=changed)
        for changed in (raw+b'\npass\n', raw+b'\n# unreviewed comment\n', raw.replace(b'\n', b'\r\n')):
            with self.assertRaises(AssertionError):
                require_public_source('fibernet/sim/accelerated.py', changed)
            with self.assertRaises(AssertionError):
                reviewed_compute_detailed_validation_source(reverse=changed)

    def test_delta_digest_is_not_self_accepting(self):
        fixture = ROOT/'tests/fixtures/compute_detailed_validation_v1/accelerated_delta.json'
        original = Path.read_bytes
        def changed_read(path):
            raw = original(path)
            return raw+b'\n' if path==fixture else raw
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'compute detailed validation delta changed'):
                reviewed_compute_detailed_validation_source()

    def test_frozen_historical_delta_remains_exact(self):
        historical = candidate_compute_detailed_validation_source()
        prior = candidate_result_processing_source()
        self.assertEqual(candidate_compute_detailed_validation_source(reverse=historical), prior)
        self.assertNotEqual(historical, reviewed_compute_detailed_validation_source())
        self.assertEqual(canonical_ast(result_detail_method(historical)),
                         canonical_ast(result_detail_method(reviewed_compute_detailed_validation_source())))
        for raw in (prior, historical):
            require_public_source('fibernet/sim/accelerated.py', raw)
        with self.assertRaises(AssertionError):
            reviewed_compute_detailed_validation_source(reverse=historical)



class ApiP0SourceAdmission(unittest.TestCase):
    def test_accelerated_exact_latest_inverse_and_scope(self):
        relative = 'fibernet/sim/accelerated.py'
        current = reviewed_api_p0_source(relative)
        prior = reviewed_compute_detailed_validation_source()
        self.assertEqual(current, reviewed_api_p1_source(relative, reverse=reviewed_api_149_source(reverse=reviewed_api_018_source(reverse=reviewed_spring_bool_compat_source(reverse=reviewed_api_audit_20261229_p1_source('fibernet/sim/accelerated.py', reverse=SOURCE.read_bytes()))))))
        self.assertEqual(restore_api_p0_accelerated(current), prior)
        self.assertNotEqual(current, prior)
        for raw in (prior, current):
            require_public_source(relative, raw)
        with self.assertRaises(AssertionError):
            restore_api_p0_accelerated(prior)

        def remove_reviewed_methods(raw):
            tree = ast.parse(raw)
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name in ('SimResult', 'TaichiEngine'):
                    changed = 'compute_detailed' if node.name == 'SimResult' else 'stretch_test'
                    node.body = [n for n in node.body
                                 if not (isinstance(n, ast.FunctionDef) and n.name == changed)]
            return canonical_ast(tree)
        self.assertEqual(remove_reviewed_methods(current), remove_reviewed_methods(prior))

    def test_easy_exact_latest_inverse_and_scope(self):
        relative = 'fibernet/easy.py'
        raw = reviewed_api_p0_source(relative)
        prior = reviewed_easy_mapped_history_source()
        self.assertEqual(raw, reviewed_api_p1_source(relative, reverse=reviewed_easy_json_record_source(reverse=reviewed_api_audit_20261229_easy_source(reverse=reviewed_api_audit_20261229_p1_source(relative, reverse=(ROOT/relative).read_bytes())))))
        self.assertEqual(reviewed_api_p0_source(relative, reverse=raw), prior)
        self.assertNotEqual(raw, prior)
        for source in (raw, prior):
            require_public_source(relative, source)
        with self.assertRaises(AssertionError):
            reviewed_api_p0_source(relative, reverse=prior)

        def unrelated(raw):
            tree = ast.parse(raw)
            removed = []
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in (
                        'batch_simulate', '_batch_generation_inputs',
                        '_batch_stretch_inputs', '_batch_execution_record'):
                    removed.append(node)
                elif isinstance(node, ast.ImportFrom) and (
                        (node.module == 'inspect' and len(node.names) == 1 and node.names[0].asname == '_signature') or
                        (node.module == 'collections.abc' and len(node.names) == 1 and node.names[0].asname == '_Mapping')):
                    removed.append(node)
                elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_BATCH_PATTERN_SIGNATURE'
                        for t in node.targets):
                    removed.append(node)
            tree.body = [node for node in tree.body if node not in removed]
            return canonical_ast(tree)
        self.assertEqual(unrelated(raw), unrelated(prior))
        for before, after in (
                (b'unknown = set(config) - allowed', b'unknown = set()'),
                (b'not np.isfinite(radius) or radius <= 0', b'not np.isfinite(radius)'),
                (b'generation.update(nested)', b'pass')):
            self.assertIn(before, raw)
            changed = raw.replace(before, after, 1)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_p0_source(relative, reverse=changed)
        for changed in (raw+b'\n# unreviewed\n', raw.replace(b'\n', b'\r\n')):
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_p0_source(relative, reverse=changed)
        fixture = ROOT/'tests/fixtures/api_p0_contract_v1/easy_delta.json'
        original = Path.read_bytes
        def changed_read(path):
            content = original(path)
            return content+b'\n' if path == fixture else content
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed API P0 delta fixture changed'):
                reviewed_api_p0_source(relative)

    def test_accelerated_mutations_and_fixture_are_not_self_accepting(self):
        relative = 'fibernet/sim/accelerated.py'
        raw = reviewed_api_p0_source(relative)
        for before, after in (
                (b"is_3d = graph.dimension == 3", b"is_3d = pos[:, 2].max() > 1e-6"),
                (b"if expected is None or reference_digest", b"if expected is not None and reference_digest"),
                (b"if pos_def is not None:", b"if False:"),
                (b'"ramp_end_step": int(ramp_steps)', b'"ramp_end_step": 0')):
            self.assertIn(before, raw)
            changed = raw.replace(before, after, 1)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                restore_api_p0_accelerated(changed)
        for changed in (raw+b'\n# unreviewed\n', raw.replace(b'\n', b'\r\n')):
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
        fixture = ROOT/'tests/fixtures/api_p0_contract_v1/accelerated_delta.json'
        original = Path.read_bytes
        def changed_read(path):
            raw = original(path)
            return raw+b'\n' if path == fixture else raw
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed API P0 delta fixture changed'):
                reviewed_api_p0_source(relative)
        rule = 'tests/fixtures/api_p0_contract_v1/*.json -text'
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(rule), 1)


class ApiP1SourceAdmission(unittest.TestCase):
    def test_exact_sources_and_previous_layer(self):
        for relative in ('fibernet/easy.py', 'fibernet/sim/accelerated.py'):
            with self.subTest(relative=relative):
                current = (ROOT/relative).read_bytes()
                if relative == 'fibernet/sim/accelerated.py':
                    current = reviewed_api_149_source(reverse=reviewed_api_018_source(reverse=reviewed_spring_bool_compat_source(reverse=reviewed_api_audit_20261229_p1_source(relative, reverse=current))))
                else:
                    current = reviewed_easy_json_record_source(reverse=reviewed_api_audit_20261229_easy_source(reverse=reviewed_api_audit_20261229_p1_source(relative, reverse=current)))
                previous = reviewed_api_p0_source(relative)
                self.assertEqual(current, reviewed_api_p1_source(relative))
                self.assertNotEqual(current, previous)
                self.assertEqual(previous, reviewed_api_p1_source(relative, reverse=current))
                for raw in (current, previous):
                    require_public_source(relative, raw)
                with self.assertRaises(AssertionError):
                    reviewed_api_p1_source(relative, reverse=previous)
                for changed in (current+b'\n# unreviewed\n', current.replace(b'\n', b'\r\n')):
                    with self.assertRaises(AssertionError):
                        require_public_source(relative, changed)
                    with self.assertRaises(AssertionError):
                        reviewed_api_p1_source(relative, reverse=changed)

    def test_helpers_and_guard_mutations_are_rejected(self):
        for relative in API_P1_HELPER_PINS:
            raw = (ROOT/relative).read_bytes()
            require_public_source(relative, raw)
            with self.assertRaises(AssertionError):
                require_public_source(relative, raw+b'\n# unreviewed\n')
        for relative, before, after in (
                ('fibernet/easy.py', b'not np.isfinite(strain) or strain <= 0', b'False'),
                ('fibernet/sim/accelerated.py', b'@_nonreentrant_dynamics', b'@_material_options'),
                ('fibernet/sim/accelerated.py', b'validate_fem_attachments(data, array)', b'pass'),
                ('fibernet/sim/accelerated.py', b'if L_x == 0 and target_stretch != 1.0:', b'if False:'),
                ('fibernet/sim/accelerated.py', b'PreparedSchedule(rows)', b'rows')):
            raw = (ROOT/relative).read_bytes()
            if relative == 'fibernet/sim/accelerated.py':
                raw = reviewed_api_149_source(reverse=reviewed_api_018_source(reverse=reviewed_spring_bool_compat_source(reverse=reviewed_api_audit_20261229_p1_source(relative, reverse=raw))))
            else:
                raw = reviewed_easy_json_record_source(reverse=reviewed_api_audit_20261229_easy_source(reverse=reviewed_api_audit_20261229_p1_source(relative, reverse=raw)))
            self.assertIn(before, raw)
            changed = raw.replace(before, after, 1)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_p1_source(relative, reverse=changed)

    def test_fixtures_are_byte_pinned(self):
        original = Path.read_bytes
        for relative, filename in (('fibernet/easy.py', 'easy_delta.json'),
                                   ('fibernet/sim/accelerated.py', 'accelerated_delta.json')):
            fixture = ROOT/'tests/fixtures/api_p1_contract_v1'/filename
            def changed_read(path):
                content = original(path)
                return content+b'\n' if path == fixture else content
            with patch.object(Path, 'read_bytes', changed_read):
                with self.assertRaisesRegex(AssertionError, 'reviewed API P1 delta fixture changed'):
                    reviewed_api_p1_source(relative)
        rule = 'tests/fixtures/api_p1_contract_v1/*.json -text'
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(rule), 1)


class EasyJsonRecordSourceAdmission(unittest.TestCase):
    relative = 'fibernet/easy.py'

    def test_current_and_historical_scope(self):
        current = reviewed_api_audit_20261229_easy_source(reverse=reviewed_api_audit_20261229_p1_source(self.relative, reverse=(ROOT/self.relative).read_bytes()))
        previous = reviewed_api_p1_source(self.relative)
        self.assertEqual(current, reviewed_easy_json_record_source())
        self.assertNotEqual(current, previous)
        self.assertEqual(previous, reviewed_easy_json_record_source(reverse=current))
        for raw in (current, previous):
            require_public_source(self.relative, raw)
        with self.assertRaises(AssertionError):
            reviewed_easy_json_record_source(reverse=previous)

        def unrelated(raw):
            tree = ast.parse(raw)
            for node in tree.body:
                if getattr(node, 'name', None) == 'batch_simulate_from_json':
                    self.assertIsInstance(node.body[0].value, ast.Constant)
                    self.assertIsInstance(node.body[0].value.value, str)
                    del node.body[0]  # only the reviewed documentation changed
            tree.body = [node for node in tree.body
                         if getattr(node, 'name', None) != '_batch_graph_from_bytes']
            return canonical_ast(tree)
        self.assertEqual(unrelated(current), unrelated(previous))

    def test_unreviewed_reconstruction_refused(self):
        raw = reviewed_api_audit_20261229_easy_source(reverse=reviewed_api_audit_20261229_p1_source(self.relative, reverse=(ROOT/self.relative).read_bytes()))
        for before, after in (
                (b'StructureGraph._from_json_record(', b'StructureGraph.from_dict('),
                (b'json.load(stream, object_pairs_hook=_unique_json_object_pairs)',
                 b'json.load(stream)')):
            self.assertIn(before, raw)
            changed = raw.replace(before, after, 1)
            with self.assertRaises(AssertionError):
                require_public_source(self.relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_easy_json_record_source(reverse=changed)
        for changed in (raw+b'\n# unreviewed\n', raw.replace(b'\n', b'\r\n')):
            with self.assertRaises(AssertionError):
                require_public_source(self.relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_easy_json_record_source(reverse=changed)
        fixture = ROOT/'tests/fixtures/api_easy_json_record_v1/easy_delta.json'
        original = Path.read_bytes
        touched = []
        def mutated_read(path):
            content = original(path)
            if path == fixture:
                touched.append(path)
                return content+b'\n'
            return content
        require_public_source(self.relative, raw)  # warm exact immutable-byte caches
        with patch.object(Path, 'read_bytes', mutated_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed easy JSON record delta fixture changed'):
                require_public_source(self.relative, raw)
        self.assertTrue(touched)
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(
            'tests/fixtures/api_easy_json_record_v1/*.json -text'), 1)



class Audit20261229EasySourceAdmission(unittest.TestCase):
    relative = 'fibernet/easy.py'

    def test_exact_current_and_previous_scope(self):
        current = reviewed_api_audit_20261229_p1_source(self.relative, reverse=(ROOT/self.relative).read_bytes())
        previous = reviewed_easy_json_record_source()
        self.assertNotEqual(current, previous)
        self.assertEqual(current, reviewed_api_audit_20261229_easy_source())
        self.assertEqual(previous, reviewed_api_audit_20261229_easy_source(reverse=current))
        for raw in (current, previous):
            require_public_source(self.relative, raw)
        with self.assertRaises(AssertionError):
            reviewed_api_audit_20261229_easy_source(reverse=previous)
        old, new = ast.parse(previous), ast.parse(current)
        expected = {'train_model', 'batch_simulate_from_json'}
        old_defs = {n.name: n for n in old.body if isinstance(n, ast.FunctionDef)}
        new_defs = {n.name: n for n in new.body if isinstance(n, ast.FunctionDef)}
        self.assertEqual(set(old_defs), set(new_defs))
        self.assertEqual({k for k in old_defs if canonical_ast(old_defs[k]) !=
                          canonical_ast(new_defs[k])}, expected)
        for key in expected:
            self.assertEqual(canonical_ast(old_defs[key].args), canonical_ast(new_defs[key].args))
            self.assertEqual(canonical_ast(old_defs[key].returns), canonical_ast(new_defs[key].returns))
        for tree in (old, new):
            tree.body = [n for n in tree.body if getattr(n, 'name', None) not in expected]
        self.assertEqual(canonical_ast(old), canonical_ast(new))

    def test_mutations_fixture_and_helper_rejected_with_warm_caches(self):
        current = reviewed_api_audit_20261229_p1_source(self.relative, reverse=(ROOT/self.relative).read_bytes())
        require_public_source(self.relative, current)
        variants = [current+b'\n# unreviewed\n', current.replace(b'\n', b'\r\n')]
        for before, after in (
                (b'header = validate_csv_header(csv_path)', b'header = []'),
                (b'if previous is not None and previous != name:', b'if False:'),
                (b'if row["success"] == "True":', b'if False:')):
            self.assertIn(before, current)
            variants.append(current.replace(before, after, 1))
        for variant in variants:
            with self.assertRaises(AssertionError):
                require_public_source(self.relative, variant)
            with self.assertRaises(AssertionError):
                reviewed_api_audit_20261229_easy_source(reverse=variant)
        original = Path.read_bytes
        for relative, message in (
                ('tests/fixtures/api_audit_20261229_v1/easy_delta.json',
                 'reviewed audit easy delta fixture changed'),
                ('fibernet/utils/_data_validation.py', 'reviewed audit data validator changed')):
            target = ROOT/relative
            touched = []
            def mutated_read(path):
                data = original(path)
                if path == target:
                    touched.append(path)
                    return data+b'\n'
                return data
            with patch.object(Path, 'read_bytes', mutated_read):
                with self.assertRaisesRegex(AssertionError, message):
                    require_public_source(self.relative, current)
            self.assertTrue(touched)
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(
            'tests/fixtures/api_audit_20261229_v1/*.json -text'), 1)


class Audit20261229P1SourceAdmission(unittest.TestCase):
    paths = ('fibernet/api.py', 'fibernet/easy.py', 'fibernet/utils/_data_validation.py')

    def test_exact_current_previous_scope_and_signatures(self):
        for relative, prior_builder, changed, added in (
                (self.paths[0], reviewed_api_metamaterial_legacy_source,
                 {'_Registry', 'register_backend', 'list_backends', 'simulate_dynamics', 'create_metamaterial'}, set()),
                (self.paths[1], reviewed_api_audit_20261229_easy_source,
                 {'train_model', '_train_native_dataset', 'predict_named'}, set()),
                (self.paths[2], restore_audit_data_validator_source, set(),
                 {'validate_feature_names', 'require_r2_observations'})):
            with self.subTest(relative=relative):
                current = (ROOT/relative).read_bytes()
                if relative == "fibernet/api.py":
                    self.assertEqual(current, reviewed_api_audit_dynamics_20261230_source())
                    current = reviewed_api_audit_dynamics_20261230_source(reverse=current)
                if relative == "fibernet/easy.py":
                    self.assertEqual(current, reviewed_api_audit_batch_grips_20261230_source())
                    current = reviewed_api_audit_batch_grips_20261230_source(reverse=current)
                    self.assertEqual(current, reviewed_api_audit_fem_20261230_easy_source())
                    current = reviewed_api_audit_fem_20261230_easy_source(reverse=current)
                prior = prior_builder()
                self.assertNotEqual(current, prior)
                self.assertEqual(current, reviewed_api_audit_20261229_p1_source(relative))
                self.assertEqual(prior, reviewed_api_audit_20261229_p1_source(relative, reverse=current))
                with self.assertRaises(AssertionError):
                    reviewed_api_audit_20261229_p1_source(relative, reverse=prior)
                for raw in (current, prior):
                    require_public_source(relative, raw)
                old, new = ast.parse(prior), ast.parse(current)
                old_defs = {n.name: n for n in old.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
                new_defs = {n.name: n for n in new.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
                self.assertEqual(set(old_defs)-set(new_defs), set())
                self.assertEqual(set(new_defs)-set(old_defs), added)
                self.assertEqual({k for k in old_defs if canonical_ast(old_defs[k]) !=
                                  canonical_ast(new_defs[k])}, changed)
                for key in changed:
                    if isinstance(old_defs[key], ast.FunctionDef):
                        self.assertEqual(canonical_ast(old_defs[key].args), canonical_ast(new_defs[key].args))
                        self.assertEqual(canonical_ast(old_defs[key].returns), canonical_ast(new_defs[key].returns))
                if relative == self.paths[0]:
                    old_methods = {n.name: n for n in old_defs['_Registry'].body if isinstance(n, ast.FunctionDef)}
                    new_methods = {n.name: n for n in new_defs['_Registry'].body if isinstance(n, ast.FunctionDef)}
                    self.assertEqual(set(old_methods), set(new_methods))
                    self.assertEqual({k for k in old_methods if canonical_ast(old_methods[k]) !=
                                      canonical_ast(new_methods[k])}, {'register_generator', 'register_backend'})
                    for key in old_methods:
                        self.assertEqual(canonical_ast(old_methods[key].args), canonical_ast(new_methods[key].args))
                        self.assertEqual(canonical_ast(old_methods[key].returns), canonical_ast(new_methods[key].returns))
                    for definition in (old_defs['_Registry'], new_defs['_Registry']):
                        definition.body = [n for n in definition.body if getattr(n, 'name', None)
                                           not in {'register_generator', 'register_backend'}]
                    self.assertEqual(canonical_ast(old_defs['_Registry']), canonical_ast(new_defs['_Registry']))
                for tree in (old, new):
                    tree.body = [n for n in tree.body if getattr(n, 'name', None) not in changed|added]
                self.assertEqual(canonical_ast(old), canonical_ast(new))

    def test_exact_mutations_and_warm_cache_fixture_refusal(self):
        mutations = (
            (b'backend in _registry.backends', b'backend not in _registry.backends'),
            (b'force_finite=False', b'force_finite=True'),
            (b'if len(y) < 2:', b'if len(y) < 1:'),
        )
        for relative, (before, after) in zip(self.paths, mutations):
            current = (ROOT/relative).read_bytes()
            require_public_source(relative, current)
            self.assertIn(before, current)
            for raw in (current.replace(before, after, 1), current+b'\n# changed\n', current.replace(b'\n', b'\r\n')):
                with self.assertRaises(AssertionError):
                    require_public_source(relative, raw)
                with self.assertRaises(AssertionError):
                    reviewed_api_audit_20261229_p1_source(relative, reverse=raw)
        original = Path.read_bytes
        for path, message in (
                ('tests/fixtures/api_audit_20261229_p1_v1/source_delta.json', 'reviewed audit P1 source delta fixture changed'),
                ('fibernet/utils/_data_validation.py', 'reviewed audit data validator changed')):
            target = ROOT/path
            touched = []
            def mutated_read(file):
                raw = original(file)
                if file == target:
                    touched.append(file)
                    return raw+b'\n'
                return raw
            current = (ROOT/self.paths[1]).read_bytes()
            with patch.object(Path, 'read_bytes', mutated_read):
                with self.assertRaisesRegex(AssertionError, message):
                    require_public_source(self.paths[1], current)
            self.assertTrue(touched)
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(
            'tests/fixtures/api_audit_20261229_p1_v1/*.json -text'), 1)


    def test_accelerated_specimen_source_and_helper_scope(self):
        relative = 'fibernet/sim/accelerated.py'
        helper = 'fibernet/core/_fem_row_identity.py'
        raw = (ROOT/relative).read_bytes()
        previous = reviewed_spring_bool_compat_source()
        self.assertEqual(raw, reviewed_api_audit_20261229_p1_source(relative))
        self.assertEqual(previous, reviewed_api_audit_20261229_p1_source(relative, reverse=raw))
        self.assertNotEqual(raw, previous)
        for version in (raw, previous):
            require_public_source(relative, version)
        with self.assertRaises(AssertionError):
            reviewed_api_audit_20261229_p1_source(relative, reverse=previous)

        def unrelated(source):
            tree = ast.parse(source)
            result = next(n for n in tree.body if getattr(n, 'name', None) == 'SimResult')
            result.body = [n for n in result.body if getattr(n, 'name', None) != 'compute_detailed']
            return canonical_ast(tree)
        self.assertEqual(unrelated(raw), unrelated(previous))
        self.assertEqual(canonical_ast(result_detail_method(raw).args),
                         canonical_ast(result_detail_method(previous).args))
        for before, after in (
                (b'if actual != specimen:', b'if False:'),
                (b'graph_reference_digest(graph, node_ids, edge_ids, pos_orig, elements)', b'specimen'),
                (b'16*np.finfo(float).eps*scale', b'1e20')):
            self.assertIn(before, raw)
            changed = raw.replace(before, after, 1)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_audit_20261229_p1_source(relative, reverse=changed)
        helper_raw = (ROOT/helper).read_bytes()
        prior_helper = reviewed_api_audit_20261229_p1_source(helper, reverse=helper_raw)
        self.assertEqual(helper_raw, reviewed_api_audit_20261229_p1_source(helper))
        old_tree = ast.parse(prior_helper)
        new_tree = ast.parse(helper_raw)
        added = [n for n in new_tree.body if getattr(n, 'name', None) == 'graph_reference_digest']
        self.assertEqual(len(added), 1)
        new_tree.body.remove(added[0])
        self.assertEqual(canonical_ast(old_tree), canonical_ast(new_tree))
        for version in (helper_raw, prior_helper):
            require_public_source(helper, version)
        original = Path.read_bytes
        def changed_read(path):
            data = original(path)
            return data+b'\n' if path == ROOT/helper else data
        require_public_source(relative, raw)
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaises(AssertionError):
                require_public_source(relative, raw)


class Api149SourceAdmission(unittest.TestCase):
    relative = 'fibernet/sim/accelerated.py'

    def test_exact_latest_inverse_and_scope(self):
        current = reviewed_api_018_source(reverse=reviewed_spring_bool_compat_source(reverse=reviewed_api_audit_20261229_p1_source('fibernet/sim/accelerated.py', reverse=SOURCE.read_bytes())))
        previous = reviewed_api_p1_source(self.relative)
        self.assertNotEqual(current, previous)
        self.assertEqual(current, reviewed_api_149_source())
        self.assertEqual(previous, reviewed_api_149_source(reverse=current))
        for raw in (current, previous):
            require_public_source(self.relative, raw)
        with self.assertRaises(AssertionError):
            reviewed_api_149_source(reverse=previous)

        def remove_changed_functions(raw):
            tree = ast.parse(raw)
            tree.body = [node for node in tree.body if not (
                isinstance(node, ast.FunctionDef) and node.name in
                ('_normalize_spring_stiffness', '_prepare_displacement_schedule'))]
            engine = next(node for node in tree.body if getattr(node, 'name', None) == 'TaichiEngine')
            engine.body = [node for node in engine.body if getattr(node, 'name', None) != 'compute_forces']
            return canonical_ast(tree)
        self.assertEqual(remove_changed_functions(current), remove_changed_functions(previous))

    def test_mutations_are_rejected(self):
        raw = reviewed_api_018_source(reverse=reviewed_spring_bool_compat_source(reverse=reviewed_api_audit_20261229_p1_source('fibernet/sim/accelerated.py', reverse=SOURCE.read_bytes())))
        for before, after in (
                (b'_finite_real_array(stiffness, "stiffness")', b'np.asarray(stiffness)'),
                (b'if np.ma.isMaskedArray(waypoints):', b'if False:'),
                (b'_finite_real_array(step, "Schedule step", ())', b'float(step)'),
                (b'np.any(raw_edges != np.trunc(raw_edges))', b'False'),
                (b'np.any(rest_lengths <= 0)', b'np.any(rest_lengths < 0)'),
                (b'np.any(stiffness < 0)', b'False')):
            self.assertIn(before, raw)
            changed = raw.replace(before, after, 1)
            with self.assertRaises(AssertionError):
                require_public_source(self.relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_149_source(reverse=changed)
        for changed in (raw + b'\n# unreviewed\n', raw.replace(b'\n', b'\r\n')):
            with self.assertRaises(AssertionError):
                require_public_source(self.relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_149_source(reverse=changed)

    def test_fixture_is_byte_pinned(self):
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/api_149_contract_v1/accelerated_delta.json'
        def changed_read(path):
            content = original(path)
            return content+b'\n' if path == fixture else content
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed API 149 delta fixture changed'):
                reviewed_api_149_source()
        rule = 'tests/fixtures/api_149_contract_v1/*.json -text'
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(rule), 1)


class SourceByteCacheExactness(unittest.TestCase):
    def test_cache_keys_require_exact_bytes_and_hunks(self):
        self.assertEqual(_sha256_hex.cache_info().maxsize, 256)
        self.assertEqual(_replace_unique_bytes.cache_info().maxsize, 256)
        raw = bytes(bytearray(b'header\nold\nfooter\n'))
        before, after = b'old', b'new'
        expected = b'header\nnew\nfooter\n'
        error = 'nonunique synthetic test hunk'
        self.assertEqual(_sha256_hex(raw), hashlib.sha256(raw).hexdigest())
        digest_hits = _sha256_hex.cache_info().hits
        self.assertEqual(_sha256_hex(bytes(bytearray(raw))), hashlib.sha256(raw).hexdigest())
        self.assertGreater(_sha256_hex.cache_info().hits, digest_hits)
        changed = raw + b'#x'
        self.assertNotEqual(_sha256_hex(changed), _sha256_hex(raw))
        self.assertEqual(_sha256_hex(changed), hashlib.sha256(changed).hexdigest())

        self.assertEqual(_replace_unique_bytes(raw, before, after, error), expected)
        hunk_hits = _replace_unique_bytes.cache_info().hits
        self.assertEqual(_replace_unique_bytes(bytes(bytearray(raw)), before, after, error), expected)
        self.assertGreater(_replace_unique_bytes.cache_info().hits, hunk_hits)
        self.assertEqual(_replace_unique_bytes(expected, after, before, error), raw)
        self.assertEqual(_replace_unique_bytes(changed, before, after, error), expected+b'#x')
        self.assertEqual(_replace_unique_bytes(raw, before, b'other', error),
                         b'header\nother\nfooter\n')
        for invalid in (raw + before, raw.replace(before, b'missing')):
            with self.assertRaisesRegex(AssertionError, error):
                _replace_unique_bytes(invalid, before, after, error)
        self.assertEqual(_replace_unique_bytes(raw, before, after, error), expected)

    def test_result_detail_signature_cache_uses_exact_bytes_and_no_ast(self):
        self.assertEqual(_result_detail_signature.cache_info().maxsize, 8)
        raw = b'class SimResult:\n    def compute_detailed(self):\n        pass\n'
        signature = _result_detail_signature(raw)
        self.assertIsInstance(signature[0], int)
        self.assertIsInstance(signature[1], str)
        self.assertEqual(signature, _result_detail_signature(bytes(bytearray(raw))))
        self.assertNotEqual(signature, _result_detail_signature(raw.replace(b'pass', b'return 1')))
        with self.assertRaises(SyntaxError):
            _result_detail_signature(raw + b'if')
        self.assertEqual(signature, _result_detail_signature(raw))
        # Warm the actual method normalization, then tamper with a live fixture.
        method = result_detail_method(SOURCE.read_bytes())
        normalize_result_identity_method(method)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/api_audit_20261229_p1_v1/source_delta.json'
        touched = []
        def altered(path):
            value = original(path)
            if path == fixture:
                touched.append(path)
                return value+b'\n'
            return value
        with patch.object(Path, 'read_bytes', altered):
            with self.assertRaisesRegex(AssertionError, 'reviewed audit P1 source delta fixture changed'):
                normalize_result_identity_method(method)
        self.assertTrue(touched)

    def test_qualified_class_and_method_cache_is_exact_and_detached(self):
        raw = (b'@marker\nclass SimResult:\n'
               b'    @method_marker\n    def compute_detailed(self):\n        return 1\n')
        for fresh in (_fresh_simresult, _fresh_result_detail_method):
            node = fresh(raw)
            expected = canonical_ast(node)
            self.assertEqual(expected, canonical_ast(fresh(bytes(bytearray(raw)))))
            node.body.clear()
            self.assertEqual(expected, canonical_ast(fresh(raw)))
            self.assertNotEqual(expected, canonical_ast(fresh(raw.replace(b'return 1', b'return 2'))))
            with self.assertRaises(SyntaxError):
                fresh(raw+b'if')
            with self.assertRaises(AssertionError):
                fresh(raw+b'\nclass SimResult: pass\n')
        self.assertEqual(_qualified_simresult_source.cache_info().maxsize, 16)
        self.assertEqual(_result_detail_class_source.cache_info().maxsize, 8)

    def test_warm_latest_admission_still_rereads_prior_fixture(self):
        relative = 'fibernet/sim/accelerated.py'
        raw = SOURCE.read_bytes()
        require_public_source(relative, raw)
        fixture = ROOT/'tests/fixtures/api_149_contract_v1/accelerated_delta.json'
        original = Path.read_bytes
        touched = []
        def changed_read(path):
            content = original(path)
            if path == fixture:
                touched.append(path)
                return content+b'\n'
            return content
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed API 149 delta fixture changed'):
                require_public_source(relative, raw)
        self.assertTrue(touched)
        require_public_source(relative, raw)
        with self.assertRaises(AssertionError):
            require_public_source(relative, raw+b'\n# changed after cache warmup\n')


class Api018SourceAdmission(unittest.TestCase):
    relative = 'fibernet/sim/accelerated.py'

    def test_exact_latest_inverse_and_scope(self):
        current = reviewed_spring_bool_compat_source(reverse=reviewed_api_audit_20261229_p1_source('fibernet/sim/accelerated.py', reverse=SOURCE.read_bytes()))
        previous = reviewed_api_149_source()
        self.assertNotEqual(current, previous)
        self.assertEqual(current, reviewed_api_018_source())
        self.assertEqual(previous, reviewed_api_018_source(reverse=current))
        for raw in (current, previous):
            require_public_source(self.relative, raw)
        with self.assertRaises(AssertionError):
            reviewed_api_018_source(reverse=previous)

        def remove_changed_functions(raw):
            tree = ast.parse(raw)
            tree.body = [node for node in tree.body if getattr(node, 'name', None)
                         != '_partial_boundary_ties']
            engine = next(node for node in tree.body if getattr(node, 'name', None) == 'TaichiEngine')
            engine.body = [node for node in engine.body if getattr(node, 'name', None) != 'stretch_test']
            result = next(node for node in tree.body if getattr(node, 'name', None) == 'SimResult')
            result.body = [node for node in result.body if getattr(node, 'name', None) != 'to_dict']
            return canonical_ast(tree)
        self.assertEqual(remove_changed_functions(current), remove_changed_functions(previous))

    def test_mutations_are_rejected(self):
        raw = reviewed_spring_bool_compat_source(reverse=reviewed_api_audit_20261229_p1_source('fibernet/sim/accelerated.py', reverse=SOURCE.read_bytes()))
        for before, after in (
                (b"deepcopy(d['stretch_protocol'])", b"d['stretch_protocol']"),
                (b'np.count_nonzero(coords == cutoff) > np.count_nonzero(selected == cutoff)', b'False'),
                (b'if partial_ties:', b'if False:'),
                (b'"partial_boundary_ties": partial_ties', b'"partial_boundary_ties": []'),
                (b'"grip_selection": "automatic"', b'"grip_selection": "explicit"')):
            self.assertIn(before, raw)
            changed = raw.replace(before, after, 1)
            with self.assertRaises(AssertionError):
                require_public_source(self.relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_018_source(reverse=changed)
        for changed in (raw + b'\n# unreviewed\n', raw.replace(b'\n', b'\r\n')):
            with self.assertRaises(AssertionError):
                require_public_source(self.relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_018_source(reverse=changed)
        # Whole-method normalization must also reject an unreviewed writer.
        changed = ast.parse(raw.replace(b"deepcopy(d['stretch_protocol'])", b"d['stretch_protocol']", 1))
        result = next(n for n in changed.body if getattr(n, 'name', None) == 'SimResult')
        with self.assertRaises(AssertionError):
            restore_historical_save(result)

    def test_fixture_is_byte_pinned(self):
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/api_018_contract_v1/accelerated_delta.json'
        def changed_read(path):
            content = original(path)
            return content+b'\n' if path == fixture else content
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed API 018 delta fixture changed'):
                reviewed_api_018_source()
        rule = 'tests/fixtures/api_018_contract_v1/*.json -text'
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(rule), 1)


class SpringBoolCompatSourceAdmission(unittest.TestCase):
    relative = 'fibernet/sim/accelerated.py'

    def test_latest_exact_inverse_scope_and_restricted_opt_in(self):
        raw = reviewed_api_audit_20261229_p1_source(self.relative, reverse=SOURCE.read_bytes())
        previous = reviewed_api_018_source()
        self.assertEqual(raw, reviewed_spring_bool_compat_source())
        self.assertNotEqual(raw, previous)
        self.assertEqual(previous, reviewed_spring_bool_compat_source(reverse=raw))
        for version in (raw, previous):
            require_public_source(self.relative, version)
        with self.assertRaises(AssertionError):
            reviewed_spring_bool_compat_source(reverse=previous)

        def unrelated(raw):
            tree = ast.parse(raw)
            tree.body = [node for node in tree.body if getattr(node, 'name', None)
                         not in ('_finite_real_array', '_normalize_spring_stiffness')]
            engine = next(node for node in tree.body if getattr(node, 'name', None) == 'TaichiEngine')
            engine.body = [node for node in engine.body if getattr(node, 'name', None) != 'compute_forces']
            return canonical_ast(tree)
        self.assertEqual(unrelated(raw), unrelated(previous))
        tree = ast.parse(raw)
        enabled = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and getattr(node.func, 'id', None) == '_finite_real_array'
                   and any(kw.arg == 'allow_bool' for kw in node.keywords)]
        self.assertEqual(len(enabled), 2)
        for node in enabled:
            self.assertEqual(node.args[0].id, 'stiffness')
            self.assertEqual(node.args[1].value, 'stiffness')
            self.assertIs(next(kw.value.value for kw in node.keywords if kw.arg == 'allow_bool'), True)

    def test_new_validations_and_byte_pins_fail_closed(self):
        raw = reviewed_api_audit_20261229_p1_source(self.relative, reverse=SOURCE.read_bytes())
        for before, after in (
                (b'*, allow_bool=False', b'*, allow_bool=True'),
                (b'np.ma.isMaskedArray(item) or item is np.ma.masked', b'False'),
                (b"numeric_kinds = 'iufb' if allow_bool else 'iuf'", b"numeric_kinds = 'iufb'"),
                (b'_finite_real_array(stiffness, "stiffness", allow_bool=True)', b'np.asarray(stiffness)')):
            self.assertIn(before, raw)
            changed = raw.replace(before, after, 1)
            with self.assertRaises(AssertionError):
                require_public_source(self.relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_spring_bool_compat_source(reverse=changed)
        for changed in (raw+b'\n# unreviewed\n', raw.replace(b'\n', b'\r\n')):
            with self.assertRaises(AssertionError):
                require_public_source(self.relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_spring_bool_compat_source(reverse=changed)
        fixture = ROOT/'tests/fixtures/api_spring_bool_compat_v1/accelerated_delta.json'
        original = Path.read_bytes
        def mutated(path):
            content = original(path)
            return content+b'\n' if path == fixture else content
        require_public_source(self.relative, raw)  # warm exact immutable-byte caches
        with patch.object(Path, 'read_bytes', mutated):
            with self.assertRaisesRegex(AssertionError, 'reviewed spring boolean compatibility delta fixture changed'):
                require_public_source(self.relative, raw)
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(
            'tests/fixtures/api_spring_bool_compat_v1/*.json -text'), 1)



class SourceShape(unittest.TestCase):
    def test_spring_provenance_delta_is_scoped_and_bound(self):
        before = ast.parse(reviewed_result_identity_source().decode('utf-8'))
        after = ast.parse(reviewed_spring_provenance_source().decode('utf-8'))
        old = {n.name:n for n in before.body if hasattr(n, 'name')}
        new = {n.name:n for n in after.body if hasattr(n, 'name')}
        self.assertEqual(set(new)-set(old), {'_spring_coefficient_record', '_spring_provenance',
                                            '_validate_spring_provenance', '_populate_spring_result'})
        self.assertEqual(set(old)-set(new), set())
        for name in set(old)-{'SimResult', 'TaichiEngine'}:
            self.assertEqual(canonical_ast(old[name]), canonical_ast(new[name]), name)
        for cls, allowed in (('SimResult', {'compute_detailed', 'to_dict', 'load'}),
                             ('TaichiEngine', {'dynamics'})):
            old_methods = {n.name:n for n in old[cls].body if isinstance(n, ast.FunctionDef)}
            new_methods = {n.name:n for n in new[cls].body if isinstance(n, ast.FunctionDef)}
            self.assertEqual(set(old_methods), set(new_methods))
            for name in set(old_methods)-allowed:
                self.assertEqual(canonical_ast(old_methods[name]), canonical_ast(new_methods[name]), name)
        self.assertEqual(reviewed_taichi_controls_source(), reviewed_lammps_reference_source(reverse=candidate_result_processing_source(reverse=reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes())))))))

    def test_spring_provenance_persistence_mutations_are_refused(self):
        raw = SOURCE.read_bytes()
        replacements = [
            (b"_SPRING_PROVENANCE = 'spring_coefficient_provenance'", b"_SPRING_PROVENANCE = 'changed'"),
            (b"quantity_kind='force'", b"quantity_kind='force_per_length'"),
            (b"reason='omitted_from_summary'", b"reason='inferred_from_stiffness'"),
            (b"self.metadata.get('edge_ids'), detailed=detailed", b"self.metadata.get('edge_ids'), detailed=True"),
            (b"array_mode='owned'", b"array_mode='retain'"),
            (b"result.compute_detailed(graph, stiffness=normalized)", b"result.compute_detailed(graph, stiffness=1.)"),
        ]
        for before, after in replacements:
            self.assertIn(before, raw)
            with self.subTest(before=before):
                with self.assertRaises(AssertionError):
                    require_public_source('fibernet/sim/accelerated.py', raw.replace(before, after, 1))

    def test_spring_provenance_normalization_rejects_unreviewed_result_edits(self):
        tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
        result = next(n for n in tree.body if getattr(n, 'name', None)=='SimResult')
        for name in ('to_dict', 'load'):
            altered = copy.deepcopy(result)
            method = next(n for n in altered.body if isinstance(n, ast.FunctionDef) and n.name==name)
            method.body.append(ast.Pass())
            with self.subTest(method=name):
                with self.assertRaises(AssertionError):
                    restore_historical_save(altered)
        altered = copy.deepcopy(result)
        method = next(n for n in altered.body if isinstance(n, ast.FunctionDef) and n.name=='compute_detailed')
        method.body.append(ast.Pass())
        self.assertNotEqual(canonical_ast(restore_historical_save(result)),
                            canonical_ast(restore_historical_save(altered)))

    def test_result_identity_reviewed_source_is_method_scoped(self):
        baseline = public_baseline('fibernet/sim/accelerated.py').read_bytes()
        self.assertEqual(reviewed_taichi_controls_source(), reviewed_lammps_reference_source(reverse=candidate_result_processing_source(reverse=reviewed_mechanical_json_scalar_source(reverse=reviewed_taichi_import_source(reverse=reviewed_compute_detailed_validation_source(reverse=restore_api_p0_accelerated(SOURCE.read_bytes())))))))
        require_public_source('fibernet/sim/accelerated.py', reviewed_result_identity_source())
        require_public_source('fibernet/sim/accelerated.py', baseline)
        require_public_source('fibernet/sim/accelerated.py', SOURCE.read_bytes())
        approved = result_detail_method(SOURCE.read_bytes())
        historical = result_detail_method(baseline)
        self.assertEqual(canonical_ast(normalize_result_identity_method(approved)), canonical_ast(historical))

    def test_result_identity_prefix_mutations_are_refused(self):
        method = result_detail_method(SOURCE.read_bytes())
        # FEM must still precede native-material and LAMMPS routing.
        for index in (1, 2, 3):
            for mutation in ('condition', 'body', 'missing', 'extra'):
                with self.subTest(index=index, mutation=mutation):
                    changed = copy.deepcopy(method)
                    if mutation == 'condition': changed.body[index].test = ast.Constant(value=True)
                    elif mutation == 'body': changed.body[index].body = [ast.Pass()]
                    elif mutation == 'extra': changed.body[index].body.append(ast.Pass())
                    else: del changed.body[index]
                    with self.assertRaises(AssertionError):
                        remove_public_lammps_branch(changed, 'SimResult.compute_detailed')
        changed = copy.deepcopy(method)
        changed.args.defaults = [ast.Constant(value=1.)]
        with self.assertRaises(AssertionError): normalize_result_identity_method(changed)
        changed = copy.deepcopy(method)
        call = next(n for n in ast.walk(changed) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == '_strict_state_ids')
        call.keywords.append(ast.keyword(arg='nonnegative', value=ast.Constant(value=True)))
        with self.assertRaises(AssertionError): normalize_result_identity_method(changed)

    def test_result_identity_arithmetic_mutations_are_refused(self):
        method = result_detail_method(SOURCE.read_bytes())
        changed = copy.deepcopy(method)
        force = next(n for n in ast.walk(changed) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'forces' for t in n.targets))
        force.value.op = ast.Add()
        with self.assertRaises(AssertionError): normalize_result_identity_method(changed)
        changed = copy.deepcopy(method)
        energy = next(n for n in ast.walk(changed) if isinstance(n, ast.keyword) and n.arg == 'energy')
        energy.value = ast.Constant(value=0.)
        with self.assertRaises(AssertionError): normalize_result_identity_method(changed)

    def test_result_identity_normalization_preserves_appended_statements(self):
        method = result_detail_method(SOURCE.read_bytes())
        changed = copy.deepcopy(method)
        tail = ast.parse('unrelated_appended_statement = 17').body[0]
        changed.body.append(tail)
        original = canonical_ast(changed)
        normalized = normalize_result_identity_method(changed)
        self.assertEqual(canonical_ast(changed), original)
        self.assertEqual(canonical_ast(normalized.body[-1]), canonical_ast(tail))
        self.assertIsNot(normalized.body[-1], tail)
        self.assertNotEqual(canonical_ast(normalize_result_identity_method(method)), canonical_ast(normalized))
        raw = SOURCE.read_bytes()
        appended = raw.replace(b'\n    def to_dict(', b'\n        unrelated_appended_statement = 17\n\n    def to_dict(', 1)
        self.assertNotEqual(appended, raw)
        with self.assertRaises(AssertionError): require_public_source('fibernet/sim/accelerated.py', appended)

    def test_result_identity_unrelated_source_mutations_are_refused(self):
        raw = SOURCE.read_bytes()
        changes = [raw+b'\n# unrelated comment\n', raw.replace(b'\n', b'\r\n'),
                   raw.replace(b'max_displacement: float = 0.0', b'max_displacement: float = 1.0', 1),
                   raw.replace(b'def to_dict(self, detailed: bool = False)', b'def to_dict(self, detailed: bool = True)', 1),
                   raw.replace(b'forces = spring_coefficients * strain', b'forces = spring_coefficients + strain', 1)]
        for changed in changes:
            self.assertNotEqual(changed, raw)
            with self.subTest(changed=changed[-80:]):
                with self.assertRaises(AssertionError): require_public_source('fibernet/sim/accelerated.py', changed)

    def test_versioned_source_provenance_and_unchanged_kernels(self):
        manifest=json.loads((ROOT/'tests/fixtures/public_api_contract_v2/manifest.json').read_text())
        self.assertEqual(set(manifest['sources']), set(API_V2_MODULES))
        for relative, hashes in manifest['sources'].items():
            old=ROOT/'tests/fixtures/public_source_contract'/Path(relative).with_suffix('.py.txt')
            self.assertEqual(hashlib.sha256(old.read_bytes()).hexdigest(), hashes['prior_sha256'])
            self.assertEqual(hashlib.sha256(public_baseline(relative).read_bytes()).hexdigest(), hashes['sha256'])
        def kernels(raw):
            return [canonical_ast(n) for n in ast.walk(ast.parse(raw))
                    if isinstance(n, ast.FunctionDef) and any(
                        isinstance(d, ast.Attribute) and isinstance(d.value, ast.Name)
                        and d.value.id == 'ti' and d.attr in ('kernel', 'func')
                        for d in n.decorator_list)]
        old=ROOT/'tests/fixtures/public_source_contract/fibernet/sim/accelerated.py.txt'
        self.assertEqual(kernels(old.read_text()), kernels(SOURCE.read_text()))

    def test_engine_matches_checked_in_public_source(self):
        require_public_source('fibernet/sim/accelerated.py',SOURCE.read_bytes())

    def test_lammps_prefix_mutations_are_refused(self):
        tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
        targets={n.name:n for n in tree.body if getattr(n,'name',None) in ('_validate_result_state','_dynamics_state_summary')}
        result=next(n for n in tree.body if getattr(n,'name',None)=='SimResult')
        targets['SimResult.compute_detailed']=next(n for n in result.body if getattr(n,'name',None)=='compute_detailed')
        for key,function in targets.items():
            index=1 if key.startswith('SimResult.') else 0
            remove_public_lammps_branch(function,key)
            for mutation in ('condition','body','missing','extra'):
                with self.subTest(key=key,mutation=mutation):
                    node=copy.deepcopy(function)
                    if mutation=='condition':node.body[index].test=ast.Constant(value=True)
                    elif mutation=='body':node.body[index].body=[ast.Pass()]
                    elif mutation=='extra':node.body[index].body.append(ast.Pass())
                    else:del node.body[index]
                    with self.assertRaises(AssertionError):remove_public_lammps_branch(node,key)

    def test_lammps_normalization_preserves_unrelated_statements(self):
        tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
        for name in ('_validate_result_state','_dynamics_state_summary'):
            function=next(n for n in tree.body if getattr(n,'name',None)==name)
            changed=copy.deepcopy(function);changed.body.append(ast.Pass())
            clean=remove_public_lammps_branch(function,name)
            remainder=remove_public_lammps_branch(changed,name)
            self.assertNotEqual(canonical_ast(clean),canonical_ast(remainder))
        result=next(n for n in tree.body if getattr(n,'name',None)=='SimResult')
        changed=copy.deepcopy(result)
        method=next(n for n in changed.body if getattr(n,'name',None)=='compute_detailed')
        method.body.append(ast.Pass())
        self.assertNotEqual(canonical_ast(restore_historical_save(result)),canonical_ast(restore_historical_save(changed)))

    def test_public_facades_match_checked_in_sources(self):
        for path in PUBLIC_MODULES[:3]:
            with self.subTest(path=path):require_public_source(path,(ROOT/path).read_bytes())

    def test_reviewed_optional_facades_are_exact(self):
        for relative in FACADE_PINS:
            raw = reviewed_facade(relative)
            require_public_source(relative, raw)
            require_public_source(relative, (ROOT/relative).read_bytes())
            if relative == 'fibernet/sim/__init__.py':
                require_public_source(relative, prior_sim_facade())
            # Both unrelated edits and edits inside lazily extracted declarations
            # or functions require a fresh source review, including whitespace.
            mutations = [raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                         raw.replace(b'def __getattr__(name):', b'def __getattr__(name): # changed', 1),
                         raw.replace(b'_LAZY_EXPORTS = {', b'_LAZY_EXPORTS = { # changed', 1)]
            for changed in mutations:
                self.assertNotEqual(changed, raw)
                with self.subTest(relative=relative, changed=changed[:40]):
                    with self.assertRaises(AssertionError):require_public_source(relative, changed)
        root = reviewed_facade('fibernet/__init__.py')
        changed = root.replace(b'_LAZY_MODULES = {', b'_LAZY_MODULES = { # changed', 1)
        self.assertNotEqual(changed, root)
        with self.assertRaises(AssertionError):require_public_source('fibernet/__init__.py', changed)

    def test_reviewed_nodal_controls_facade_is_exact(self):
        relative = 'fibernet/sim/__init__.py'
        raw = reviewed_nodal_controls_facade()
        require_public_source(relative, raw)
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(b'prepare_nodal_controls', b'wrong_controls', 1),
                        raw.replace(b'PreparedNodalControls', b'WrongControls', 1),
                        raw.replace(b'def __getattr__(name):', b'def __getattr__(name): # changed', 1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/optional_facades_v2/sim_nodal_controls.py.txt'
        def changed_read(path):
            value = original(path)
            return value+b'\n' if path == fixture else value
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed nodal controls facade changed'):
                reviewed_nodal_controls_facade()

    def test_reviewed_thermoelastic_facade_is_exact(self):
        relative = 'fibernet/sim/__init__.py'
        raw = reviewed_thermoelastic_facade()
        self.assertEqual(raw, reviewed_lammps_capability_facade(reverse=reviewed_archived_ge_facade(reverse=(ROOT/relative).read_bytes())))
        require_public_source(relative, raw)
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(b'ThermoelasticSizeLimits', b'WrongLimits', 1),
                        raw.replace(b'solve_thermoelastic_network_snapshot', b'wrong_owner', 1),
                        raw.replace(b'prepare_nodal_controls', b'wrong_controls', 1),
                        raw.replace(b'def __getattr__(name):', b'def __getattr__(name): # changed', 1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/optional_facades_v2/sim_thermoelastic.py.txt'
        def changed_read(path):
            value = original(path)
            return value+b'\n' if path == fixture else value
        with patch.object(Path, 'read_bytes', changed_read):
            with self.assertRaisesRegex(AssertionError, 'reviewed thermoelastic facade changed'):
                reviewed_thermoelastic_facade()

    def test_reviewed_fiber_network_profile_facade_is_exact_and_reversible(self):
        relative = 'fibernet/__init__.py'
        raw = reviewed_fiber_network_profile_facade()
        self.assertEqual(raw, reviewed_octet_fcc_facade(reverse=reviewed_root_train_policy_source(reverse=(ROOT/relative).read_bytes())))
        self.assertEqual(reviewed_fiber_network_profile_facade(reverse=raw),
                         reviewed_facade(relative))
        for admitted in (public_baseline(relative).read_bytes(), reviewed_facade(relative), raw):
            require_public_source(relative, admitted)
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(b'FiberNetworkProfile', b'WrongProfile', 1),
                        raw.replace(b'fibernet.core.fiber_network_profile', b'fibernet.core.network', 1),
                        raw.replace(b'"FiberNetworkProjectionLimits",', b'"WrongLimits",', 1),
                        raw.replace(b'def __getattr__(name):', b'def __getattr__(name): # changed', 1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_fiber_network_profile_facade(reverse=changed)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/optional_facades_v2/root_fiber_network_profile_delta.json'
        for mutation in (lambda value: value+b'\n',
                         lambda value: value.replace(b'FiberNetworkProfile', b'WrongProfile', 1)):
            def changed_read(path):
                value = original(path)
                return mutation(value) if path == fixture else value
            with patch.object(Path, 'read_bytes', changed_read):
                with self.assertRaisesRegex(AssertionError, 'reviewed FiberNetwork profile facade delta changed'):
                    reviewed_fiber_network_profile_facade()

    def test_reviewed_octet_fcc_facade_is_exact_and_reversible(self):
        relative = 'fibernet/__init__.py'
        raw = reviewed_octet_fcc_facade()
        base = reviewed_fiber_network_profile_facade()
        self.assertEqual(raw, reviewed_root_train_policy_source(reverse=(ROOT/relative).read_bytes()))
        self.assertEqual(reviewed_octet_fcc_facade(reverse=raw), base)
        self.assertEqual(reviewed_fiber_network_profile_facade(reverse=base),
                         reviewed_facade(relative))
        for admitted in (public_baseline(relative).read_bytes(), reviewed_facade(relative), base, raw):
            require_public_source(relative, admitted)
        import_line = b'from fibernet.gen.standard_lattice import octet_fcc_v1\n'
        export_line = b'__all__.append("octet_fcc_v1")\n'
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(import_line, b'', 1), raw.replace(export_line, b'', 1),
                        raw.replace(import_line, import_line+import_line, 1),
                        raw.replace(export_line, export_line+export_line, 1),
                        raw.replace(b'fibernet.gen.standard_lattice', b'fibernet.gen.pattern', 1),
                        raw.replace(b'octet_fcc_v1', b'wrong_octet', 1),
                        raw.replace(export_line, b'__all__.append("wrong_octet")\n', 1),
                        raw.replace(b'FiberNetworkProfile', b'WrongProfile', 1),
                        raw.replace(b'def __getattr__(name):', b'def __getattr__(name): # changed', 1),
                        raw.replace(b'_LAZY_EXPORTS = {', b'_LAZY_EXPORTS = { # changed', 1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_octet_fcc_facade(reverse=changed)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/standard_octet_v1/root_facade_delta.json'
        for mutation in (lambda value: value+b'\n',
                         lambda value: value.replace(b'octet_fcc_v1', b'wrong_octet', 1)):
            def changed_read(path):
                value = original(path)
                return mutation(value) if path == fixture else value
            with patch.object(Path, 'read_bytes', changed_read):
                with self.assertRaisesRegex(AssertionError, 'reviewed octet FCC facade delta changed'):
                    reviewed_octet_fcc_facade()

    def test_reviewed_lammps_capability_facade_is_exact_and_reversible(self):
        relative = 'fibernet/sim/__init__.py'
        raw = reviewed_lammps_capability_facade()
        self.assertEqual(raw, reviewed_archived_ge_facade(reverse=(ROOT/relative).read_bytes()))
        self.assertEqual(reviewed_lammps_capability_facade(reverse=raw),
                         reviewed_thermoelastic_facade())
        require_public_source(relative, raw)
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(b'lammps_source_capabilities', b'wrong_capabilities', 1),
                        raw.replace(b'fibernet.sim._lammps_result', b'fibernet.sim.accelerated', 1),
                        raw.replace(b'ThermoelasticSizeLimits', b'WrongLimits', 1),
                        raw.replace(b'prepare_nodal_controls', b'wrong_controls', 1),
                        raw.replace(b'def __getattr__(name):', b'def __getattr__(name): # changed', 1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_lammps_capability_facade(reverse=changed)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/optional_facades_v2/sim_lammps_capabilities_delta.json'
        for mutation in (lambda value: value+b'\n',
                         lambda value: value.replace(b'lammps_source_capabilities', b'wrong_capabilities', 1)):
            def changed_read(path):
                value = original(path)
                return mutation(value) if path == fixture else value
            with patch.object(Path, 'read_bytes', changed_read):
                with self.assertRaisesRegex(AssertionError, 'reviewed LAMMPS facade delta changed'):
                    reviewed_lammps_capability_facade()

    def test_reviewed_archived_ge_facade_is_exact_and_reversible(self):
        relative = 'fibernet/sim/__init__.py'
        raw = reviewed_archived_ge_facade()
        self.assertEqual(raw, (ROOT/relative).read_bytes())
        self.assertEqual(reviewed_archived_ge_facade(reverse=raw),
                         reviewed_lammps_capability_facade())
        require_public_source(relative, raw)
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(b'import_archived_ge_state', b'wrong_capabilities', 1),
                        raw.replace(b'ArchivedGEProjection', b'WrongProjection', 1),
                        raw.replace(b'fibernet.sim.archived_ge', b'fibernet.sim.accelerated', 1),
                        raw.replace(b'ThermoelasticSizeLimits', b'WrongLimits', 1),
                        raw.replace(b'prepare_nodal_controls', b'wrong_controls', 1),
                        raw.replace(b'def __getattr__(name):', b'def __getattr__(name): # changed', 1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_archived_ge_facade(reverse=changed)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/optional_facades_v2/sim_archived_ge_delta.json'
        for mutation in (lambda value: value+b'\n',
                         lambda value: value.replace(b'import_archived_ge_state', b'wrong_capabilities', 1)):
            def changed_read(path):
                value = original(path)
                return mutation(value) if path == fixture else value
            with patch.object(Path, 'read_bytes', changed_read):
                with self.assertRaisesRegex(AssertionError, 'reviewed archived GE facade delta changed'):
                    reviewed_archived_ge_facade()

    def test_dimension_aware_show_is_exact_and_reversible(self):
        raw = reviewed_easy_show_source()
        self.assertEqual(raw, reviewed_easy_batch_report_source(reverse=reviewed_easy_optional_import_source(reverse=reviewed_easy_train_policy_source(reverse=restore_reviewed_release_easy_source((ROOT/'fibernet/easy.py').read_bytes())))))
        self.assertEqual(reviewed_easy_show_source(reverse=raw),
                         reviewed_taichi_geometry_source('fibernet/easy.py'))
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(b'graph.dimension == 3', b'graph.dimension == 2', 1),
                        raw.replace(b'signature(renderer).bind', b'signature(renderer).bind_partial', 1),
                        raw.replace(b'kwargs.setdefault("dpi", 150)', b'kwargs.setdefault("dpi", 10)', 1),
                        raw.replace(b'def simulate(', b'def changed_simulate(', 1)):
            with self.assertRaises(AssertionError):
                require_public_source('fibernet/easy.py', changed)
            with self.assertRaises(AssertionError):
                reviewed_easy_show_source(reverse=changed)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/easy_show_dimension_v1/easy_delta.json'
        def mutated(path):
            raw = original(path)
            return raw+b'\n' if path == fixture else raw
        with patch.object(Path, 'read_bytes', mutated):
            with self.assertRaisesRegex(AssertionError, 'dimension-aware show source delta changed'):
                reviewed_easy_show_source()

    def test_batch_report_source_is_exact_and_reversible(self):
        raw = reviewed_easy_batch_report_source()
        self.assertEqual(raw, reviewed_easy_optional_import_source(reverse=reviewed_easy_train_policy_source(reverse=restore_reviewed_release_easy_source((ROOT/'fibernet/easy.py').read_bytes()))))
        self.assertEqual(reviewed_easy_batch_report_source(reverse=raw), reviewed_easy_show_source())
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(b'report_path: Optional[str] = None', b'report_path: Optional[str] = "shared.json"', 1),
                        raw.replace(b'os.path.samefile(destination, csv_path)', b'False', 1),
                        raw.replace(b'allow_nan=False', b'allow_nan=True', 1),
                        raw.replace(b'def simulate(', b'def changed_simulate(', 1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError):
                require_public_source('fibernet/easy.py', changed)
            with self.assertRaises(AssertionError):
                reviewed_easy_batch_report_source(reverse=changed)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/easy_batch_report_v1/easy_delta.json'
        def mutated(path):
            raw = original(path)
            return raw+b'\n' if path == fixture else raw
        with patch.object(Path, 'read_bytes', mutated):
            with self.assertRaisesRegex(AssertionError, 'batch report source delta changed'):
                reviewed_easy_batch_report_source()

    def test_legacy_analysis_source_is_exact_and_reversible(self):
        raw = reviewed_legacy_analysis_source()
        self.assertEqual(raw, reviewed_api_json_source(reverse=reviewed_api_vtp_fields_source(reverse=reviewed_api_metamaterial_legacy_source(reverse=reviewed_api_audit_20261229_p1_source('fibernet/api.py', reverse=(ROOT/'fibernet/api.py').read_bytes())))))
        self.assertEqual(reviewed_legacy_analysis_source(reverse=raw), reviewed_native_io_source())
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(b'return analyze_legacy_endpoints(network)', b'return {}', 1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError):
                require_public_source('fibernet/api.py', changed)
            with self.assertRaises(AssertionError):
                reviewed_legacy_analysis_source(reverse=changed)

    def test_native_io_source_is_exact_and_reversible(self):
        raw = reviewed_native_io_source()
        self.assertEqual(raw, reviewed_legacy_analysis_source(reverse=reviewed_api_json_source(reverse=reviewed_api_vtp_fields_source(reverse=reviewed_api_metamaterial_legacy_source(reverse=reviewed_api_audit_20261229_p1_source('fibernet/api.py', reverse=(ROOT/'fibernet/api.py').read_bytes()))))))
        self.assertEqual(reviewed_native_io_source(reverse=raw), public_baseline('fibernet/api.py').read_bytes())
        for changed in (raw+b'\npass\n', raw.replace(b'\n', b'\r\n'),
                        raw.replace(b'return _StructureGraph.from_dict(data)', b'return FiberNetwork.from_dict(data)', 1),
                        raw.replace(b'if graph_fields and network_fields:', b'if False:', 1),
                        raw.replace(b'def analyze(', b'def changed_analyze(', 1)):
            self.assertNotEqual(changed, raw)
            with self.assertRaises(AssertionError):
                require_public_source('fibernet/api.py', changed)
            with self.assertRaises(AssertionError):
                reviewed_native_io_source(reverse=changed)
        original = Path.read_bytes
        fixture = ROOT/'tests/fixtures/native_io_dispatch_v1/api_delta.json'
        def mutated(path):
            raw = original(path)
            return raw+b'\n' if path == fixture else raw
        with patch.object(Path, 'read_bytes', mutated):
            with self.assertRaisesRegex(AssertionError, 'native IO source delta changed'):
                reviewed_native_io_source()

    def test_lazy_easy_all_extension(self):
        tree=ast.parse(reviewed_easy_train_policy_source(reverse=restore_reviewed_release_easy_source((ROOT/'fibernet/easy.py').read_bytes())))
        extra=[n for n in tree.body if isinstance(n,ast.AugAssign) and isinstance(n.target,ast.Name) and n.target.id=='__all__']
        self.assertEqual(len(extra),1)
        self.assertEqual(ast.literal_eval(extra[0].value),['render_graph','render_deformation'])

    def test_energy_helper_and_lazy_viz_match_public_sources(self):
        for path in ('fibernet/viz/__init__.py','fibernet/sim/_energy_accounting.py'):
            with self.subTest(path=path):require_public_source(path,(ROOT/path).read_bytes())

    def test_public_source_mutations_are_refused(self):
        for path in PUBLIC_MODULES:
            raw=public_baseline(path).read_bytes()
            require_public_source(path,raw)
            with self.subTest(path=path):
                with self.assertRaises(AssertionError):require_public_source(path,raw+b'\npass\n')

    def test_checkout_line_endings_follow_source_contract(self):
        for path in PUBLIC_MODULES:
            raw=public_baseline(path).read_bytes()
            for changed in (raw+b'\n# changed\n',raw.replace(b'\n',b'\r\n')):
                with self.subTest(path=path):
                    if path in PUBLIC_MODULES[3:] or path in API_V2_MODULES:
                        with self.assertRaises(AssertionError):require_public_source(path,changed)
                    else:
                        require_public_source(path,changed)

    def test_writer_mutation_is_refused(self):
        tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
        result=next(n for n in tree.body if getattr(n,'name',None)=='SimResult')
        writer=next(n for n in result.body if isinstance(n,ast.FunctionDef) and n.name=='save')
        writer.body.append(ast.Pass())
        with self.assertRaises(AssertionError):restore_historical_save(result)

    def test_public_baseline_path_is_allowlisted(self):
        for path in ('../outside','fibernet/not_a_contract.py','/etc/passwd'):
            with self.assertRaises(ValueError):public_baseline(path)

    def test_python39_syntax(self):
        for path in PUBLIC_MODULES:
            ast.parse((ROOT/path).read_text(encoding='utf-8'),filename=path,feature_version=(3,9))

if __name__=='__main__':unittest.main()

class AuditFem20261230SourceAdmission(unittest.TestCase):
    def test_exact_latest_inverse_and_negative_source(self):
        relative = 'fibernet/easy.py'
        actual = reviewed_api_audit_batch_grips_20261230_source(reverse=(ROOT/relative).read_bytes())
        previous = reviewed_api_audit_20261229_p1_source(relative)
        self.assertEqual(actual, reviewed_api_audit_fem_20261230_easy_source())
        self.assertEqual(previous, reviewed_api_audit_fem_20261230_easy_source(reverse=actual))
        for changed in (actual+b'\n# tamper\n', actual.replace(b'if xmin == xmax:', b'if False:', 1)):
            self.assertNotEqual(changed, actual)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_audit_fem_20261230_easy_source(reverse=changed)

    def test_exact_fixture_pin_warm_cache(self):
        fixture = ROOT/'tests/fixtures/api_audit_fem_20261230_v1/easy_delta.json'
        original = Path.read_bytes
        def modified(path):
            data = original(path)
            return data+b'\n' if path == fixture else data
        current = reviewed_api_audit_fem_20261230_easy_source()
        with patch.object(Path, 'read_bytes', modified):
            with self.assertRaisesRegex(AssertionError, 'reviewed FEM audit easy delta fixture changed'):
                require_public_source('fibernet/easy.py', current)

class AuditBatchGrips20261230SourceAdmission(unittest.TestCase):
    def test_exact_previous_and_inverse(self):
        relative = 'fibernet/easy.py'
        actual = (ROOT/relative).read_bytes()
        prior = reviewed_api_audit_fem_20261230_easy_source()
        self.assertEqual(actual, reviewed_api_audit_batch_grips_20261230_source())
        self.assertEqual(prior, reviewed_api_audit_batch_grips_20261230_source(reverse=actual))
        self.assertNotEqual(prior, actual)
        for value in (actual, prior):
            require_public_source(relative, value)
        for changed in (actual+b'\n# tamper\n',
                        actual.replace(b'protocol.get("partial_boundary_ties") != []', b'False',1)):
            self.assertNotEqual(actual, changed)
            with self.assertRaises(AssertionError):
                require_public_source(relative, changed)
            with self.assertRaises(AssertionError):
                reviewed_api_audit_batch_grips_20261230_source(reverse=changed)
        with self.assertRaises(AssertionError):
            reviewed_api_audit_batch_grips_20261230_source(reverse=prior)

    def test_exact_fixture_pin(self):
        fixture = ROOT/'tests/fixtures/api_audit_batch_grips_20261230_v1/easy_delta.json'
        original = Path.read_bytes
        current = reviewed_api_audit_batch_grips_20261230_source()
        def modified(path):
            data = original(path)
            return data+b'\n' if path == fixture else data
        with patch.object(Path, 'read_bytes', modified):
            with self.assertRaisesRegex(AssertionError, 'reviewed batch grip audit delta fixture changed'):
                require_public_source('fibernet/easy.py', current)
        self.assertEqual((ROOT/'.gitattributes').read_text(encoding='utf-8').splitlines().count(
            'tests/fixtures/api_audit_batch_grips_20261230_v1/*.json -text'), 1)
