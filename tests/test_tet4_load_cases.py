from functools import wraps
from pathlib import Path
from typing import Union, get_type_hints
import runpy
import numpy as np
import pytest

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim import tet4
from fibernet.sim.tet4 import solve_static_tet4_load_cases

build=runpy.run_path(str(Path(__file__).resolve().parents[1]/'examples'/'tet4_static_two_material.py'))['build_example']

def test_batch_signature_resolves_runtime_type_hints():
    assert get_type_hints(solve_static_tet4_load_cases)['force_cases'] == Union[list, tuple]


def assert_result(a,b):
    for field in ('node_ids','displacement_m','reaction_N','fixed_mask'):
        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
    for field in ('strain_energy_J','half_external_work_J','free_residual_inf_N',
                  'normalized_backward_error','relative_energy_work_error','cell_fields'):
        assert getattr(a,field)==getattr(b,field)

def test_fixed_controls_exact_parity_shared_preparation_distinct_result_ownership(monkeypatch):
    mesh,base,fixed=build(0)
    clamp=next(iter(fixed))
    force_cases=[{},base,{clamp:(-1e-170,0.,0.)},{j:tuple(-3*x for x in v) for j,v in base.items()}]
    expected=tuple(tet4.solve_static_tet4(mesh,forces_by_id=f,fixed_dofs_by_id=fixed) for f in force_cases)
    counts={}
    def watch(owner,name):
        f=getattr(owner,name);counts[name]=0
        @wraps(f)
        def wrapper(*a,**k):
            counts[name]+=1
            return f(*a,**k)
        monkeypatch.setattr(owner,name,wrapper)
    for name in ('_validate_static_mesh','_static_topology_plan','_assemble','_factor_band'):
        watch(tet4,name)
    for name in ('cholesky_banded','cho_solve_banded'):watch(tet4.linalg,name)
    actual=solve_static_tet4_load_cases(mesh,force_cases=force_cases,fixed_dofs_by_id=fixed)
    assert counts=={'_validate_static_mesh':1,'_static_topology_plan':1,'_assemble':1,
                    '_factor_band':1,'cholesky_banded':2,'cho_solve_banded':2}
    assert len(actual)==4 and actual[2].strain_energy_J==0 and actual[2].reaction_N.sum(axis=0)[0]==1e-170
    for a,b in zip(actual,expected): assert_result(a,b)
    for attr in ('node_ids','fixed_mask','displacement_m','reaction_N'):
        a,b=getattr(actual[0],attr),getattr(actual[1],attr)
        assert not a.flags.writeable and not b.flags.writeable and not np.shares_memory(a,b)
    assert not np.shares_memory(actual[0].node_ids,mesh.node_ids)

def test_shared_factor_does_not_mask_tiny_free_load_or_hide_zero_rhs_rank_check(monkeypatch):
    mesh,good,fixed=build(0)
    free=next(iter(good))
    tiny_energy={free:(1e-170,0.,0.)}
    for f in (
        lambda: tet4.solve_static_tet4(mesh,forces_by_id=tiny_energy,fixed_dofs_by_id=fixed),
        lambda: solve_static_tet4_load_cases(mesh,force_cases=[good,tiny_energy],fixed_dofs_by_id=fixed),
    ):
        with pytest.raises(ValueError,match='positive work/energy'):
            f()
    def floor(*args):raise ValueError('probe factor floor on zero RHS')
    monkeypatch.setattr(tet4,'_factor_band',floor)
    with pytest.raises(ValueError,match='probe factor floor'):
        solve_static_tet4_load_cases(mesh,force_cases=[{}],fixed_dofs_by_id=fixed)

def test_count_and_late_invalid_case_fail_before_assembly(monkeypatch):
    mesh,base,fixed=build(0)
    def forbidden(*a,**k): raise AssertionError('invalid case before any numeric assembly')
    monkeypatch.setattr(tet4,'_assemble',forbidden)
    for over in ([], [{}]*9,iter([base]), {'case':base}):
        with pytest.raises(ValueError,match='ordered list or tuple'):
            solve_static_tet4_load_cases(mesh,force_cases=over,fixed_dofs_by_id=fixed)
    nid=next(iter(base))
    for bad,reason in (({1:(1.,0.,0.)},'foreign'),({nid:(2**53+1,0.,0.)},'exactly representable'),
                      ({nid:(np.uint64(1).view(np.float64),0.,0.)},'normal binary64')):
        with pytest.raises(ValueError,match=reason):
            solve_static_tet4_load_cases(mesh,force_cases=[base,bad],fixed_dofs_by_id=fixed)


def face_joined_mesh():
    # The two tetrahedra share one full face, a supported conforming body.
    xyz = .001 * np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,-1]],dtype=float)
    ids = np.array([2**63 + 5, 2**53 + 91, 19, 91, 2**64 - 1], dtype=np.uint64)
    mesh = Tet4Bundle(
        xyz, [[0, 1, 2, 3], [0, 1, 2, 4]], ids,
        [2**63+77, 3], [1, 2],
        {1: dict(young_modulus_pa=1e9, poisson_ratio=.25),
         2: dict(young_modulus_pa=2e9, poisson_ratio=.25)}, "m",
    )
    one_held = {int(ids[0]): ('x','y','z')}
    transverse = {int(ids[4]): (0., 2e-4, 0.)}  # finite moment about the held point
    return mesh, ids, one_held, transverse


def test_physical_unrestrained_rotation_rejects_zero_first_rhs_same_as_scalar_without_mocks():
    mesh, _, held, transverse = face_joined_mesh()
    # An infinitesimal rigid rotation about the held origin's x axis is a
    # zero-strain mode, vanishes at that node, and does work under this force.
    u_rigid = np.cross([1.,0.,0.],mesh.points)
    np.testing.assert_array_equal(u_rigid[0],0.)
    assert np.dot(next(iter(transverse.values())),u_rigid[4]) > 0.
    messages=[]
    for force in ({},transverse):
        with pytest.raises(ValueError, match='restraints do not suppress six rigid modes') as exc:
            tet4.solve_static_tet4(mesh, forces_by_id=force, fixed_dofs_by_id=held)
        messages.append(str(exc.value))
    with pytest.raises(ValueError, match='restraints do not suppress six rigid modes') as exc:
        solve_static_tet4_load_cases(mesh, force_cases=[{},transverse], fixed_dofs_by_id=held)
    assert all(message == str(exc.value) for message in messages)


def test_all_held_same_mesh_gives_exact_reactions_without_mocks():
    mesh, ids, _, transverse = face_joined_mesh()
    held = dict.fromkeys(map(int,ids), ('x','y','z'))
    opposite = {int(ids[2]):(1e-170, -1.5e-170, 3e-170)}
    forces = ({},transverse,opposite)
    out = solve_static_tet4_load_cases(mesh, force_cases=forces, fixed_dofs_by_id=held)
    assert len(out) == 3
    for result, force in zip(out,forces):
        assert_result(result, tet4.solve_static_tet4(mesh,forces_by_id=force,fixed_dofs_by_id=held))
        np.testing.assert_array_equal(result.displacement_m,0.)
        np.testing.assert_array_equal(result.reaction_N,[-np.asarray(force.get(int(n),(0.,0.,0.))) for n in ids])
        assert result.fixed_mask.all()
        assert result.half_external_work_J == result.strain_energy_J == 0.


def test_maximum_eight_signed_cases_stable_uint64_order_no_alias_and_same_physics():
    mesh, standard, held = build(0)
    ids = tuple(map(int,mesh.node_ids))
    assert mesh.node_ids.dtype == np.uint64 and max(ids) > 2**63 and min(standard) > 2**53
    scales = (-4., 0., .5, -1., 8., -2., 2., -.125)
    cases = [{k:tuple(s*np.asarray(v)) for k,v in standard.items()} for s in scales]
    results = solve_static_tet4_load_cases(mesh,force_cases=cases,fixed_dofs_by_id=held)
    assert len(results) == 8
    for scale,mapping,got in zip(scales,cases,results):
        assert_result(got,tet4.solve_static_tet4(mesh,forces_by_id=mapping,fixed_dofs_by_id=held))
        assert tuple(map(int,got.node_ids)) == ids
        np.testing.assert_allclose(got.reaction_N.sum(axis=0),[-scale*.001,0.,0.],rtol=1e-12,atol=1e-16)
        np.testing.assert_allclose(got.displacement_m[:,0],
              scale*(1e-6*np.minimum(mesh.points[:,0],.5)+.5e-6*np.maximum(mesh.points[:,0]-.5,0)),rtol=2e-12,atol=1e-19)
        np.testing.assert_allclose(got.strain_energy_J,.5*.001*.75e-6*scale**2,rtol=2e-12,atol=0.)
    for name in ('node_ids','fixed_mask','displacement_m','reaction_N'):
        arrays=[getattr(r,name) for r in results]
        assert all(not a.flags.writeable for a in arrays)
        assert all(not np.shares_memory(a,b) for i,a in enumerate(arrays) for b in arrays[i+1:])
    assert not np.shares_memory(results[0].node_ids,mesh.node_ids)


def test_amg_batch_reuses_one_hierarchy_on_nonproportional_cases(monkeypatch):
    pyamg=pytest.importorskip('pyamg')
    from examples.tet4_mechanoelectric_looped_network import _lattice, _bundle
    p,c=_lattice(refinement=1)
    mesh=_bundle(p,c,'stiff_half')
    left=p[:,0]==p[:,0].min()
    right=p[:,0]==p[:,0].max()
    base=dict.fromkeys(map(int,mesh.node_ids[left]),('x','y','z'))
    tips=list(map(int,mesh.node_ids[right]))
    cases=[{}, {tips[-1]:(.002,0.,0.)}, {tips[0]:(0.,-.003,.001)},
           {next(iter(base)):(0.,0.,.01)}, {tips[-1]:(-.002,.003,.001)}]
    kwargs=dict(fixed_dofs_by_id=base,solver='amg-cg')
    separately=[tet4.solve_static_tet4(mesh,forces_by_id=forces,**kwargs) for forces in cases]
    counts=[]
    hierarchy=pyamg.smoothed_aggregation_solver
    def counted(*a,**k):
        counts.append(1)
        return hierarchy(*a,**k)
    monkeypatch.setattr(pyamg,'smoothed_aggregation_solver',counted)
    output=solve_static_tet4_load_cases(mesh,force_cases=cases,**kwargs)
    assert len(counts)==1
    assert len(output)==len(cases)
    for out,want,forces in zip(output,separately,cases):
        np.testing.assert_array_equal(out.node_ids,want.node_ids)
        np.testing.assert_array_equal(out.fixed_mask,want.fixed_mask)
        np.testing.assert_allclose(out.displacement_m,want.displacement_m,rtol=2e-10,atol=2e-17)
        np.testing.assert_allclose(out.reaction_N,want.reaction_N,rtol=2e-10,atol=2e-13)
        np.testing.assert_allclose(out.reaction_N.sum(0),-np.sum(list(forces.values()),axis=0),atol=2e-11)
        np.testing.assert_allclose(out.strain_energy_J,want.strain_energy_J,rtol=1e-9)
    for field in ('node_ids','fixed_mask','displacement_m','reaction_N'):
        a,b=getattr(output[0],field),getattr(output[1],field)
        assert not a.flags.writeable and not b.flags.writeable and not np.shares_memory(a,b)


def test_amg_batch_validates_every_case_before_installing_hierarchy(monkeypatch):
    mesh, ids, one_held, transverse=face_joined_mesh()
    def forbidden(*a,**k):
        pytest.fail('should reject late invalid case before preparing AMG')
    monkeypatch.setattr(tet4,'_assemble_amg_system',forbidden)
    with pytest.raises(ValueError,match='foreign'):
        solve_static_tet4_load_cases(mesh,force_cases=[transverse,{0:(0.,1.,0.)}],
                                     fixed_dofs_by_id=one_held,solver='amg-cg')
    for value in ('auto',None,True):
        with pytest.raises(ValueError,match='banded or amg-cg'):
            solve_static_tet4_load_cases(mesh,force_cases=[{}],
                                         fixed_dofs_by_id=one_held,solver=value)


def test_amg_batch_no_free_cases_and_underrestrained_zero_load():
    pytest.importorskip('pyamg')
    mesh,ids,one_held,transverse=face_joined_mesh()
    with pytest.raises(ValueError,match='restraints do not suppress six rigid modes'):
        solve_static_tet4_load_cases(mesh,force_cases=[{},transverse],
                                     fixed_dofs_by_id=one_held,solver='amg-cg')
    held=dict.fromkeys(map(int,ids),tuple('xyz'))
    actual=solve_static_tet4_load_cases(mesh,force_cases=[{},transverse],
                                       fixed_dofs_by_id=held,solver='amg-cg')
    for got,forces in zip(actual,({},transverse)):
        expected=tet4.solve_static_tet4(mesh,forces_by_id=forces,fixed_dofs_by_id=held,
                                       solver='amg-cg')
        assert_result(got,expected)


@pytest.mark.parametrize('solver', ['banded', 'amg-cg'])
def test_cell_fields_match_individual_cases_and_own_arrays(solver):
    if solver == 'amg-cg':
        pytest.importorskip('pyamg')
    from fibernet.examples.tet4_mechanoelectric_looped_network import _bundle, _lattice

    points, cells = _lattice()
    mesh = _bundle(points, cells, 'stiff_half')
    left = points[:, 0] == points[:, 0].min()
    right = points[:, 0] == points[:, 0].max()
    fixed = dict.fromkeys(map(int, mesh.node_ids[left]), tuple('xyz'))
    targets = list(map(int, mesh.node_ids[right]))
    total_forces = (np.zeros(3), np.array([.25, 0., 0.]), np.array([0., -.08, .12]))
    cases = [dict.fromkeys(targets, f / len(targets)) for f in total_forces]
    options = dict(fixed_dofs_by_id=fixed, solver=solver, return_cell_fields=True)
    got = solve_static_tet4_load_cases(mesh, force_cases=cases, **options)
    for result, load, force in zip(got, cases, total_forces):
        expected = tet4.solve_static_tet4(mesh, forces_by_id=load, **options)
        np.testing.assert_allclose(result.reaction_N.sum(axis=0), -force, atol=2e-10)
        np.testing.assert_allclose(result.displacement_m, expected.displacement_m,
                                   rtol=1e-10, atol=2e-17)
        np.testing.assert_allclose(result.strain_energy_J, expected.strain_energy_J, rtol=1e-9)
        fields = result.cell_fields
        assert fields is not None
        for key in ('cell_ids', 'material_ids', 'volume_m3'):
            np.testing.assert_array_equal(getattr(fields, key), getattr(expected.cell_fields, key))
        np.testing.assert_allclose(fields.strain, expected.cell_fields.strain,
                                   rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(fields.stress_Pa, expected.cell_fields.stress_Pa,
                                   rtol=1e-8, atol=1e-3)
        np.testing.assert_array_equal(fields.cell_ids, mesh.cell_ids)
        np.testing.assert_array_equal(fields.material_ids, mesh.material_ids)
        assert not np.shares_memory(fields.cell_ids, mesh.cell_ids)
        assert not np.shares_memory(fields.material_ids, mesh.material_ids)
    assert np.count_nonzero(got[0].cell_fields.strain) == 0
    assert np.any(got[1].cell_fields.strain != got[2].cell_fields.strain)
    for key in ('cell_ids', 'material_ids', 'strain', 'stress_Pa', 'volume_m3'):
        arrays = [getattr(r.cell_fields, key) for r in got]
        assert all(not a.flags.writeable for a in arrays)
        assert not any(np.shares_memory(a, b) for i, a in enumerate(arrays) for b in arrays[i+1:])


def test_batch_field_flag_and_aggregate_limit_fail_before_assembly(monkeypatch):
    from types import SimpleNamespace

    mesh, _, fixed = build(0)

    def forbidden(*args, **kwargs):
        pytest.fail('field limit should fail before assembly')

    for value in (None, 1, 'true', np.bool_(True)):
        with pytest.raises(TypeError, match='return_cell_fields must be a bool'):
            solve_static_tet4_load_cases(mesh, force_cases=[{}],
                                         fixed_dofs_by_id=fixed, return_cell_fields=value)
    monkeypatch.setattr(tet4, '_owned_amg_mesh',
                        lambda _: (SimpleNamespace(cell_ids=range(200000)), None))
    monkeypatch.setattr(tet4, '_assemble_amg_system', forbidden)
    with pytest.raises(ValueError, match='600,000 combined cell results'):
        solve_static_tet4_load_cases(mesh, force_cases=[{}] * 4, solver='amg-cg',
                                     fixed_dofs_by_id=fixed, return_cell_fields=True)


def test_multicase_field_recovery_visits_each_geometry_once(monkeypatch):
    from fibernet.examples.tet4_mechanoelectric_looped_network import _bundle, _lattice

    points, cells = _lattice()
    mesh = _bundle(points, cells, 'stiff_half')
    left = points[:, 0] == points[:, 0].min()
    right = points[:, 0] == points[:, 0].max()
    held = dict.fromkeys(map(int, mesh.node_ids[left]), ('x', 'y', 'z'))
    ids = list(map(int, mesh.node_ids[right]))
    cases = [{}, dict.fromkeys(ids, (.01, .002, 0.)), dict.fromkeys(ids, (0., -.003, .004))]
    expected = [tet4.solve_static_tet4(mesh, forces_by_id=case,
                                        fixed_dofs_by_id=held, return_cell_fields=True)
                for case in cases]
    iterations = []
    original = tet4._element_kinematics

    def traced(mesh):
        iterations.append(0)
        for item in original(mesh):
            iterations[-1] += 1
            yield item

    monkeypatch.setattr(tet4, '_element_kinematics', traced)
    results = solve_static_tet4_load_cases(mesh, force_cases=cases,
                                          fixed_dofs_by_id=held, return_cell_fields=True)
    assert iterations == [len(cells), len(cells)]  # one assembly plus one field sweep
    for result, old in zip(results, expected):
        for key in ('cell_ids', 'material_ids', 'volume_m3', 'strain', 'stress_Pa'):
            np.testing.assert_array_equal(getattr(result.cell_fields, key),
                                          getattr(old.cell_fields, key))


def test_shared_recovery_keeps_exact_shear_normal_floor():
    from dataclasses import replace
    from types import SimpleNamespace

    physical, _, _, _ = face_joined_mesh()
    mesh = tet4._validate_static_mesh(replace(physical, points=1000. * physical.points))
    tiny = np.finfo(np.float64).tiny
    a, b = np.zeros_like(mesh.points), np.zeros_like(mesh.points)
    # u_x = a*y on an exactly unit mesh: engineering gamma_xy = a.
    b[:, 0] = 2. * tiny * mesh.points[:, 1]
    wrapped = [SimpleNamespace(displacement_m=u) for u in (a, b)]
    fields = tet4._recover_load_case_fields(mesh, wrapped)
    np.testing.assert_array_equal(fields[0].strain, 0.)
    np.testing.assert_array_equal(fields[1].strain[:, 0, 1], tiny)
    np.testing.assert_array_equal(fields[1].strain, tet4._recover_cell_fields(mesh, b).strain)
    b[:, 0] = tiny * mesh.points[:, 1]
    for recover in (lambda: tet4._recover_cell_fields(mesh, b),
                    lambda: tet4._recover_load_case_fields(mesh, wrapped)):
        with pytest.raises(ValueError, match='nonzero Tet4 cell strain outside'):
            recover()


@pytest.mark.parametrize("scale", [1., np.ldexp(1., -975)])
def test_shared_recovery_is_bitwise_equal_for_identical_displacements(scale, monkeypatch):
    from types import SimpleNamespace

    physical, _, _, _ = face_joined_mesh()
    mesh = tet4._validate_static_mesh(physical)
    position = mesh.points
    first = position @ np.array([[.25, -.125, .0625], [.5, .25, -.125], [.0625, .125, .25]])
    cases = [first, -first * scale, np.zeros_like(first)]
    expected = tuple(tet4._recover_cell_fields(mesh, u) for u in cases)
    scalar_calls = []
    original = tet4._engineering_strain

    def scalar_recovery(b, u):
        scalar_calls.append(1)
        return original(b, u)

    monkeypatch.setattr(tet4, "_engineering_strain", scalar_recovery)
    actual = tet4._recover_load_case_fields(
        mesh, tuple(SimpleNamespace(displacement_m=u) for u in cases)
    )
    assert bool(scalar_calls) == (scale != 1.)
    for a, b in zip(actual, expected):
        for field in ("strain", "stress_Pa", "volume_m3"):
            assert getattr(a, field).tobytes() == getattr(b, field).tobytes()
