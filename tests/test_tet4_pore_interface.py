from dataclasses import replace
from typing import Mapping, Optional, get_type_hints

import numpy as np
import pytest

from fibernet.examples.tet4_periodic_pore import _scaffold_voxels, _voxel_bundle, bundle
from fibernet.sim import tet4_pore_interface as transfer


def fixtures():
    return _voxel_bundle(_scaffold_voxels(), elastic_modulus=2.e9), bundle()


@pytest.mark.parametrize("first_id", [None, 2**53 + 1, 2**63])
def test_prepared_wall_reuses_one_factor_and_returns_detached_geometry(monkeypatch, first_id):
    solid, pore = fixtures()
    if first_id is not None:
        tags = np.arange(len(solid.points), dtype=np.uint64) + np.uint64(first_id)
        solid = replace(solid, node_ids=tags)
    calls = []
    sparse_lu = transfer.splu

    def counted(system):
        calls.append(system.shape)
        return sparse_lu(system)

    monkeypatch.setattr(transfer, 'splu', counted)
    wall = transfer.prepare_conforming_pore_wall(solid, pore)
    u = solid.points * np.array([2e-6, -1e-6, -1e-6])
    p = wall.deform(u, node_ids=solid.node_ids)
    order = np.arange(len(u))[::-1]
    q = wall.deform(-u[order], node_ids=solid.node_ids[order])
    assert len(calls) == 1
    np.testing.assert_allclose(p.points + q.points, 2*pore.points, atol=4e-15, rtol=0)

    surface = np.unique(transfer._faces(solid.tetrahedra))
    locator = {tuple(row): i for i, row in enumerate(pore.points)}
    closest = [locator[tuple(solid.points[j])] for j in surface]
    np.testing.assert_array_equal(p.points[closest], pore.points[closest]+u[surface]*1e3)
    outside = np.any((pore.points == pore.points.min(axis=0)) |
                     (pore.points == pore.points.max(axis=0)), axis=1)
    np.testing.assert_array_equal(p.points[outside], pore.points[outside])
    assert np.count_nonzero(np.linalg.norm(p.points-pore.points, axis=1)) > len(surface)

    p.points[:] = -1
    p.node_ids[:] = 1
    p.materials[1]['young_modulus_pa'] = 1
    z = wall.deform(np.zeros_like(u), node_ids=solid.node_ids)
    np.testing.assert_array_equal(z.points, pore.points)
    np.testing.assert_array_equal(z.node_ids, pore.node_ids)
    assert z.materials == pore.materials
    assert len(calls) == 1


def test_prepared_wall_uses_declared_mesh_units_and_exact_node_identity():
    solid, pore = fixtures()
    tags = np.arange(len(solid.node_ids), dtype=np.uint64)+np.uint64(2**63+123)
    solid = replace(solid, node_ids=tags)
    motion_m = solid.points * np.array([1e-7, -2e-7, 1e-7])
    w_mm = transfer.prepare_conforming_pore_wall(solid, pore)
    y_millimeter = w_mm.deform(motion_m, node_ids=tags)
    w_m = transfer.prepare_conforming_pore_wall(
        replace(solid, points=solid.points*1e-3, length_unit='m'),
        replace(pore, points=pore.points*1e-3, length_unit='m'),
    )
    y_meter = w_m.deform(motion_m, node_ids=tags)
    np.testing.assert_allclose(y_millimeter.points*1e-3, y_meter.points, atol=2e-18, rtol=0)
    wrong = tags.copy()
    wrong[-1] += np.uint64(1)
    with pytest.raises(ValueError, match='node IDs must match'):
        w_mm.deform(motion_m, node_ids=wrong)
    with pytest.raises(ValueError, match='unique'):
        w_mm.deform(motion_m, node_ids=np.repeat(tags[0], len(tags)))


def test_prepared_wall_fails_on_nonconforming_or_unusable_geometry():
    solid, pore = fixtures()
    with pytest.raises(ValueError, match='same length unit'):
        transfer.prepare_conforming_pore_wall(solid, replace(pore, length_unit='m'))
    with pytest.raises(ValueError, match='no matching pore point'):
        transfer.prepare_conforming_pore_wall(replace(solid, points=solid.points+.013), pore)
    with pytest.raises(ValueError, match='distinct coordinates'):
        transfer.prepare_conforming_pore_wall(solid, replace(
            pore, points=np.vstack((pore.points, pore.points[0])),
            node_ids=np.r_[pore.node_ids, pore.node_ids.max()+1],
        ))
    wall = transfer.prepare_conforming_pore_wall(solid, pore)
    with pytest.raises(ValueError, match='finite'):
        wall.deform(np.full_like(solid.points, np.nan), node_ids=solid.node_ids)
    with pytest.raises(ValueError, match='reverses a cell|collapsed'):
        wall.deform(np.ones_like(solid.points)*.1, node_ids=solid.node_ids)


def test_prepared_wall_is_independent_of_bundle_row_order_and_later_edits():
    solid, pore = fixtures()
    rng = np.random.default_rng(62)

    def permute(b, ids_offset=0):
        order = rng.permutation(len(b.points))
        take = np.argsort(order)
        cells = rng.permutation(len(b.tetrahedra))
        return replace(b, points=b.points[order], node_ids=b.node_ids[order]+ids_offset,
                       tetrahedra=take[b.tetrahedra[cells]], cell_ids=b.cell_ids[cells],
                       material_ids=b.material_ids[cells])

    s = permute(solid, ids_offset=1_000_000)
    p = permute(pore)
    values = s.points * np.array([3e-7,-2e-7,1e-7])
    plan = transfer.prepare_conforming_pore_wall(s, p)
    first = plan.deform(values, node_ids=s.node_ids)
    ids = s.node_ids.copy()
    ref_points = first.points.copy()
    s.points[:, :] += 20.
    p.points[:, :] += 10.
    np.testing.assert_array_equal(plan.deform(values, node_ids=ids).points, ref_points)

    simple = transfer.prepare_conforming_pore_wall(solid, pore).deform(
        solid.points * np.array([3e-7,-2e-7,1e-7]), node_ids=solid.node_ids
    )
    indexing = {int(key): i for i,key in enumerate(first.node_ids)}
    np.testing.assert_allclose(first.points[[indexing[i] for i in simple.node_ids]],
                               simple.points, atol=2e-15, rtol=0)


@pytest.mark.parametrize('side', ['solid', 'pore'])
def test_prepared_wall_rejects_duplicate_unordered_tetrahedra(side):
    solid, pore = fixtures()

    def duplicate(mesh):
        return replace(mesh, tetrahedra=np.vstack([mesh.tetrahedra, mesh.tetrahedra[0, ::-1]]),
                       cell_ids=np.r_[mesh.cell_ids, mesh.cell_ids.max()+1],
                       material_ids=np.r_[mesh.material_ids, mesh.material_ids[0]])

    a, b = (duplicate(solid), pore) if side == 'solid' else (solid, duplicate(pore))
    with pytest.raises(ValueError, match='duplicate tetrahedra'):
        transfer.prepare_conforming_pore_wall(a, b)


def test_iterative_wall_matches_direct_with_high_ids_and_no_sparse_lu(monkeypatch):
    solid, pore = fixtures()
    solid = replace(solid, node_ids=np.arange(len(solid.points), dtype=np.uint64)
                    + np.uint64(2**63 + 123))
    u = solid.points * np.array([2e-6, -1e-6, 0.])
    direct = transfer.prepare_conforming_pore_wall(solid, pore)
    def no_factor(*args, **kwargs):
        pytest.fail("iterative wall preparation must not build sparse LU")
    monkeypatch.setattr(transfer, 'splu', no_factor)
    cg = transfer.prepare_conforming_pore_wall(solid, pore, solver="cg")
    order = np.arange(len(u))[::-1]
    for value in (u, -u, np.zeros_like(u)):
        expected = direct.deform(value, node_ids=solid.node_ids)
        actual = cg.deform(value[order], node_ids=solid.node_ids[order])
        np.testing.assert_allclose(actual.points, expected.points, rtol=0, atol=2e-14)
        np.testing.assert_array_equal(actual.node_ids, pore.node_ids)
        np.testing.assert_array_equal(actual.tetrahedra, pore.tetrahedra)
    assert np.array_equal(cg.deform(np.zeros_like(u), node_ids=solid.node_ids).points, pore.points)


def test_iterative_wall_checks_options_and_admission_without_solving():
    solid, pore = fixtures()
    with pytest.raises(ValueError, match="solver must be direct or cg"):
        transfer.prepare_conforming_pore_wall(solid, pore, solver=True)
    with pytest.raises(ValueError, match="iterative pore wall point/cell admission limit"):
        transfer.prepare_conforming_pore_wall(
            solid, replace(pore, tetrahedra=np.zeros((126001, 4), dtype=int)), solver="cg")
    with pytest.raises(ValueError, match="iterative pore wall point/cell admission limit"):
        transfer.prepare_conforming_pore_wall(
            solid, replace(pore, points=np.zeros((26001, 3))), solver="cg")


def test_iterative_wall_fails_without_returning_geometry_on_nonconvergence(monkeypatch):
    solid, pore = fixtures()
    plan = transfer.prepare_conforming_pore_wall(solid, pore, solver="cg")
    monkeypatch.setattr(transfer, 'cg', lambda A, b, **kw: (b, kw['maxiter']))
    with pytest.raises(ValueError, match="iterative harmonic pore interior motion did not close"):
        plan.deform(solid.points * np.array([2e-6, 0., 0.]), node_ids=solid.node_ids)


def test_iterative_wall_admits_more_solid_interior_without_changing_transfer():
    solid, pore = fixtures()
    expected = transfer.prepare_conforming_pore_wall(solid, pore, solver="cg")
    x, cells = solid.points.copy(), solid.tetrahedra.copy()
    face_columns = np.array([[0,1,2], [0,1,3], [0,2,3], [1,2,3]])
    # Interior-only splits leave the exact triangulated wall unchanged.
    while len(x) <= 1800:
        centroids = x[cells].mean(axis=1)
        centers = np.arange(len(x), len(x)+len(cells))
        x = np.vstack([x, centroids])
        faces = cells[:, face_columns]
        cells = np.concatenate([faces, np.broadcast_to(centers[:, None, None],
                                                         (len(centers), 4, 1))], axis=2).reshape(-1, 4)
    assert 1800 < len(x) <= 4096 and len(cells) <= 16000
    ids = np.arange(len(x), dtype=np.uint64) + np.uint64(2**63)
    refined = replace(solid, points=x, tetrahedra=cells, node_ids=ids,
                      cell_ids=np.arange(len(cells)), material_ids=np.ones(len(cells), dtype=int))
    with pytest.raises(ValueError, match="solid point/cell admission"):
        transfer.prepare_conforming_pore_wall(refined, pore)
    actual = transfer.prepare_conforming_pore_wall(refined, pore, solver="cg")
    order = np.arange(len(x))[::-1]
    u = x * np.array([2e-6, -1e-6, 1e-6])
    result = actual.deform(u[order], node_ids=ids[order])
    target = expected.deform(u[:len(solid.points)], node_ids=solid.node_ids)
    np.testing.assert_array_equal(result.points, target.points)
    np.testing.assert_array_equal(result.node_ids, pore.node_ids)
    np.testing.assert_array_equal(result.tetrahedra, pore.tetrahedra)


@pytest.mark.parametrize('oversize', ['vertices', 'cells'])
def test_iterative_wall_rejects_beyond_solid_budget_before_validation(monkeypatch, oversize):
    solid, pore = fixtures()
    if oversize == "vertices":
        solid = replace(solid, points=np.zeros((6601, 3)))
    else:
        solid = replace(solid, tetrahedra=np.zeros((26001, 4), dtype=int))
    monkeypatch.setattr(transfer, "_mesh",
                        lambda *_: pytest.fail("oversize solid must reject without geometry validation"))
    with pytest.raises(ValueError, match="solid point/cell admission"):
        transfer.prepare_conforming_pore_wall(solid, pore, solver="cg")


def test_reuse_prepared_interface_for_nonuniform_material_changes():
    from fibernet.examples.tet4_solid_to_pore_flow import _mechanics

    plain, fluid = fixtures()
    plain = replace(plain, materials={1: {"young_modulus_pa": 1e9, "poisson_ratio": .3}})
    center_x = plain.points[plain.tetrahedra, 0].mean(axis=1)
    material_ids = np.where(center_x >= np.median(center_x), 2, 1)
    assert set(material_ids) == {1, 2}
    mixed = replace(plain, material_ids=material_ids,
                    materials={1: {"young_modulus_pa": 1e9, "poisson_ratio": .3},
                               2: {"young_modulus_pa": 4e9, "poisson_ratio": .3}})
    wall = transfer.prepare_conforming_pore_wall(plain, fluid, solver="cg")
    x = plain.points[:, 0]
    left = plain.node_ids[x == x.min()]
    right = plain.node_ids[x == x.max()]
    fixed = {int(i): ("x", "y", "z") for i in left}
    fixed.update({int(i): ("y", "z") for i in right})
    result = []
    target = .6
    for solid in (plain, mixed):
        _, scale = _mechanics(solid, 2e-6)
        stroke = 2e-6 * target / scale
        imposed = {int(i): {"x": stroke} for i in right}
        mechanics, loaded = wall.solve_static_and_deform(
            solid, forces_by_id={}, fixed_dofs_by_id=fixed,
            prescribed_displacements_m_by_id=imposed,
        )
        control, reaction = _mechanics(solid, stroke)
        np.testing.assert_allclose(reaction, target, rtol=2e-10)
        np.testing.assert_array_equal(mechanics.displacement_m, control.displacement_m)
        np.testing.assert_array_equal(loaded.points, wall.deform(
            control.displacement_m, node_ids=control.node_ids).points)
        assert mechanics.relative_energy_work_error < 1e-9
        result.append((stroke, loaded))
    assert result[1][0] < result[0][0]
    shift = float(np.max(np.linalg.norm(result[1][1].points - result[0][1].points, axis=1)))
    assert shift > 2e-4  # mm: ensure this checks two physically different wall movements


def test_checked_static_wall_accepts_reordered_reference():
    solid, pore = fixtures()
    wall = transfer.prepare_conforming_pore_wall(solid, pore)
    x = solid.points[:, 0]
    left = solid.node_ids[x == x.min()]
    right = solid.node_ids[x == x.max()]
    fixed = {int(i): ("x", "y", "z") for i in left}
    fixed.update({int(i): ("y", "z") for i in right})
    controls = dict(forces_by_id={}, fixed_dofs_by_id=fixed,
                    prescribed_displacements_m_by_id={int(i): {"x": 1e-6} for i in right})
    a, first = wall.solve_static_and_deform(solid, **controls)
    node_order = np.arange(len(solid.points))[::-1]
    cell_order = np.arange(len(solid.cell_ids))[::-1]
    reordered = replace(
        solid, points=solid.points[node_order], node_ids=solid.node_ids[node_order],
        tetrahedra=np.argsort(node_order)[solid.tetrahedra[cell_order]],
        cell_ids=solid.cell_ids[cell_order], material_ids=solid.material_ids[cell_order],
    )
    b, second = wall.solve_static_and_deform(reordered, **controls)
    np.testing.assert_allclose(b.displacement_m[::-1], a.displacement_m, rtol=1e-10, atol=1e-18)
    np.testing.assert_allclose(second.points, first.points, rtol=0, atol=1e-13)


def test_checked_static_wall_rejects_wrong_reference_before_mechanics(monkeypatch):
    solid, pore = fixtures()
    wall = transfer.prepare_conforming_pore_wall(solid, pore)
    case = dict(forces_by_id={}, fixed_dofs_by_id={})

    def unexpected(*args, **kwargs):
        pytest.fail("mechanics must not run for a different reference")

    monkeypatch.setattr(transfer.tet4, "solve_static_tet4", unexpected)
    for wrong in (replace(solid, points=solid.points * [1., 1.01, 1.]),
                  replace(solid, cell_ids=np.roll(solid.cell_ids, 1)),
                  replace(solid, length_unit="m"),
                  replace(solid, points=np.tile(solid.points, (1000, 1)))):
        with pytest.raises(ValueError, match="must match the prepared wall"):
            wall.solve_static_and_deform(wrong, **case)


def test_checked_static_wall_annotations_resolve():
    hints = get_type_hints(transfer.PoreWallMotion.solve_static_and_deform)
    assert hints["prescribed_displacements_m_by_id"] == Optional[Mapping]


def test_explicit_wall_budget_preserves_default_contract(monkeypatch):
    solid, pore = fixtures()
    planned=transfer.prepare_conforming_pore_wall(solid,pore,solver='cg',workspace_limit_bytes=512*1024**2)
    default=transfer.prepare_conforming_pore_wall(solid,pore,solver='cg')
    u=solid.points*np.array([1e-6,0.,0.])
    np.testing.assert_array_equal(planned.deform(u,node_ids=solid.node_ids).points,
                                  default.deform(u,node_ids=solid.node_ids).points)
    with pytest.raises(ValueError,match='workspace_limit_bytes'):
        transfer.prepare_conforming_pore_wall(solid,pore,workspace_limit_bytes=512*1024**2)
    large=replace(pore,tetrahedra=np.zeros((138000,4),dtype=int))
    monkeypatch.setattr(transfer,'_mesh',lambda *_:pytest.fail('budget must reject before mesh validation'))
    with pytest.raises(ValueError,match='workspace estimate'):
        transfer.prepare_conforming_pore_wall(solid,large,solver='cg',workspace_limit_bytes=128*1024**2)
    with pytest.raises(ValueError,match='point/cell admission'):
        transfer.prepare_conforming_pore_wall(solid,large,solver='cg')


def test_stationary_fluid_wall_load_exact_ids_and_pressure_datum():
    pytest.importorskip('skfem')
    solid, pore = fixtures()
    solid = replace(solid, node_ids=np.arange(len(solid.points), dtype=np.uint64)+np.uint64(2**63+123))
    wall = transfer.prepare_conforming_pore_wall(solid, pore)
    kw = dict(pressure_gradient_Pa_per_m=5000., viscosity_Pa_s=1., mean_pressure_Pa=4000.)
    a = wall.solve_fluid_load(pore, **kw)
    b = wall.solve_fluid_load(pore, **{**kw, 'mean_pressure_Pa': 8000.})
    assert isinstance(a, transfer.PoreWallLoadResult)
    np.testing.assert_array_equal(a.solid_node_ids, solid.node_ids)
    assert not a.forces_N.flags.writeable and not a.solid_node_ids.flags.writeable
    np.testing.assert_allclose(a.forces_N.sum(0), a.total_force_N, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(a.total_force_N, b.total_force_N, rtol=1e-8, atol=1e-12)
    # Independent oriented input-tetrahedron surface integral. Pressure
    # increment acts inward on solid: -dp * area_normal / 3 per P1 vertex.
    from itertools import combinations
    faces = {}
    for cell in solid.tetrahedra:
        for face in combinations(map(int, cell), 3):
            key = tuple(sorted(face))
            opposite = next(int(i) for i in cell if i not in face)
            faces.setdefault(key, []).append(opposite)
    points_m = solid.points * 1e-3
    expected = np.zeros_like(points_m)
    for face, opposite in faces.items():
        if len(opposite) == 2:
            continue
        assert len(opposite) == 1
        i, j, k = face
        area_normal = .5 * np.cross(points_m[j]-points_m[i], points_m[k]-points_m[i])
        if area_normal @ (points_m[opposite[0]]-points_m[i]) > 0:
            area_normal = -area_normal
        expected[list(face)] -= 4000. * area_normal / 3.
    np.testing.assert_allclose(b.forces_N-a.forces_N, expected, rtol=1e-10, atol=1e-17)
    c = wall.solve_fluid_load(pore, **{**kw, 'viscosity_Pa_s': 3.})
    np.testing.assert_allclose(c.forces_N, a.forces_N, rtol=1e-10, atol=1e-17)
    assert c.flow.axial_flow_m3_s/a.flow.axial_flow_m3_s == pytest.approx(1/3, rel=1e-10)
    assert a.global_force_relative<1e-8 and a.virtual_work_relative<1e-10
    assert a.off_wall_roundoff_relative<1e-12
    with pytest.raises(ValueError, match='outer box'):
        wall.solve_fluid_load(replace(pore, points=pore.points+1e-6), **kw)
    altered=pore.material_ids.copy(); altered[0]+=1
    with pytest.raises(ValueError, match='topology mismatch'):
        wall.solve_fluid_load(replace(pore, material_ids=altered), **kw)
    with pytest.raises(ValueError, match='vertex rows'):
        wall.solve_fluid_load(replace(pore, points=pore.points[:-1]), **kw)
    with pytest.raises(ValueError):
        wall.solve_fluid_load(pore, **{**kw, 'mean_pressure_Pa': float('nan')})

def test_signed_stationary_wall_traction_gauge_and_work():
    pytest.importorskip('skfem')
    solid,pore=fixtures()
    wall=transfer.prepare_conforming_pore_wall(solid,pore)
    def run(g,p):
        return wall.solve_fluid_load(pore,pressure_gradient_Pa_per_m=g,viscosity_Pa_s=1.,mean_pressure_Pa=p)
    f=run(5000.,0.);r=run(-5000.,0.)
    np.testing.assert_allclose(f.forces_N,-r.forces_N,rtol=1e-10,atol=1e-17)
    np.testing.assert_allclose(f.total_force_N,-r.total_force_N,rtol=1e-10,atol=1e-17)
    assert r.flow.axial_flow_m3_s == pytest.approx(-f.flow.axial_flow_m3_s,rel=1e-10)
    assert r.flow.power_W == pytest.approx(f.flow.power_W,rel=1e-10)
    assert r.global_force_relative<1e-8 and r.virtual_work_relative<1e-10
    a,b=run(5000.,4000.),run(-5000.,4000.)
    # Hydrostatic field is independent of signed driver; pressure increments
    # retain the same physical force even when the flow reverses.
    np.testing.assert_allclose(a.forces_N-f.forces_N,b.forces_N-r.forces_N,rtol=1e-10,atol=1e-17)
    assert r.mean_pressure_Pa==0.
    with pytest.raises(ValueError,match="nonzero"):
        run(0.,0.)

def test_ambient_pressure_and_small_driving_force_separate_ledgers():
    pytest.importorskip('skfem')
    solid,pore=fixtures();wall=transfer.prepare_conforming_pore_wall(solid,pore)
    def run(g,p):
        return wall.solve_fluid_load(pore,pressure_gradient_Pa_per_m=g,
                                     viscosity_Pa_s=1.,mean_pressure_Pa=p)
    q0=run(1.,0.);q=run(1.,101325.);qr=run(-1.,101325.)
    np.testing.assert_allclose(q.total_force_N,q0.total_force_N,rtol=5e-7,atol=1e-17)
    np.testing.assert_allclose(qr.total_force_N,-q0.total_force_N,rtol=5e-7,atol=1e-17)
    np.testing.assert_allclose(q.forces_N-qr.forces_N,2*q0.forces_N,rtol=5e-7,atol=1e-17)
    assert q.virtual_work_relative<1e-10 and qr.virtual_work_relative<1e-10
    assert np.linalg.norm(q.forces_N)>1e6*np.linalg.norm(q0.forces_N)
    np.testing.assert_array_equal(q.driven_forces_N,q0.forces_N)
    np.testing.assert_array_equal(qr.driven_forces_N,-q0.forces_N)
    np.testing.assert_array_equal(q.mean_pressure_forces_N,qr.mean_pressure_forces_N)
    np.testing.assert_array_equal(q.forces_N,q.driven_forces_N+q.mean_pressure_forces_N)
    assert not q.driven_forces_N.flags.writeable and not q.mean_pressure_forces_N.flags.writeable
    with pytest.raises(ValueError,match="net-force resolution"):
        run(5000.,1e12)


def test_nonzero_pressure_underflow_is_not_reported_as_zero():
    pytest.importorskip('skfem')
    solid,pore=fixtures();wall=transfer.prepare_conforming_pore_wall(solid,pore)
    with pytest.raises(ValueError,match="binary64 range"):
        wall.solve_fluid_load(pore,pressure_gradient_Pa_per_m=5000.,
                             viscosity_Pa_s=1.,mean_pressure_Pa=1e-320)
