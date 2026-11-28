"""Independent finite-scale reference for the DC attribution."""
from dataclasses import replace
from itertools import permutations, product
from math import log

import numpy as np
import pytest

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4_resistance_attribution import compare_tet4_resistance


def _bar(first_id=2**63):
    vertices = list(product(range(2), repeat=3))
    rows = {v:i for i,v in enumerate(vertices)}
    axes = np.eye(3, dtype=int)
    cells = [[rows[tuple(v)] for v in np.vstack((np.zeros(3, int), axes[list(p)].cumsum(0)))]
             for p in permutations(range(3))]
    points = np.array(vertices) * [.003, .0005, .0004]
    ids = np.arange(len(points), dtype=np.uint64) + np.uint64(first_id)
    mesh = Tet4Bundle(points, np.array(cells), ids, np.arange(len(cells)), np.full(len(cells), 7),
                      {7:{"young_modulus_pa":1e9, "poisson_ratio":.28}}, "m")
    return mesh, {int(i): .75 if p[0] else -.25 for i, p in zip(ids, points)}


@pytest.mark.parametrize("solver", ["banded", "cg"])
@pytest.mark.parametrize("first_id", [2**53 + 1, 2**63])
def test_affine_bar_exact_resistance_with_reordered_large_ids(solver, first_id):
    mesh, electrodes = _bar(first_id)
    strain = .01
    motion = mesh.points * [strain, -.28 * strain, -.28 * strain]
    a = compare_tet4_resistance(replace(mesh, points=1000*mesh.points, length_unit="mm"),
                                motion[::-1], node_ids=mesh.node_ids[::-1],
                                reference_conductivity_S_per_m_by_material={7:1.6},
                                changed_conductivity_S_per_m_by_material={7:1.6/.965},
                                electrode_voltage_V_by_id=electrodes, solver=solver)
    g = (1.+strain)/(1.-.28*strain)**2
    np.testing.assert_allclose([a.reference_ohm,a.shape_only_ohm,a.material_only_ohm,a.combined_ohm],
                               9375.*np.array([1.,g,.965,g*.965]), rtol=8e-14)
    assert a.shape_log_ratio == pytest.approx(log(g))
    assert a.material_log_ratio == pytest.approx(log(.965))
    assert a.interaction_log_ratio == pytest.approx(0., abs=1e-14)
    assert a.combined_log_ratio == pytest.approx(log(g*.965))


def test_inverted_cell_is_not_reoriented_and_solved():
    mesh, electrodes = _bar()
    motion = mesh.points * [-2.,0.,0.]
    with pytest.raises(ValueError, match="reverses"):
        compare_tet4_resistance(mesh, motion, node_ids=mesh.node_ids,
                                reference_conductivity_S_per_m_by_material={7:1.},
                                changed_conductivity_S_per_m_by_material={7:2.},
                                electrode_voltage_V_by_id=electrodes)


def test_identical_states_reuse_dc_and_give_exact_zeros(monkeypatch):
    from fibernet.sim import tet4_resistance_attribution as module
    orig = module.solve_dc_tet4
    calls = []

    def recording(*args, **kwargs):
        calls.append(kwargs["conductivity_S_per_m_by_material"])
        return orig(*args, **kwargs)

    monkeypatch.setattr(module, "solve_dc_tet4", recording)
    mesh, electrodes = _bar()
    a = compare_tet4_resistance(mesh, np.zeros_like(mesh.points), node_ids=mesh.node_ids,
                                reference_conductivity_S_per_m_by_material={7:1.},
                                changed_conductivity_S_per_m_by_material={7:1.},
                                electrode_voltage_V_by_id=electrodes)
    assert len(calls) == 1
    assert a.reference_ohm == a.shape_only_ohm == a.material_only_ohm == a.combined_ohm
    assert a.shape_log_ratio == a.material_log_ratio == a.interaction_log_ratio == a.combined_log_ratio == 0.
    calls.clear()
    b = compare_tet4_resistance(mesh, np.zeros_like(mesh.points), node_ids=mesh.node_ids,
                                reference_conductivity_S_per_m_by_material={7:1.},
                                changed_conductivity_S_per_m_by_material={7:2.},
                                electrode_voltage_V_by_id=electrodes)
    assert len(calls) == 2
    assert b.reference_ohm == b.shape_only_ohm
    assert b.reference_ohm == pytest.approx(2. * b.combined_ohm, rel=1e-13)
    assert b.material_only_ohm == b.combined_ohm
    assert b.shape_log_ratio == b.interaction_log_ratio == 0.


@pytest.mark.parametrize("case,match", [
    ("ids", "IDs must match"),
    ("voltage", "exactly two"),
    ("conductivity", "invalid changed conductivity"),
    ("shape", "displacement_m"),
])
def test_rejects_bad_input_before_solves(case, match, monkeypatch):
    from fibernet.sim import tet4_resistance_attribution as module
    monkeypatch.setattr(module, "solve_dc_tet4", lambda *a, **k: pytest.fail("invalid data sent to solver"))
    mesh, electrodes = _bar()
    ids = mesh.node_ids
    u = np.zeros_like(mesh.points)
    sigma = {7:2.}
    if case == "ids":
        ids = ids + np.uint64(1)
    elif case == "voltage":
        electrodes[int(ids[0])] = .5
    elif case == "conductivity":
        sigma = {7:0.}
    elif case == "shape":
        u = u[:-1]
    with pytest.raises(ValueError, match=match):
        compare_tet4_resistance(mesh, u, node_ids=ids,
                                reference_conductivity_S_per_m_by_material={7:1.},
                                changed_conductivity_S_per_m_by_material=sigma,
                                electrode_voltage_V_by_id=electrodes)


def test_two_materials_on_fused_three_path_network():
    from fibernet.examples.tet4_mechanoelectric_looped_network import _bundle, _fixture, _lattice
    from fibernet.sim.tet4 import solve_static_tet4
    from fibernet.sim.tet4_dc import solve_dc_tet4
    points, cells = _lattice()
    mesh = _bundle(points, cells, "stiff_half")
    _, grip, fixed, electrodes, _ = _fixture(mesh)
    mech = solve_static_tet4(mesh, forces_by_id={}, fixed_dofs_by_id=fixed,
                             prescribed_displacements_m_by_id={i:{"x":3.e-6} for i in grip})
    ref = {7:1., 19:.7}
    moved = {7:2., 19:.35}
    result = compare_tet4_resistance(mesh, mech.displacement_m, node_ids=mech.node_ids,
                                    reference_conductivity_S_per_m_by_material=ref,
                                    changed_conductivity_S_per_m_by_material=moved,
                                    electrode_voltage_V_by_id=electrodes, solver="cg")
    # Independent DC solutions evaluate voltage drop from Joule power, not the
    # terminal current used in the comparator. Terminal span is exactly 1 V.
    geom = replace(mesh, points=points+1000.*mech.displacement_m)
    expected = []
    for bundle, sig in ((mesh, ref), (geom, ref), (mesh, moved), (geom, moved)):
        current = solve_dc_tet4(bundle, conductivity_S_per_m_by_material=sig,
                               electrode_voltage_V_by_id=electrodes, solver="banded")
        expected.append(1./current.total_joule_power_W)
    np.testing.assert_allclose([result.reference_ohm,result.shape_only_ohm,result.material_only_ohm,
                                result.combined_ohm], expected, rtol=2.e-9)
    assert abs(result.interaction_log_ratio)>1.e-7
    assert result.combined_log_ratio == pytest.approx(
        result.shape_log_ratio+result.material_log_ratio+result.interaction_log_ratio)


@pytest.mark.parametrize("solver", ("banded", "cg"))
@pytest.mark.parametrize("length_unit,coordinate_factor", (("m", 1.), ("mm", 1e3)))
def test_geometric_sensitivity_affine_bar_exact_ids_and_dimensionless_parameter(
    solver, length_unit, coordinate_factor, monkeypatch,
):
    from fibernet.sim import tet4_resistance_attribution as api

    mesh, electrodes = _bar(2**64 - 8)
    points_m = mesh.points
    mesh = replace(mesh, points=points_m * coordinate_factor, length_unit=length_unit)
    u = points_m * [.1, -.03, -.02]
    order = np.array([2, 4, 6, 0, 5, 1, 7, 3])
    orig = api.solve_dc_tet4
    calls = []

    def counted(mesh, **kwargs):
        calls.append(mesh.points.copy())
        return orig(mesh, **kwargs)

    monkeypatch.setattr(api, "solve_dc_tet4", counted)
    shared = dict(node_ids=mesh.node_ids[order], conductivity_S_per_m_by_material={7: 1.6},
                  electrode_voltage_V_by_id=electrodes, solver=solver)
    for factor in (0., -1., 1., 2.):
        got = api.tet4_geometric_resistance_sensitivity(mesh, factor * u[order], **shared)
        assert isinstance(got, api.Tet4GeometricResistanceSensitivity)
        np.testing.assert_allclose(got.reference_ohm, 9375., rtol=8e-14)
        np.testing.assert_allclose(
            [got.current_aligned_log_derivative, got.transverse_log_derivative, got.log_derivative],
            factor * np.array([.1, .05, .15]), rtol=3e-13, atol=1e-15,
        )
    assert len(calls) == 4
    for points in calls:
        np.testing.assert_array_equal(points, mesh.points)


@pytest.mark.parametrize("case,match", [
    ("ids", "IDs must match"),
    ("duplicate", "unique|duplicate"),
    ("shape", "displacement_direction_m"),
    ("nonfinite", "finite"),
    ("zero_span", "exactly two"),
    ("extra_level", "exactly two"),
    ("conductivity", "invalid DC conductivity"),
    ("solver", "solver must"),
])
def test_geometric_sensitivity_rejects_invalid_reference_inputs(case, match, monkeypatch):
    from fibernet.sim import tet4_resistance_attribution as api

    mesh, electrodes = _bar()
    ids = mesh.node_ids.copy()
    u = np.zeros_like(mesh.points)
    sigma = {7: 2.}
    solver = "banded"
    if case == "ids":
        ids[0] -= np.uint64(1)
    elif case == "duplicate":
        ids[0] = ids[1]
    elif case == "shape":
        u = u[:-1]
    elif case == "nonfinite":
        u[0, 0] = np.inf
    elif case == "zero_span":
        electrodes = dict.fromkeys(electrodes, 0.)
    elif case == "extra_level":
        electrodes[int(ids[0])] = .5
    elif case == "conductivity":
        sigma = {7: 0.}
    elif case == "solver":
        solver = "other"

    def not_called(*args, **kwargs):
        pytest.fail("invalid input reached DC")

    monkeypatch.setattr(api, "solve_dc_tet4", not_called)
    with pytest.raises(ValueError, match=match):
        api.tet4_geometric_resistance_sensitivity(
            mesh, u, node_ids=ids, conductivity_S_per_m_by_material=sigma,
            electrode_voltage_V_by_id=electrodes, solver=solver,
        )


def test_geometric_sensitivity_requires_finite_derivative_without_runtime_warning():
    from fibernet.sim import tet4_resistance_attribution as api

    mesh, electrodes = _bar()
    u = np.zeros_like(mesh.points)
    u[0, 0], u[1, 0] = 1e308, -1e308
    with pytest.raises(ValueError, match="finite range"):
        api.tet4_geometric_resistance_sensitivity(
            mesh, u, node_ids=mesh.node_ids, conductivity_S_per_m_by_material={7: 1.},
            electrode_voltage_V_by_id=electrodes,
        )


def test_geometric_sensitivity_disjoint_electrodes_do_not_define_resistance():
    from fibernet.sim.tet4_resistance_attribution import tet4_geometric_resistance_sensitivity

    bar, _ = _bar()
    count = len(bar.points)
    cells = np.concatenate((bar.tetrahedra, bar.tetrahedra + count))
    ids = np.arange(2 * count, dtype=np.uint64) + np.uint64(2**63)
    points = np.concatenate((bar.points, bar.points + [.01, 0., 0.]))
    mesh = replace(bar, points=points, tetrahedra=cells, node_ids=ids,
                   cell_ids=np.arange(len(cells)), material_ids=np.full(len(cells), 7))
    potentials = {int(n): (0. if k < count else 1.) for k, n in enumerate(ids)}
    with pytest.raises(ValueError, match="current and cell power"):
        tet4_geometric_resistance_sensitivity(
            mesh, points, node_ids=ids, conductivity_S_per_m_by_material={7: 1.},
            electrode_voltage_V_by_id=potentials, solver="cg",
        )


def test_geometric_sensitivity_admits_a_narrower_cell_conditioning_range_than_dc():
    from fibernet.sim.tet4_dc import solve_dc_tet4
    from fibernet.sim.tet4_resistance_attribution import tet4_geometric_resistance_sensitivity

    bar, _ = _bar()
    # An orthogonal tetrahedron with current along the thin direction keeps
    # the DC balance independent of cancellation across large transverse terms.
    points = np.vstack([np.zeros(3), np.diag([4e-10, 5e-4, 3e-3])])
    ids = bar.node_ids[:4]
    mesh = replace(bar, points=points, tetrahedra=np.array([[0, 1, 2, 3]]),
                   node_ids=ids, cell_ids=np.array([0]), material_ids=np.array([7]))
    electrodes = {int(n): float(k == 1) for k, n in enumerate(ids)}
    settings = dict(conductivity_S_per_m_by_material={7: 1.},
                    electrode_voltage_V_by_id=electrodes, solver="cg")
    assert solve_dc_tet4(mesh, **settings).terminal_power_W > 0.
    with pytest.raises(ValueError, match="Cell shape"):
        tet4_geometric_resistance_sensitivity(mesh, mesh.points, node_ids=mesh.node_ids, **settings)


def test_geometric_sensitivity_keeps_normal_tiny_directions_at_low_power():
    from fibernet.sim.tet4_resistance_attribution import tet4_geometric_resistance_sensitivity

    bar, _ = _bar()
    points = np.vstack([np.zeros(3), .1 * np.eye(3)])
    ids = bar.node_ids[:4]
    mesh = replace(bar, points=points, tetrahedra=np.array([[0, 1, 2, 3]]),
                   node_ids=ids, cell_ids=np.array([0]), material_ids=np.array([7]))
    electrodes = {int(n): (1e-6 if k == 1 else 0.) for k, n in enumerate(ids)}
    for amplitude in (1e-306, 1e-304):
        got = tet4_geometric_resistance_sensitivity(
            mesh, amplitude * points, node_ids=ids, conductivity_S_per_m_by_material={7: 1e-6},
            electrode_voltage_V_by_id=electrodes,
        )
        np.testing.assert_allclose(
            np.array([got.current_aligned_log_derivative, got.transverse_log_derivative,
                      got.log_derivative]) / amplitude,
            [1., -2., -1.], rtol=1e-14, atol=0.,
        )
