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


@pytest.mark.parametrize("solver", ["banded", "cg"])
def test_binary_conductivity_scaling_checks_recovered_fields(solver):
    points = np.array([[0., 0., 0.], [.5, 0., 0.], [6e-308, .5, 0.], [0., 0., .5]])
    if float(points[2, 0]) * .25 == 0.:
        pytest.skip("This process flushes subnormal binary64 values to zero")
    ids = np.arange(4)
    mesh = Tet4Bundle(points, np.array([[0, 1, 2, 3]]), ids, np.array([0]),
                      np.array([7]), {7: {"young_modulus_pa": 1e9, "poisson_ratio": .28}}, "m")
    motion = np.zeros_like(points)
    motion[1, 0] = .01
    kwargs = dict(node_ids=ids, reference_conductivity_S_per_m_by_material={7: .125},
                  electrode_voltage_V_by_id={0: 0., 1: 1., 2: 0., 3: 0.}, solver=solver)
    # Same shape change and reference conductivity give finite terminal resistance.
    control = compare_tet4_resistance(
        mesh, motion, changed_conductivity_S_per_m_by_material={7: .125}, **kwargs,
    )
    np.testing.assert_allclose([control.reference_ohm, control.shape_only_ohm], [96., 97.92],
                               rtol=1e-13, atol=0.)
    # Halving leaves the terminal resistance finite but the transverse J subnormal.
    with pytest.raises(ValueError, match="recovered DC fields outside supported normal binary64 range"):
        compare_tet4_resistance(
            mesh, motion, changed_conductivity_S_per_m_by_material={7: .0625}, **kwargs,
        )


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

    # Uniform conductivity scaling commutes with the same nonuniform deformation.
    tripled = compare_tet4_resistance(
        mesh, mech.displacement_m, node_ids=mech.node_ids,
        reference_conductivity_S_per_m_by_material=ref,
        changed_conductivity_S_per_m_by_material={key: 3. * value for key, value in ref.items()},
        electrode_voltage_V_by_id=electrodes, solver="cg",
    )
    np.testing.assert_allclose([tripled.material_only_ohm, tripled.combined_ohm],
                               np.asarray(expected[:2]) / 3., rtol=2e-9)
    assert abs(tripled.interaction_log_ratio) < 1e-9

    # An isometric rotation/translation must not acquire a geometry effect.
    rotation = np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]])
    u_rigid_m = .001 * (points @ rotation.T + [10., -13., 2.] - points)
    reverse = np.arange(len(points))[::-1]
    rigid = compare_tet4_resistance(
        mesh, u_rigid_m[reverse], node_ids=mesh.node_ids[reverse],
        reference_conductivity_S_per_m_by_material=ref,
        changed_conductivity_S_per_m_by_material=moved,
        electrode_voltage_V_by_id=electrodes, solver="cg",
    )
    np.testing.assert_allclose([rigid.shape_only_ohm, rigid.combined_ohm],
                               [expected[0], expected[2]], rtol=2e-9)
    assert abs(rigid.shape_log_ratio) < 1e-9
    assert abs(rigid.interaction_log_ratio) < 1e-9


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


@pytest.mark.parametrize("solver", ("banded", "cg"))
def test_combined_sensitivity_matches_series_bar_and_uses_one_reference(solver, monkeypatch):
    from fibernet.sim import tet4_resistance_attribution as api

    old, _ = _bar()
    # Two equal axial blocks share cap nodes. Each has different conductivity.
    pts = np.array(list(product(range(3), range(2), range(2)))) * [.003, .0005, .0004]
    cells = np.concatenate((old.tetrahedra, old.tetrahedra + 4))
    ids = np.uint64(2**63) + np.arange(len(pts), dtype=np.uint64)
    mid_a, mid_b = 7, 2**64 - 1
    mids = np.repeat(np.array([mid_a, mid_b], dtype=np.uint64), len(old.tetrahedra))
    mesh = replace(old, points=pts, tetrahedra=cells, node_ids=ids,
                   cell_ids=np.arange(len(cells)), material_ids=mids,
                   materials={mid: old.materials[7] for mid in (mid_b, mid_a)})
    electrodes = {int(k): float(p[0] > 0.) for k, p in zip(ids, pts) if p[0] in (0., .006)}
    orig = api.solve_dc_tet4
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(api, "solve_dc_tet4", counted)
    shared = dict(node_ids=ids[::-1], conductivity_S_per_m_by_material={mid_a: 2., mid_b: 5.},
                  electrode_voltage_V_by_id=electrodes, solver=solver)
    result = api.tet4_resistance_sensitivity(
        mesh, pts[::-1], log_conductivity_derivative_by_material={mid_b: -.3, mid_a: .2}, **shared,
    )
    assert len(calls) == 1
    assert tuple(k for k, _ in result.material_log_derivatives) == (mid_a, mid_b)
    exact = [-.2 * 5 / 7, .3 * 2 / 7]
    np.testing.assert_allclose([v for _, v in result.material_log_derivatives], exact, rtol=5e-12)
    assert result.geometry.log_derivative == pytest.approx(-1., rel=5e-12)
    assert result.geometry.reference_ohm == pytest.approx(.003 * (.5 + .2) / (.0005 * .0004))
    assert result.log_derivative == pytest.approx(-1. + sum(exact), rel=5e-12)
    null = api.tet4_resistance_sensitivity(mesh, pts[::-1],
        log_conductivity_derivative_by_material={mid_a: 0., mid_b: 0.}, **shared)
    geom = api.tet4_geometric_resistance_sensitivity(mesh, pts[::-1], **shared)
    assert len(calls) == 3 and null.geometry == geom and null.log_derivative == geom.log_derivative


@pytest.mark.parametrize("rates", (None, {}, {8: 0.}, {7: 1e7}, {7: float("inf")}, {7: True}))
def test_combined_sensitivity_rejects_invalid_material_rates_before_dc(rates, monkeypatch):
    from fibernet.sim import tet4_resistance_attribution as api

    mesh, electrodes = _bar()
    monkeypatch.setattr(api, "solve_dc_tet4", lambda *a, **k: pytest.fail("invalid rates reached DC"))
    with pytest.raises(ValueError):
        api.tet4_resistance_sensitivity(
            mesh, mesh.points, node_ids=mesh.node_ids, conductivity_S_per_m_by_material={7: 1.},
            log_conductivity_derivative_by_material=rates, electrode_voltage_V_by_id=electrodes,
        )


def test_combined_sensitivity_passive_material_does_not_change_terminal_resistance():
    from fibernet.sim.tet4_resistance_attribution import tet4_resistance_sensitivity

    bar, held = _bar()
    n = len(bar.points)
    points = np.concatenate((bar.points, bar.points + [.01, 0., 0.]))
    cells = np.concatenate((bar.tetrahedra, bar.tetrahedra + n))
    ids = np.uint64(2**63) + np.arange(len(points), dtype=np.uint64)
    cell_material = np.repeat([7, 8], len(bar.tetrahedra))
    b = replace(bar, points=points, tetrahedra=cells, node_ids=ids,
                cell_ids=np.arange(len(cells)), material_ids=cell_material,
                materials={7: bar.materials[7], 8: bar.materials[7]})
    electrodes = {**held, **dict.fromkeys(map(int, ids[n:]), -.25)}
    result = tet4_resistance_sensitivity(
        b, np.zeros_like(points), node_ids=ids, conductivity_S_per_m_by_material={7: 2., 8: 5.},
        log_conductivity_derivative_by_material={7: .2, 8: -1e6}, electrode_voltage_V_by_id=electrodes,
        solver="cg",
    )
    d = dict(result.material_log_derivatives)
    assert d[7] == pytest.approx(-.2)
    assert d[8] == 0. and result.geometry.log_derivative == 0.


def test_axial_cancellation_does_not_cancel_transverse_readout():
    from fibernet.examples.tet4_mechanoelectric_looped_network import _bundle, _fixture, _lattice
    from fibernet.sim.tet4 import solve_static_tet4
    from fibernet.sim.tet4_dc import solve_dc_tet4
    from fibernet.sim.tet4_resistance_attribution import tet4_resistance_sensitivity

    points, cells = _lattice()
    mesh = _bundle(points, cells, "stiff_half")
    _, grip, fixed, axial, _ = _fixture(mesh)
    mechanical = solve_static_tet4(
        mesh, forces_by_id={}, fixed_dofs_by_id=fixed,
        prescribed_displacements_m_by_id={i: {"x": 1.5e-6} for i in grip},
    )
    sigma = {7: 1., 19: .7}
    y = points[:, 1]
    transverse = {int(i): float(v == y.max()) for i, v in zip(mesh.node_ids, y)
                  if v == y.min() or v == y.max()}

    def sensitivity(electrodes, rate):
        return tet4_resistance_sensitivity(
            mesh, mechanical.displacement_m, node_ids=mechanical.node_ids,
            conductivity_S_per_m_by_material=sigma,
            log_conductivity_derivative_by_material={7: rate, 19: 0.},
            electrode_voltage_V_by_id=electrodes, solver="cg",
        )

    axial_unit_rate = sensitivity(axial, 1.)
    rate = -axial_unit_rate.geometry.log_derivative / axial_unit_rate.material_log_derivative
    assert 0.001 < rate < 0.003
    axial_slope = sensitivity(axial, rate).log_derivative
    transverse_slope = sensitivity(transverse, rate).log_derivative
    assert abs(axial_slope) < 1e-14
    assert transverse_slope < -1e-3

    # Direct finite DC solves use the same conductivity path for both readouts.
    # At span=1 V, resistance is 1/P with P from integrated cell power.
    step = .25
    for electrodes, expected in ((axial, axial_slope), (transverse, transverse_slope)):
        resistance = []
        for t in (-step, step):
            moved = replace(mesh, points=points + 1000. * t * mechanical.displacement_m)
            dc = solve_dc_tet4(
                moved, conductivity_S_per_m_by_material={7: sigma[7] * np.exp(t * rate), 19: sigma[19]},
                electrode_voltage_V_by_id=electrodes, solver="banded",
            )
            np.testing.assert_allclose(dc.total_joule_power_W, dc.terminal_power_W, rtol=1e-9)
            resistance.append(1. / dc.total_joule_power_W)
        observed = (log(resistance[1]) - log(resistance[0])) / (2. * step)
        assert observed == pytest.approx(expected, abs=1e-9)


def test_finite_cell_geometry_power_matches_affine_bar():
    from fibernet.sim.tet4_dc import solve_dc_tet4
    from fibernet.sim.tet4_resistance_attribution import _finite_geometry_power_distribution

    mesh, electrodes = _bar()
    moved = replace(mesh, points=mesh.points * [1.1, .98, .98])
    options = dict(conductivity_S_per_m_by_material={7: 2.}, electrode_voltage_V_by_id=electrodes)
    u = solve_dc_tet4(mesh, **options)
    v = solve_dc_tet4(moved, **options)
    q = _finite_geometry_power_distribution(mesh.points, moved.points, mesh.tetrahedra, u, v, 2.)
    total = u.total_joule_power_W * (.98**2 / 1.1 - 1.)
    np.testing.assert_allclose(q, np.full(len(mesh.tetrahedra), total/len(mesh.tetrahedra)), rtol=2e-13)
    np.testing.assert_array_equal(_finite_geometry_power_distribution(mesh.points, mesh.points, mesh.tetrahedra, u, u, 2.), 0.)
    different = replace(v, voltage_V=v.voltage_V+1.)
    with pytest.raises(ValueError, match="unchanged electrodes"):
        _finite_geometry_power_distribution(mesh.points, moved.points, mesh.tetrahedra, u, different, 2.)
    with pytest.raises(ValueError, match="reversed cell"):
        _finite_geometry_power_distribution(mesh.points, -moved.points, mesh.tetrahedra, u, v, 2.)


def test_finite_cell_geometry_power_two_parallel_conductivities():
    from fibernet.sim.tet4_dc import solve_dc_tet4
    from fibernet.sim.tet4_resistance_attribution import _finite_geometry_power_distribution

    bar, terminals = _bar()
    n, k = len(bar.points), len(bar.tetrahedra)
    offset = np.array([0., .01, 0.])
    points0 = np.concatenate((bar.points, bar.points + offset))
    points1 = np.concatenate((bar.points * [1.07, .98, .98],
                              bar.points * [1.13, .93, .93] + offset))
    np.testing.assert_array_equal(bar.material_ids, np.full(k, 7))
    ids = bar.node_ids[0] + np.arange(2 * n, dtype=np.uint64)
    b = replace(bar, points=points0, node_ids=ids, cell_ids=np.arange(2*k),
                tetrahedra=np.concatenate((bar.tetrahedra, bar.tetrahedra + n)),
                material_ids=np.repeat([7, 8], k),
                materials={7: bar.materials[7], 8: bar.materials[7]})
    options = dict(conductivity_S_per_m_by_material={7: 2., 8: 5.},
                   electrode_voltage_V_by_id={**terminals, **{i+n: v for i,v in terminals.items()}},
                   solver="cg")
    u = solve_dc_tet4(b, **options)
    v = solve_dc_tet4(replace(b, points=points1), **options)
    cell = _finite_geometry_power_distribution(
        points0, points1, b.tetrahedra, u, v, np.repeat([2., 5.], k),
    )
    base = .0005 * .0004 / .003  # V=1 volt; P=sigma*A/L.
    expected = base * np.array([2 * (.98**2 / 1.07 - 1), 5 * (.93**2 / 1.13 - 1)])
    np.testing.assert_allclose(cell.reshape(2, k).sum(axis=1), expected, rtol=5e-13)
    assert cell.sum() == pytest.approx(v.total_joule_power_W - u.total_joule_power_W,
                                      rel=5e-13, abs=1e-15)
    with pytest.raises(ValueError, match="cell-aligned conductivity"):
        _finite_geometry_power_distribution(points0, points1, b.tetrahedra, u, v, [2., 5.])
