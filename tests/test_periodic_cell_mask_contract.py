"""Missing periodic dimensions may not become known volumes and moduli."""
import numpy as np
import pytest

from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import (
    homogenize_periodic_frame, homogenize_periodic_truss,
)


L, R, E = .01, .04 * .01 / 3., 1.e11


def _fixture(dimension=3):
    g = StructureGraph(dimension)
    o = g.add_node(np.zeros(dimension))
    shifts = {}
    for direction in np.eye(dimension):
        a = g.add_node(direction * (L / 3.))
        b = g.add_node(direction * (2. * L / 3.))
        g.add_edge(o, a, radius=R)
        g.add_edge(a, b, radius=R)
        end = g.add_edge(b, o, radius=R)
        shifts[end] = direction.astype(int).tolist()
    return g, shifts


def _solve(method, g, cell, shifts):
    if method == "frame":
        return homogenize_periodic_frame(
            g, cell, shifts, length_unit="m",
            material_override=Material(youngs_modulus=E),
        )
    return homogenize_periodic_truss(
        g, cell, dict.fromkeys(g.edges, E * np.pi * R**2), shifts,
        length_unit="m",
    )


@pytest.mark.parametrize("method", ["frame", "truss"])
@pytest.mark.parametrize("h", [L, 2 * L])
def test_complete_dimensions_and_missing_period(method, h):
    g, shifts = _fixture()
    cell = np.array([L, L, h])
    reference = E * np.pi * R**2 / (L * h)
    complete = _solve(method, g, cell, shifts)
    np.testing.assert_allclose(complete.stiffness[0, 0], reference, rtol=1e-12)
    for invalid in (
        np.ma.array(cell, mask=[False, False, True]),
        np.ma.array(cell, mask=False),
        [L, L, np.ma.masked],
        (L, L, np.ma.array(h, mask=True)),
    ):
        with pytest.raises(ValueError, match="unmasked"):
            _solve(method, g, invalid, shifts)
    # Non-contiguous and negative-stride plain arrays remain supported.
    np.testing.assert_array_equal(
        _solve(method, g, cell[::-1], shifts).stiffness,
        _solve(method, g, cell[::-1].copy(), shifts).stiffness,
    )


@pytest.mark.parametrize("h", [L, 2 * L])
def test_frame_matrix_and_nested_rows(h):
    g, shifts = _fixture()
    cell = np.diag([L, L, h])
    mask = np.zeros((3, 3), bool)
    mask[2, 2] = True
    np.testing.assert_allclose(
        _solve("frame", g, cell, shifts).stiffness[0, 0],
        E * np.pi * R**2 / (L * h), rtol=1e-12,
    )
    for invalid in (
        np.ma.array(cell, mask=mask),
        np.ma.array(cell, mask=False),
        [cell[0], cell[1], np.ma.array(cell[2], mask=mask[2])],
        (cell[0], cell[1], np.ma.array(cell[2], mask=mask[2])),
        [cell[0], cell[1], np.ma.array(cell[2], mask=False)],
    ):
        with pytest.raises(ValueError, match="unmasked"):
            _solve("frame", g, invalid, shifts)


def test_frame_oblique_and_mirrored_basis_gauge():
    g, shifts = _fixture()
    cell = np.array([[L, .002, 0], [0, L, 0], [0, 0, L]])
    result = _solve("frame", g, cell, shifts)
    # Previous valid oblique-cell result, not an orthogonal-cell formula.
    np.testing.assert_allclose(result.stiffness[0, 0], 55.853195300493205e6, rtol=1e-10)
    # Reverse two basis vectors, and mirror the corresponding image labels.
    # The physical lattice is identical and the cell remains right-handed.
    mirror = np.diag([-1, -1, 1])
    reimaged = {k: (mirror @ v).tolist() for k, v in shifts.items()}
    np.testing.assert_allclose(
        _solve("frame", g, cell @ mirror, reimaged).stiffness,
        result.stiffness, rtol=1e-10, atol=1e-7,
    )


def test_truss_2d_mask_contract():
    g, shifts = _fixture(2)
    cell = [L, 2 * L]
    np.testing.assert_allclose(
        _solve("truss", g, cell, shifts).stiffness[0, 0],
        E * np.pi * R**2 / (2 * L), rtol=1e-12,
    )
    with pytest.raises(ValueError, match="unmasked"):
        _solve("truss", g, np.ma.array(cell, mask=[False, True]), shifts)
