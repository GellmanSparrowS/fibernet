"""Public mechanics entry points retain physical and import contracts."""
import subprocess
import sys

import numpy as np


def test_preferred_imports_are_the_existing_objects_without_optional_providers():
    code = """
import importlib.abc
import sys

class NoProvider(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'taichi', 'torch', 'meshio'}:
            raise AssertionError('unexpected optional provider import: ' + fullname)

sys.meta_path.insert(0, NoProvider())
from fibernet.sim import prepare_nodal_controls as LegacyControls
from fibernet.sim.nodal_controls import prepare_nodal_controls, prepare_taichi_schedule_by_id
from fibernet.sim.fem import BeamFrameFEM
from fibernet.ml import BeamFrameFEM as ShortLegacy
from fibernet.ml.beam_frame_fem import BeamFrameFEM as Legacy
from fibernet.ml.beam_frame_fem_v6 import BeamFrameFEM_v6
from fibernet.sim import fem, nodal_controls

assert BeamFrameFEM is ShortLegacy is Legacy is BeamFrameFEM_v6
assert BeamFrameFEM.__module__ == "fibernet.ml.beam_frame_fem"
assert LegacyControls is prepare_nodal_controls is nodal_controls.prepare_nodal_controls
assert prepare_taichi_schedule_by_id is nodal_controls.prepare_taichi_schedule_by_id
assert not hasattr(fem, 'BeamFEM')
assert all(name not in sys.modules for name in ('taichi', 'torch', 'meshio'))
"""
    subprocess.run([sys.executable, '-B', '-c', code], check=True, timeout=25)


def test_beam_entry_solves_axial_bar_and_preserves_physical_node_ids():
    from fibernet import StructureGraph
    from fibernet.sim.nodal_controls import prepare_nodal_controls
    from fibernet.sim.fem import BeamFrameFEM
    from fibernet.ml.beam_frame_fem import BeamFrameFEM as Legacy

    length, radius, young, load = .01, .0001, 1e6, 1e-5
    graph = StructureGraph(dimension=3)
    a = graph.add_node([0., 0., 0.])
    discarded = graph.add_node([0., 0., 1.])
    b = graph.add_node([length, 0., 0.])
    graph.remove_node(discarded)
    edge = graph.add_edge(a, b, radius=radius)
    controls = prepare_nodal_controls(graph, fixed_node_ids=[a],
                                      forces_by_id={b: [load, 0., 0.]}, dimension=3)
    before = graph.to_dict()
    results = []
    for solver_type in (BeamFrameFEM, Legacy):
        solver = solver_type(E=young, nu=.3)
        inputs = solver.graph_to_fem_input(graph, dim=3)
        raw = solver.solve_3d(inputs['edge_index'], inputs['node_pos'], inputs['radii'],
                              damping=0., **controls.fem_kwargs(graph))
        results.append(solver.to_sim_result(raw, graph, node_ids=controls.node_ids,
                                            edge_ids=controls.edge_ids))
    result, legacy = results
    assert result.metadata['node_ids'] == [a, b]
    assert result.metadata['edge_ids'] == [edge]
    np.testing.assert_array_equal(result.displacements, legacy.displacements)
    np.testing.assert_allclose(result.displacements[1, :3],
                               [load * length / (young * np.pi * radius**2), 0., 0.],
                               rtol=1e-12, atol=1e-17)
    assert graph.to_dict() == before
