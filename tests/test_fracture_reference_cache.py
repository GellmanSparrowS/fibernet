"""The run-local reference beam cache must not change the fracture history."""
from unittest.mock import patch

import numpy as np
from examples import fracture_scan
from fibernet.sim.fracture import FractureConfig, FractureSolver, _beam, _sparse


def _network(end_x=0.):
    return {
        'nodes': [{'id': 4, 'position': [0., 0., 0.]},
                  {'id': 9, 'position': [end_x, .01, 0.]},
                  {'id': 17, 'position': [.01, .02, 0.]}],
        'segments': [{'id': 20, 'node_i': 4, 'node_j': 9},
                     {'id': 31, 'node_i': 9, 'node_j': 17}],
    }


def test_reference_cache_owns_operations_and_checks_position_and_section():
    cache = _sparse._ReferenceBeamCache(2)
    args = dict(diameter_m=.001, young_modulus_Pa=1e9, poisson_ratio=.3, model='timoshenko')
    with patch.object(_beam, 'element_stiffness', wraps=_beam.element_stiffness) as count:
        a, _, es, _ = _sparse.assemble_sparse(_network(), reference_cache=cache, **args)
        b, _, fs, _ = _sparse.assemble_sparse(_network(), reference_cache=cache, **args)
        assert count.call_count == 2
        assert es[0]['stiffness'] is fs[0]['stiffness']
        assert not fs[0]['stiffness'].flags.writeable
        assert not fs[0]['reference_frame'].flags.writeable
        np.testing.assert_array_equal(a.toarray(), b.toarray())
        moved = _sparse.assemble_sparse(_network(.0002), reference_cache=cache, **args)[0]
        assert count.call_count == 4
        assert not np.array_equal(moved.toarray(), a.toarray())
        # Coordinates are checked again, even for an already cached original ID.
        changed = dict(args, diameter_m=.0011)
        c = _sparse.assemble_sparse(_network(.0002), reference_cache=cache, **changed)[0]
        assert count.call_count == 6
    d = _sparse.assemble_sparse(_network(.0002), **changed)[0]
    np.testing.assert_array_equal(c.toarray(), d.toarray())


def test_full_notched_history_matches_uncached_and_same_version_resume(tmp_path):
    graph, fixed, loaded, notch = fracture_scan.make_network(11)
    cfg = FractureConfig(
        fracture_scan.YOUNG_PA, fracture_scan.POISSON, fracture_scan.STRENGTH_PA,
        fracture_scan.STRENGTH_PA, axis=1, maximum_displacement_m=400e-6,
        reference_displacement_m=1e-6,
    )
    solver = FractureSolver(graph, cfg, fixed_nodes=fixed, loaded_nodes=loaded, length_unit='m',
                            initially_broken_edges=notch)
    with patch.object(_sparse, '_ReferenceBeamCache', return_value=None):
        uncached = solver.run()
    cached = solver.run()
    assert cached.data == uncached.data
    assert cached.termination_reason == 'material_path_loss'
    assert len(cached.events) == 16
    path = str(tmp_path / 'restart.json')
    partial = solver.run(checkpoint=path, stop_after_epochs=3)
    assert partial.termination_reason == 'paused'
    restarted = solver.run(checkpoint=path, resume=True)
    assert restarted.data == cached.data


def test_reference_cache_capacity_does_not_admit_additional_members():
    cache = _sparse._ReferenceBeamCache(1)
    args = dict(diameter_m=.001, young_modulus_Pa=1e9, poisson_ratio=.3, model='timoshenko')
    with patch.object(_beam, 'element_stiffness', wraps=_beam.element_stiffness) as count:
        first, _, _, _ = _sparse.assemble_sparse(_network(), reference_cache=cache, **args)
        second, _, _, _ = _sparse.assemble_sparse(_network(), reference_cache=cache, **args)
        assert count.call_count == 3  # Only the second member is recomputed.
    np.testing.assert_array_equal(first.toarray(), second.toarray())
