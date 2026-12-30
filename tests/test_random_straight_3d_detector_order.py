"""Contact ordering and geometric boundaries of the 3D proximity detector."""
import numpy as np
import pytest

from fibernet.core.fiber import Fiber
from fibernet.gen import disordered


def _fiber(points):
    return Fiber(centerline=np.array(points, dtype=np.float64), radius=.25)


@pytest.mark.parametrize('distance, expected', [
    (np.nextafter(1., 0.), 1),
    (1., 0),
    (np.nextafter(1., np.inf), 0),
])
@pytest.mark.parametrize('adjacent', [False, True])
def test_strict_threshold_at_float_boundary(distance, expected, adjacent):
    a = _fiber([[0, 4.75, 0], [0, 5., 0]])
    low, high = (4.875, 5.375) if adjacent else (4.75, 5.)
    b = _fiber([[distance, low, 0], [distance, high, 0]])
    links = disordered._detect_intersections_3d([a, b], threshold_factor=2.)
    assert len(links) == expected
    if links:
        assert links[0][:2] == (0, 1)
        assert links[0][4][0] == distance / 2


def test_same_cell_retains_all_records_in_segment_pair_order():
    a = _fiber([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    b = _fiber([[.25, .25, 0], [.75, .25, 0], [1.75, .25, 0]])
    links = disordered._detect_intersections_3d([a, b])
    assert [record[:4] for record in links] == [
        (0, 1, .125, 0.),
        (0, 1, .375, .5),
        (0, 1, .5, .5),
        (0, 1, .5, .625),
    ]
    assert all(type(i) is int and type(j) is int for i, j, *_ in links)
    np.testing.assert_array_equal([record[4] for record in links], [
        [.25, .125, 0.], [.75, .125, 0.], [.875, .125, 0.], [1., .125, 0.],
    ])


def test_adjacent_cell_chooses_closest_of_multiple_segment_pairs():
    a = _fiber([[4.75, 0, 0], [4.75, .25, 0], [4.75, .5, 0]])
    b = _fiber([[5.25, 0, 0], [5.25, .25, 0], [5.125, .5, 0]])
    record, = disordered._detect_intersections_3d([a, b])
    assert record[:4] == (0, 1, 1., 1.)
    np.testing.assert_array_equal(record[4], [4.9375, .5, 0.])



@pytest.mark.parametrize('endpoints, b_param', [((.5, 1.5), 0.), ((1.5, .5), 1.)])
def test_collinear_nonzero_overlap(endpoints, b_param):
    a = _fiber([[0, 0, 0], [2, 0, 0]])
    b = _fiber([[x, 0, 0] for x in endpoints])
    record, = disordered._detect_intersections_3d([a, b])
    assert record[:4] == (0, 1, .25, b_param)
    np.testing.assert_array_equal(record[4], [.5, 0., 0.])


def test_repeated_samples_keep_point_pair_result():
    a = _fiber([[0, 0, 0], [0, 0, 0]])
    b = _fiber([[.25, 0, 0], [.25, 0, 0]])
    record, = disordered._detect_intersections_3d([a, b])
    assert record[:4] == (0, 1, 0., 0.)
    np.testing.assert_array_equal(record[4], [.125, 0., 0.])


def test_default_repair_uses_local_rng_without_consuming_global_rng():
    options = dict(num_fibers=72, box_size=40., seed=72)
    prior_state = np.random.get_state()
    try:
        np.random.seed(8)
        expected_rng = np.random.bytes(32)
        np.random.seed(8)
        actual = disordered.random_straight_3d(**options)
        assert actual.num_fibers > options['num_fibers']
        assert np.random.bytes(32) == expected_rng

        np.random.seed(19)
        expected_rng = np.random.bytes(32)
        np.random.seed(19)
        repeat = disordered.random_straight_3d(**options)
        assert repeat.to_dict() == actual.to_dict()
        assert np.random.bytes(32) == expected_rng
    finally:
        np.random.set_state(prior_state)


@pytest.mark.parametrize('scale', [1e-9, 1e-3, 1., 1e3, 1e9])
@pytest.mark.parametrize('points, expected', [
    ([[0, 0, 0], [2, 0, 0], [1, -1, .125], [1, 1, .125]], (.125, .5, .5)),
    ([[0, 0, 0], [1, 0, 0], [2, 1, 0], [2, 2, 0]], (np.sqrt(2), 1., 0.)),
    ([[0, 0, 0], [2, 0, 0], [.5, .25, 0], [1.5, .25, 0]], (.25, .25, 0.)),
    ([[0, 0, 0], [2, 0, 0], [0, -1e-8, .25], [2, 1e-8, .25]], (.25, .5, .5)),
    ([[1, 1, 0], [1, 1, 0], [0, 0, 0], [2, 0, 0]], (1., 0., .5)),
    ([[0, 0, 0], [2, 0, 0], [1, 1, 0], [1, 1, 0]], (1., .5, 0.)),
    ([[0, 0, 0], [0, 0, 0], [1, 1, 0], [1, 1, 0]], (np.sqrt(2), 0., 0.)),
])
def test_closest_segment_geometry_scales(points, expected, scale):
    points = np.asarray(points, dtype=float) * scale
    distance, t, u = disordered._segment_min_distance_3d(*points)
    np.testing.assert_allclose([distance / scale, t, u], expected, rtol=1e-12, atol=1e-12)
    p, q, a, b = points / scale
    np.testing.assert_allclose(np.linalg.norm((p + t * (q - p)) - (a + u * (b - a))),
                               expected[0], rtol=1e-12, atol=1e-12)


def test_audited_straight_network_unit_invariance():
    canonical = None
    for scale in [1., .001, 1000.]:
        net = disordered.random_straight_3d(
            14, 10*scale, 7*scale, .045*scale, seed=3,
            threshold_factor=2, ensure_connected=False)
        assert len(net.crosslinks) == 9
        assert disordered._count_components(net) == 11
        assert {(c.fiber_i, c.fiber_j) for c in net.crosslinks} == {(0, 12), (2, 10), (3, 10)}
        records = [(c.fiber_i, c.fiber_j, c.param_i, c.param_j, *(c.position / scale))
                   for c in net.crosslinks]
        if canonical is None:
            canonical = records
        else:
            np.testing.assert_allclose(records, canonical, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('scale', [.001, 1., 1000.])
def test_mixed_lengths_do_not_hide_contacts_outside_old_midpoint_cells(scale):
    points = [[[0, 0, 0], [20, 0, 0]], [[.5, .01, 0], [.5, .5, 0]]]
    points += [[[0, 20+i, 0], [.25, 20+i, 0]] for i in range(8)]
    fibers = [Fiber(centerline=np.array(p)*scale, radius=.02*scale) for p in points]
    record, = disordered._detect_intersections_3d(fibers)
    assert record[:2] == (0, 1)
    np.testing.assert_allclose(record[2:4], [.025, 0.], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(record[4]/scale, [.5, .005, 0.], rtol=1e-12, atol=1e-12)


def test_audited_seeded_bridge_and_dense_no_bridge_controls():
    prior_state = np.random.get_state()
    try:
        options = dict(num_fibers=100, fiber_length=10., box_size=15., radius=.045, seed=23)
        baseline = None
        for global_seed in (0, 19):
            np.random.seed(global_seed)
            expected_rng = np.random.bytes(32)
            np.random.seed(global_seed)
            actual = disordered.random_straight_3d(**options)
            assert actual.num_fibers > options['num_fibers']
            assert disordered._count_components(actual) == 1
            assert np.random.bytes(32) == expected_rng
            if baseline is None:
                baseline = actual.to_dict()
            else:
                assert actual.to_dict() == baseline
        dense = dict(num_fibers=10, fiber_length=10., box_size=1., radius=.1, seed=23)
        raw = disordered.random_straight_3d(**dense, ensure_connected=False)
        assert disordered._count_components(raw) == 1
        assert disordered.random_straight_3d(**dense).to_dict() == raw.to_dict()
    finally:
        np.random.set_state(prior_state)


@pytest.mark.parametrize('name, options', [
    ('random_straight_2d', dict(box_size=20)),
    ('random_walk_fibers', dict(num_steps=3, step_size=3, box_size=20)),
    ('oriented_random_2d', dict(box_size=20)),
    ('oriented_random_3d', dict(box_size=20)),
    ('electrospun_random', dict(box_size=50, fiber_length_mean=10, fiber_length_std=1)),
    ('random_curved_fibers_3d', dict(box_size=20, fiber_length=10, num_segments=3)),
])
def test_other_seeded_generators_bridge_with_local_rng(name, options):
    generate = getattr(disordered, name)
    prior_state = np.random.get_state()
    try:
        copies = []
        for global_seed in (0, 19):
            np.random.seed(global_seed)
            expected_rng = np.random.bytes(32)
            np.random.seed(global_seed)
            net = generate(num_fibers=10, seed=23, **options)
            assert net.num_fibers > 10
            assert disordered._count_components(net) == 1
            assert np.random.bytes(32) == expected_rng
            copies.append(net.to_dict())
        assert copies[0] == copies[1]
    finally:
        np.random.set_state(prior_state)


@pytest.mark.parametrize('scale', [.001, 1., 1000.])
def test_largest_threshold_includes_contacts_of_short_widely_spaced_segments(scale):
    fibers = [
        Fiber(centerline=np.array([[0., 0, 0], [.25, 0, 0]])*scale, radius=.01*scale),
        Fiber(centerline=np.array([[8., 0, 0], [8.25, 0, 0]])*scale, radius=4.*scale),
        Fiber(centerline=np.array([[-8., 0, 0], [-8.25, 0, 0]])*scale, radius=.01*scale),
    ]
    record, = disordered._detect_intersections_3d(fibers)
    assert record[:4] == (0, 1, 1., 0.)
    np.testing.assert_allclose(record[4]/scale, [4.125, 0., 0.], rtol=1e-12, atol=1e-12)
