"""Geometric regressions for contact witnesses under a change of length units."""
import numpy as np
import pytest

from fibernet.utils.geometry import segment_distance


@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1., 1e3])
@pytest.mark.parametrize("rotate", [False, True])
def test_short_skew_segments_keep_the_same_closest_interior_points(scale, rotate):
    points = np.array([[-1., 0., 0.], [1., 0., 0.], [.2, -1., .05], [.2, 1., .05]])
    witnesses = np.array([[.2, 0., 0.], [.2, 0., .05]])
    rotation = np.array([[.8, -.6, 0.], [.36, .48, -.8], [.48, .64, .60]])
    if rotate:
        points, witnesses = points @ rotation, witnesses @ rotation
    offset = np.array([.1, -.7, .6])
    distance, a, b = segment_distance(*((points + offset) * scale))
    np.testing.assert_allclose(distance / scale, .05, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(np.array([a, b]) / scale, witnesses + offset, atol=2e-14, rtol=0.)
    rev, b1, a1 = segment_distance(*((points[[3, 2, 1, 0]] + offset) * scale))
    np.testing.assert_allclose([rev / scale], [.05], atol=1e-14, rtol=0.)
    np.testing.assert_allclose(np.array([a1, b1]) / scale, witnesses + offset, atol=2e-14, rtol=0.)


@pytest.mark.parametrize("scale", [1e-9, 1., 1e3])
def test_nearly_parallel_segments_can_still_cross_at_their_interiors(scale):
    points = np.array([[0., 0.], [2., 0.], [0., -1e-9], [2., 1e-9]])
    distance, a, b = segment_distance(*(points * scale))
    assert distance <= 1e-15 * scale
    np.testing.assert_allclose(np.array([a, b]) / scale, [[1., 0.], [1., 0.]], atol=2e-12, rtol=0.)


@pytest.mark.parametrize("points,distance", [
    (([0., 0.], [2., 0.], [1., 1.], [3., 1.]), 1.),
    (([0., 0.], [0., 0.], [0., -1.], [0., 1.]), 0.),
    (([0., 0.], [1., 0.], [2., 1.], [2., 1.]), np.sqrt(2)),
])
def test_parallel_and_zero_length_segments_keep_boundary_solutions(points, distance):
    scale = 1e-6
    d, a, b = segment_distance(*(np.asarray(points) * scale))
    np.testing.assert_allclose(d / scale, distance, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(np.linalg.norm(a-b) / scale, distance, atol=1e-14, rtol=0.)
