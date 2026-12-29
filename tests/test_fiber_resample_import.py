# SPDX-License-Identifier: MIT
"""Keep generic fiber imports light without changing curve interpolation."""
import subprocess
import sys

import numpy as np

from fibernet import Fiber


def test_fiber_requests_interpolation_only_when_resampling():
    # Attribute this import to Fiber itself, not to other installed packages
    # which may legitimately import scipy.interpolate while starting up.
    child = r"""
import builtins

orig = builtins.__import__
events = []

def track(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "scipy.interpolate" and (globals or {}).get("__name__") == "fibernet.core.fiber":
        events.append(tuple(fromlist))
    return orig(name, globals, locals, fromlist, level)

builtins.__import__ = track
from fibernet import Fiber
fiber = Fiber([[0., 0., 0.], [1., 1., 0.], [2., 0., 1.]])
assert fiber.length > 0.
assert not events
assert len(fiber.resample(9).centerline) == 9
assert events == [("CubicSpline",)]
"""
    result = subprocess.run([sys.executable, "-B", "-c", child], capture_output=True,
                            text=True, timeout=25)
    assert result.returncode == 0, result.stderr


def test_fiber_curve_resampling_retains_componentwise_scipy_and_metadata():
    from scipy.interpolate import CubicSpline

    f = Fiber([[0., 0., 0.], [.8, 1., .4], [1.3, .1, .8], [1.9, 1.4, .3]],
              radius=.024, fiber_id=8)
    got = f.resample(157)
    old = np.linspace(0., 1., len(f.centerline))
    new = np.linspace(0., 1., 157)
    expected = np.column_stack([CubicSpline(old, f.centerline[:, i])(new) for i in range(3)])
    np.testing.assert_array_equal(got.centerline, expected)
    assert (got.fiber_id, got.radius, got.segments) == (8, .024, 156)
    assert got.material.to_dict() == f.material.to_dict()
    assert got.material is not f.material and got.cross_section is f.cross_section
    got.material.extra["resampling_probe"] = [1]
    got.cross_section_params["resampling_probe"] = [2]
    assert "resampling_probe" not in f.material.extra
    assert "resampling_probe" not in f.cross_section_params
