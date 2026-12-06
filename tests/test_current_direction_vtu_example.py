# SPDX-License-Identifier: MIT
import sys

import numpy as np
import pytest

from examples import current_direction_vtu as demo


def test_arrow_segments_follow_signed_direction_and_share_color():
    p = np.array([[1., 0., 0.], [0., 1., 0.]])
    d = np.array([[1., 0., 0.], [0., 0., 1.]])  # includes vertical fallback
    c = np.array([[1., 0., 0., 1.], [0., 0., 1., 1.]])
    segs, colors = demo._glyphs(p, d, c)
    rev, _ = demo._glyphs(p, -d, c)
    assert np.isfinite(segs).all()
    np.testing.assert_allclose(segs[:2].mean(axis=1), p)
    np.testing.assert_allclose(segs[:2, 1] - segs[:2, 0], .21 * d)
    np.testing.assert_array_equal(rev[:2], segs[:2, ::-1])
    np.testing.assert_array_equal(colors, np.tile(c, (3, 1)))
    np.testing.assert_array_equal(segs[2:4, 0], segs[:2, 1])
    np.testing.assert_array_equal(segs[4:6, 0], segs[:2, 1])


def test_current_direction_example_roundtrip_and_png(tmp_path, monkeypatch):
    meshio = pytest.importorskip("meshio")
    pytest.importorskip("matplotlib")
    output = tmp_path / "polarity"
    monkeypatch.setattr(sys, "argv", ["current_direction_vtu", "--output", str(output)])
    demo.main()
    neg = meshio.read(output / "negative-x" / "network.vtu")
    pos = meshio.read(output / "positive-x" / "network.vtu")
    assert len(neg.points) == 172
    assert len(neg.cells_dict["line"]) == 756
    left = neg.points[:, 0] == neg.points[:, 0].min()
    np.testing.assert_array_equal(neg.point_data["voltage_V"][left], 0.)
    np.testing.assert_array_equal(pos.point_data["voltage_V"][left], 1.)
    np.testing.assert_allclose(neg.cell_data_dict["current_A"]["line"],
                               -pos.cell_data_dict["current_A"]["line"], atol=1e-14)
    target = output / "current-direction.png"
    assert target.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(SystemExit):
        demo.main()
