"""The published welded-frame example compares the same material volume."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "viscoelastic_welded_frame_3d.py"


def test_cycle_loss_order_at_two_frequencies(tmp_path):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    args = [sys.executable, str(EXAMPLE)]
    data = json.loads(subprocess.run(args, cwd=tmp_path, env=env, capture_output=True,
                                     encoding="utf-8", check=True, timeout=30).stdout)
    assert (data["nodes"], data["edges"]) == (91, 360)
    assert data["selected_count"] == dict.fromkeys(("x_axis", "y_axis"), 48)
    expected_volume = pytest.approx(6.0318578948924e-9, rel=1e-10, abs=0)
    assert all(v == expected_volume for v in data["selected_volume_m3"].values())
    a, b, c, d = data["cases"]
    assert [x["layout"] for x in (a, b, c, d)] == ["x_axis", "x_axis", "y_axis", "y_axis"]
    assert a["angular_frequency_rad_s"] == c["angular_frequency_rad_s"] < b["angular_frequency_rad_s"]
    assert b["angular_frequency_rad_s"] == d["angular_frequency_rad_s"]
    result = [x["cycle_loss_J"] * 1e6 for x in (a, b, c, d)]
    # The fixture was also checked by independently marching Maxwell branches.
    assert result == pytest.approx([21.53518, 13.56057, 9.13662, 25.95024], rel=1e-5)
    assert result[0] > result[2] and result[1] < result[3]
