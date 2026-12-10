# SPDX-License-Identifier: MIT
"""Run the source-only fixed-pad example through its default CLI."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def test_fixed_six_pads_separate_three_small_changes():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-m", "examples.tet4_six_terminal_identifiability"],
                            cwd=root, capture_output=True, text=True, timeout=45, check=True)
    data = json.loads(result.stdout)
    mesh, = data["meshes"]
    assert mesh["tets"] == 1056 and len(mesh["pad_node_counts"]) == 6
    jacobian = np.array(mesh["log_resistance_jacobian"])
    assert jacobian.shape == (3, 3)
    np.testing.assert_allclose(jacobian[:, 2], -1, atol=1e-7)
    assert np.min(np.linalg.svd(jacobian, compute_uv=False)) > .2
    assert len(mesh["heldout"]) == 3
    assert np.max([row["abs_error"] for row in mesh["heldout"]]) < 1e-4
    assert data["adjacent_grid_transfer"] == []
