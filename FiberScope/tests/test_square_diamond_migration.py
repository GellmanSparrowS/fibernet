"""Check app naming migration without any change of the historical geometry."""
import copy
import hashlib
import numpy as np
import pytest
from fslab import structure as app


def test_old_label_only_visible_as_explicit_migration(monkeypatch):
    monkeypatch.setattr(app, "CUSTOM_CELLS", {})
    assert "kagome" not in app.CELL_UNITS and "kagome" not in app.BASE_UNIT_KEYS
    assert "square_diamond" in app.BASE_UNIT_KEYS
    assert app.unit_display("square_diamond", "en") == "Square-diamond"
    assert app.unit_display("square_diamond", "zh") == "方框菱形"
    for key in ("kagome", "Kagome"):
        assert app.resolve_unit(key) == (
            "square_diamond", "legacy:kagome->square_diamond (not standard Kagome)")
        with pytest.raises(ValueError, match="Obsolete APP Kagome"):
            app.StructureFactory(unit=key, grid_x=1, grid_y=1).build()


@pytest.mark.parametrize("key", ["kagome", "square_diamond"])
def test_ambiguous_custom_old_key_not_silently_substituted(monkeypatch,key):
    saved = {key: {"nodes": [[0.,0.],[1.,0.]],"edges":[[0,1]]}}
    before = copy.deepcopy(saved)
    monkeypatch.setattr(app, "CUSTOM_CELLS", saved)
    with pytest.raises(ValueError, match="user-authored cell"):
        app.resolve_unit("kagome")
    assert saved == before


@pytest.mark.parametrize("topology,rule,counts", [
    ("legacy","translate",(61,72)),
    ("legacy","checker_mirror",(61,72)),
    ("topnet26","translate",(106,138)),
    ("topnet26","checker_mirror",(106,138)),
])
def test_renamed_exact_geometry_matches_explicit_historical_cell(monkeypatch,topology,rule,counts):
    old = {"nodes":[[0.,0.],[1.,0.],[1.,1.],[0.,1.],[.5,0.],[1.,.5],[.5,1.],[0.,.5]],
           "edges":[[0,4],[4,1],[1,5],[5,2],[2,6],[6,3],[3,7],[7,0],[4,5],[5,6],[6,7],[7,4]]}
    monkeypatch.setattr(app, "CUSTOM_CELLS", {"historical_compare":old})
    params = dict(grid_x=2,grid_y=1,n_pts_per_side=2,topology=topology,expansion_rule=rule,
                  line_displacements=[[.01,-.02],[-.01,.03]])
    actual = app.StructureFactory(unit="square_diamond",**params).build()
    expected = app.StructureFactory(unit="historical_compare",**params).build()
    assert (actual.num_nodes, actual.num_edges) == counts
    np.testing.assert_array_equal(actual.node_positions(), expected.node_positions())
    np.testing.assert_array_equal(actual.edge_array(), expected.edge_array())
    ids = actual.metadata["generator_identity"]
    assert ids["visible_unit"] == "square_diamond"
    assert ids["physical_family"] == "square_diamond"
    assert ids["cell_geometry_sha256"] == expected.metadata["generator_identity"]["cell_geometry_sha256"]
