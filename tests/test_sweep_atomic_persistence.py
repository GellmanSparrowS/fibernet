"""Atomic sweep checkpoints must not own or destroy nearby files."""
import json
import os

import pytest

from fibernet.ml.optimization import StructureSweeper


def _sweeper(path):
    return StructureSweeper(lambda p: {"mass": p["x"]},
                            {"x": [1]}, path, checkpoint_id="atomic-test")


def test_checkpoint_preserves_preexisting_neighbor(tmp_path):
    destination = tmp_path / "sweep.json"
    neighbor = tmp_path / "sweep.json.tmp"
    sentinel = b"unrelated bytes\x00\xff"
    neighbor.write_bytes(sentinel)
    sweep = _sweeper(destination)
    sweep.run(verbose=False)
    assert neighbor.read_bytes() == sentinel
    assert json.loads(destination.read_text())["results"][0]["mass"] == 1
    assert set(tmp_path.iterdir()) == {destination, neighbor}


@pytest.mark.parametrize("failure", ["serialize", "fsync", "replace"])
def test_checkpoint_failed_save_preserves_original_and_cleans_only_owned_temp(
        tmp_path, monkeypatch, failure):
    destination = tmp_path / "sweep.json"
    neighbor = tmp_path / "sweep.json.tmp"
    sentinel = b"unrelated bytes\x00\xff"
    neighbor.write_bytes(sentinel)

    sweep = _sweeper(destination)
    sweep.run(verbose=False)
    original = destination.read_bytes()
    sweep.results[0]["mass"] = 9.
    seen = []

    if failure == "serialize":
        def fail(obj, fh, **kw):
            seen.append(fh.name)
            fh.write('{"partial": ')
            raise OSError("serialization failed")
        monkeypatch.setattr(json, "dump", fail)
    elif failure == "fsync":
        def fail(fd):
            raise OSError("fsync failed")
        monkeypatch.setattr(os, "fsync", fail)
    else:
        def fail(src, dst):
            assert src.parent == destination.parent
            assert dst == destination and src != neighbor
            # Native replacement runs after complete, closed serialization.
            assert json.loads(src.read_text())["results"][0]["mass"] == 9.
            seen.append(src)
            raise OSError("replace failed")
        monkeypatch.setattr(os, "replace", fail)

    with pytest.raises(OSError, match="failed"):
        sweep._save_checkpoint()
    assert destination.read_bytes() == original
    assert neighbor.read_bytes() == sentinel
    assert set(tmp_path.iterdir()) == {destination, neighbor}
    for path in seen:
        from pathlib import Path
        assert not Path(path).exists()
