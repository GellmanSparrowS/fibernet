import json
import multiprocessing as mp
import os

import numpy as np
import pytest

from fibernet.sim._ge_checkpoint_journal import ContinuationJournal
from fibernet.sim import _ge_checkpoint_journal as owner

FINGERPRINT='a'*64
def journal(path, fingerprint=FINGERPRINT):
    return ContinuationJournal(path, fingerprint, 5, 4)


def state(t):
    return np.arange(5, dtype=float)*t


def accept(j, value):
    t,_=j.pending[0]
    j.save(j.pending[1:], j.record["refinements"], 0, 0, state=state(value),
           fraction=t, work=2*t, energy=t*t)


def test_split_accept_reopen(tmp_path):
    folder=tmp_path/"history"
    with journal(folder).open() as j:
        pending=[(.125,1),(.25,1)]+j.pending[1:]
        j.save(pending, 1, 0, 1)
        # Counters cannot be rolled back.
        with pytest.raises(ValueError,match="transition"): accept(j, .125)
        t,_=j.pending[0]
        j.save(j.pending[1:],1,0,1,state=state(t),fraction=t,work=2*t,energy=t*t)
    with journal(folder).open() as j:
        assert len(j.accepted)==1 and j.pending[0]==(.25,1)
        np.testing.assert_array_equal(j.load(0), state(.125))
        while j.pending:
            t,_=j.pending[0]
            j.save(j.pending[1:],1,0,1,state=state(t),fraction=t,work=2*t,energy=t*t)
    with journal(folder).open() as j:
        assert not j.pending and len(j.accepted)==5
        np.testing.assert_array_equal(j.load(-1),state(1.))


def test_interrupted_manifest_write(tmp_path, monkeypatch):
    folder=tmp_path/"history"
    original=owner._atomic_write
    def interrupt(path,data):
        if path.name=="manifest.json":
            raise RuntimeError("interrupted manifest")
        original(path,data)
    with journal(folder).open() as j:
        monkeypatch.setattr(owner,"_atomic_write",interrupt)
        with pytest.raises(RuntimeError): accept(j,.25)
    monkeypatch.setattr(owner,"_atomic_write",original)
    with journal(folder).open() as j:
        assert not j.accepted and j.pending[0]==(.25,0)
        accept(j,.25)
        np.testing.assert_array_equal(j.load(0),state(.25))


def test_corrupt_state_and_fingerprint(tmp_path):
    folder=tmp_path/"history"
    with journal(folder).open() as j: accept(j,.25)
    with pytest.raises(ValueError,match="fingerprint"):
        with journal(folder, "b"*64).open(): pass
    f=next(folder.glob("state-*.bin"))
    raw=bytearray(f.read_bytes());raw[0]^=1;f.write_bytes(raw)
    with journal(folder).open() as j:
        with pytest.raises(ValueError,match="checksum"):j.load(0)


def test_wrong_manifest_shape_and_unknown_folder(tmp_path):
    folder=tmp_path/"history"
    folder.mkdir()
    (folder/"unrelated.txt").write_text("do not touch")
    with pytest.raises(ValueError,match="not empty"):
        with journal(folder).open():pass
    assert (folder/"unrelated.txt").read_text()=="do not touch"
    second=tmp_path/"second"
    with journal(second).open():pass
    p=second/"manifest.json"
    data=json.loads(p.read_text());data["pending"][0][1]=1;p.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="depth"):
        with journal(second).open():pass


def _hold_and_die(directory, ready):
    with journal(directory).open() as j:
        accept(j,.25)
        ready.set()
        # Let parent test single-writer admission, then terminate externally.
        import time
        time.sleep(60)


@pytest.mark.skipif(os.name not in ("posix","nt"),reason="local lock backend")
def test_process_interruption_releases_lock(tmp_path):
    folder=tmp_path/"history"
    ctx=mp.get_context("spawn");ready=ctx.Event()
    p=ctx.Process(target=_hold_and_die,args=(folder,ready));p.start()
    try:
        assert ready.wait(10)
        with pytest.raises(ValueError,match="writer"):
            with journal(folder).open():pass
    finally:
        p.terminate();p.join(10)
    with journal(folder).open() as j:
        assert len(j.accepted)==1 and j.pending[0]==(.5,0)
        np.testing.assert_array_equal(j.load(0),state(.25))


def _kill_during_first_manifest(directory):
    original=owner.os.replace
    def die(src,dst):
        if str(dst).endswith("manifest.json"):
            os._exit(97)
        original(src,dst)
    owner.os.replace=die
    with journal(directory).open():pass


def test_initialization_crash_recovers_only_owned_temp(tmp_path):
    folder=tmp_path/"owned"
    ctx=mp.get_context("spawn")
    p=ctx.Process(target=_kill_during_first_manifest,args=(folder,))
    p.start();p.join(10)
    assert p.exitcode==97
    assert list(folder.glob(".fibernet-ge-tmp-*"))
    with journal(folder).open() as j:
        assert j.pending[0]==(.25,0) and not j.accepted
        assert not list(folder.glob(".fibernet-ge-tmp-*"))
    unknown=tmp_path/"unrelated"
    unknown.mkdir()
    f=unknown/".fibernet-ge-tmp-12345678"
    f.write_bytes(b"foreign")
    with pytest.raises(ValueError,match="not empty"):
        with journal(unknown).open():pass
    assert f.read_bytes()==b"foreign"
