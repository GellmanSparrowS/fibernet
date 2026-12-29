"""Bounded, atomic continuation journal; private research candidate."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile

import numpy as np
from ._ge_checkpoint_partition import validate_partition

_SCHEMA = 1
_MAX_MANIFEST_BYTES = 1024 * 1024
_MAX_STATE_BYTES = 3 * 1024**3
_OWNER = b"FiberNet GE continuation journal v1\n"
_TEMP = re.compile(r"\.fibernet-ge-tmp-[a-z0-9_]{8}\Z")
_STATE = re.compile(r"state-([0-9a-f]{64})\.bin\Z")
_DIGEST = re.compile(r'[0-9a-f]{64}\Z')


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate continuation manifest key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("nonfinite continuation manifest number")


def _regular(path):
    mode = path.lstat().st_mode
    if not stat.S_ISREG(mode):
        raise ValueError("checkpoint entry must be a regular file")


def _atomic_write(path, data):
    # Unique temporary file on the same local filesystem; no partial target.
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".fibernet-ge-tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        if os.name == "posix":
            dfd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _mark_owner(f):
    f.seek(0)
    content = f.read(len(_OWNER)+1)
    incomplete = (content == b"\0" or (content != _OWNER and _OWNER.startswith(content)))
    if incomplete:
        if any(p.name != "writer.lock" for p in Path(f.name).parent.iterdir()):
            raise ValueError("checkpoint writer marker incomplete")
        f.seek(0)
        f.truncate()
        f.write(_OWNER)
        f.flush()
        os.fsync(f.fileno())
    elif content != _OWNER:
        raise ValueError("checkpoint writer marker mismatch")


@contextmanager
def _exclusive(directory):
    """Local advisory writer lock; automatically released on process exit."""
    lock = directory / "writer.lock"
    if lock.exists() or lock.is_symlink():
        _regular(lock)
    with lock.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0, os.SEEK_END)
            if f.tell() == 0:
                f.write(b"\0")
                f.flush()
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("checkpoint already has a writer") from exc
            try:
                _mark_owner(f)
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        elif os.name == "posix":
            import fcntl
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError("checkpoint already has a writer") from exc
            try:
                _mark_owner(f)
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        else:
            raise ValueError("unsupported checkpoint writer locking platform")


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


class ContinuationJournal:
    """One owned directory, one local writer, one binary state per accept.

    Manifest replacement is the commit point; an interrupted state write
    never becomes an accepted equilibrium. Metadata is bounded and all
    accepted states are replayed by the caller against the current physics.
    """

    def __init__(self, directory, fingerprint, n, steps):
        if (type(n) is not int or n < 1 or type(steps) is not int or not 4 <= steps <= 120
                or not isinstance(fingerprint, str) or not _DIGEST.fullmatch(fingerprint)):
            raise ValueError("invalid checkpoint admission")
        # Bound worst-case history storage before any solver state is written.
        if (5 * steps + 1) * n * 8 + 2 * _MAX_MANIFEST_BYTES + len(_OWNER) > _MAX_STATE_BYTES:
            raise ValueError("checkpoint state storage budget")
        self.directory = Path(directory)
        self.fingerprint = fingerprint
        self.n = n
        self.steps = steps
        self.manifest = self.directory / "manifest.json"
        self.record = None

    @contextmanager
    def open(self):
        self.directory.mkdir(exist_ok=True)
        if self.directory.is_symlink() or not self.directory.is_dir():
            raise ValueError("checkpoint directory must be an owned local directory")
        if not self.manifest.exists() and not self.manifest.is_symlink():
            if any(p.name != "writer.lock" for p in self.directory.iterdir()):
                # Initialization recovery is allowed only for a directory
                # explicitly marked by this journal before the temp write.
                lock = self.directory / "writer.lock"
                if not lock.is_file() or lock.is_symlink():
                    raise ValueError("checkpoint directory is not empty")
                with lock.open("rb") as marker:
                    if marker.read(len(_OWNER)+1) != _OWNER:
                        raise ValueError("checkpoint directory is not empty")
                if any(p.name != "writer.lock" and not _TEMP.fullmatch(p.name) for p in self.directory.iterdir()):
                    raise ValueError("checkpoint directory is not empty")
        with _exclusive(self.directory):
            if self.manifest.exists() or self.manifest.is_symlink():
                _regular(self.manifest)
                if self.manifest.stat().st_size > _MAX_MANIFEST_BYTES:
                    raise ValueError("checkpoint manifest budget")
                self.record = json.loads(self.manifest.read_text(encoding="utf-8"),
                                         object_pairs_hook=_unique_json,
                                         parse_constant=_reject_constant)
                self._validate(self.record)
                self._recover_files({rec["sha256"] for rec in self.accepted})
            else:
                # An interrupted initial manifest can leave a partial temp.
                self._recover_files(set(), initializing=True)
                record = dict(schema=_SCHEMA, fingerprint=self.fingerprint,
                              n=self.n, steps=self.steps, accepted=[],
                              pending=[[i/self.steps, 0] for i in range(1, self.steps+1)],
                              refinements=0, negative=0, rejected=0)
                self._publish(record)
            yield self

    def _recover_files(self, accepted, *, initializing=False):
        """Under the writer lock, remove only verified journal-owned orphans."""
        remove = []
        actual = 0
        max_temp = max(self.n*8, _MAX_MANIFEST_BYTES)
        for path in self.directory.iterdir():
            name = path.name
            if name in ("writer.lock", "manifest.json"):
                continue
            _regular(path)
            size = path.stat().st_size
            match = _STATE.fullmatch(name)
            if _TEMP.fullmatch(name):
                if size > max_temp:
                    raise ValueError("checkpoint temporary file budget")
                remove.append(path)
            elif match and not initializing:
                if size != self.n*8:
                    raise ValueError("checkpoint state size mismatch")
                if match.group(1) not in accepted:
                    if hashlib.sha256(path.read_bytes()).hexdigest() != match.group(1):
                        raise ValueError("uncommitted checkpoint state checksum mismatch")
                    remove.append(path)
                else:
                    actual += size
            else:
                raise ValueError("unrecognized checkpoint directory entry")
        if actual + self.n*8 + 2 * _MAX_MANIFEST_BYTES + len(_OWNER) > _MAX_STATE_BYTES:
            raise ValueError("checkpoint state storage budget")
        for path in remove:
            path.unlink()

    @property
    def accepted(self):
        return self.record["accepted"]

    @property
    def pending(self):
        return [(v[0], v[1]) for v in self.record["pending"]]

    def _validate(self, record):
        keys = {"schema", "fingerprint", "n", "steps", "accepted", "pending",
                "refinements", "negative", "rejected"}
        if not isinstance(record, dict) or set(record) != keys:
            raise ValueError("invalid checkpoint manifest")
        if (type(record["schema"]) is not int or record["schema"] != _SCHEMA
                or record["fingerprint"] != self.fingerprint
                or type(record["n"]) is not int or record["n"] != self.n
                or type(record["steps"]) is not int or record["steps"] != self.steps):
            raise ValueError("checkpoint fingerprint or schema mismatch")
        for name in ("refinements", "negative", "rejected"):
            if type(record[name]) is not int or not 0 <= record[name] <= 10**8:
                raise ValueError("invalid checkpoint counters")
        accepted, pending = record["accepted"], record["pending"]
        if not isinstance(accepted, list) or not isinstance(pending, list):
            raise ValueError("invalid checkpoint path")
        if len(accepted) + len(pending) > 5 * self.steps:
            raise ValueError("checkpoint path budget")
        for rec in accepted:
            if (not isinstance(rec, dict) or set(rec) != {"fraction","work","energy","sha256"}
                    or any(not _finite(rec[k]) for k in ("fraction","work","energy"))
                    or rec["energy"] <= 0 or not isinstance(rec["sha256"], str)
                    or not _DIGEST.fullmatch(rec["sha256"])):
                raise ValueError("invalid checkpoint accepted state")
        for item in pending:
            if (not isinstance(item, list) or len(item) != 2 or not _finite(item[0])
                    or type(item[1]) is not int):
                raise ValueError("invalid checkpoint pending state")
        validate_partition([rec["fraction"] for rec in accepted],
                           np.array(pending, dtype=float).reshape(-1,2),
                           record["refinements"], self.steps)

    def _publish(self, record):
        self._validate(record)
        data = json.dumps(record, sort_keys=True, separators=(",",":"),
                          allow_nan=False).encode("utf-8")
        if len(data) > _MAX_MANIFEST_BYTES:
            raise ValueError("checkpoint manifest budget")
        _atomic_write(self.manifest, data)
        self.record = record

    def _state_file(self, digest):
        return self.directory / ("state-" + digest + ".bin")

    def load(self, index):
        rec = self.accepted[index]
        path = self._state_file(rec["sha256"])
        _regular(path)
        if path.stat().st_size != self.n * 8:
            raise ValueError("checkpoint state size mismatch")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != rec["sha256"]:
            raise ValueError("checkpoint state checksum mismatch")
        state = np.frombuffer(raw, dtype="<f8").astype(np.float64, copy=True)
        if not np.isfinite(state).all():
            raise ValueError("nonfinite checkpoint state")
        return state

    def save(self, pending, refinements, negative, rejected, *, state=None,
             fraction=None, work=None, energy=None):
        # A split modifies only pending targets and counters; no state file
        # is written. Accepted states are immutable and content addressed.
        record = dict(self.record, pending=[[float(t), int(d)] for t,d in pending],
                      refinements=int(refinements), negative=int(negative),
                      rejected=int(rejected))
        old = self.pending
        if not old or record["negative"] < self.record["negative"] or record["rejected"] < self.record["rejected"]:
            raise ValueError("invalid continuation checkpoint transition")
        target, depth = old[0]
        if state is None:
            last = self.accepted[-1]["fraction"] if self.accepted else 0.
            expected = [[.5*(last+target), depth+1], [target, depth+1]]
            expected += [[t,d] for t,d in old[1:]]
            if record["pending"] != expected or record["refinements"] != self.record["refinements"]+1:
                raise ValueError("invalid checkpoint split transition")
        else:
            if (fraction != target or record["pending"] != [[t,d] for t,d in old[1:]]
                    or record["refinements"] != self.record["refinements"]):
                raise ValueError("invalid checkpoint accept transition")
            a = np.asarray(state)
            if a.shape != (self.n,) or a.dtype != np.float64 or not np.isfinite(a).all():
                raise ValueError("invalid accepted checkpoint state")
            raw = a.astype("<f8", copy=False).tobytes()
            digest = hashlib.sha256(raw).hexdigest()
            rec = dict(fraction=float(fraction), work=float(work), energy=float(energy),
                       sha256=digest)
            record["accepted"] = self.accepted + [rec]
            # Validate the path before writing any state bytes.
            self._validate(record)
            path = self._state_file(digest)
            if path.exists() or path.is_symlink():
                _regular(path)
                if path.stat().st_size != len(raw) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError("existing checkpoint state mismatch")
            else:
                _atomic_write(path, raw)
        self._publish(record)
