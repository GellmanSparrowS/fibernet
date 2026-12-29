"""NumPy-only structural descriptors and three-target surrogate MLP."""
import numpy as np
from fibernet.utils._data_validation import reject_masked

def light_features(pos, edges):
    """Pure-numpy structural descriptors (~14-dim, millisecond cost)."""
    reject_masked(pos, "positions")
    reject_masked(edges, "edges")
    pos = np.asarray(pos, float)
    raw_edges = np.asarray(edges)
    if (pos.ndim != 2 or pos.shape[1] < 2 or len(pos) < 2 or
            not np.isfinite(pos).all() or
            raw_edges.ndim != 2 or raw_edges.shape[1] < 2 or
            not len(raw_edges) or
            not np.issubdtype(raw_edges.dtype, np.integer)):
        raise ValueError('features require finite nodes and integer edges')
    pos = pos[:, :2]
    edges = np.asarray(raw_edges[:, :2], int)
    if (edges.min() < 0 or edges.max() >= len(pos) or
            np.any(edges[:, 0] == edges[:, 1])):
        raise ValueError('feature edges contain invalid node indices')
    n_nodes = pos.shape[0]
    n_edges = edges.shape[0]
    d = pos[edges[:, 1]] - pos[edges[:, 0]]
    lens = np.linalg.norm(d, axis=1)
    lm = float(lens.mean())
    ls = float(lens.std())
    cv = ls / max(lm, 1e-9)
    # orientation entropy: edge angles (axial, mod pi) in 12 bins
    ang = np.arctan2(d[:, 1], d[:, 0]) % np.pi
    hist, _ = np.histogram(ang, bins=12, range=(0.0, np.pi))
    p = hist / max(n_edges, 1)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(12.0))
    # degree distribution
    deg = np.bincount(edges.ravel(), minlength=n_nodes)
    d2 = float((deg == 2).mean())
    d3 = float((deg == 3).mean())
    d4 = float((deg == 4).mean())
    do = float(max(0.0, 1.0 - d2 - d3 - d4))
    c = pos - pos.mean(axis=0)
    rg = float(np.sqrt((c ** 2).sum(axis=1).mean()))
    span = np.ptp(pos, axis=0)
    diag = max(float(np.hypot(span[0], span[1])), 1e-9)
    aspect = span[0] / max(span[1], 1e-9)
    return np.array([
        lm, ls, cv, ent,            # edge-length stats + orientation entropy
        d2, d3, d4, do,             # degree distribution
        rg / diag,                  # radius of gyration (normalized)
        n_nodes / 1000.0, n_edges / 1000.0, n_edges / max(n_nodes, 1),
        aspect, lm / diag,
    ], dtype=np.float64)


class MLP:
    """Numpy MLP regressor: (d, hidden, 3), tanh hidden, linear output."""

    def __init__(self, hidden=32, seed=0):
        self.hidden = int(hidden)
        self.rng = np.random.default_rng(seed)
        self.W1 = self.b1 = self.W2 = self.b2 = None
        self.x_mean = self.x_std = self.y_mean = self.y_std = None

    def _init_weights(self, d):
        h = self.hidden
        self.W1 = self.rng.normal(0.0, np.sqrt(2.0 / (d + h)), (d, h))
        self.b1 = np.zeros(h)
        self.W2 = self.rng.normal(0.0, np.sqrt(2.0 / (h + 3)), (h, 3))
        self.b2 = np.zeros(3)

    def _forward(self, Xn):
        H = np.tanh(Xn @ self.W1 + self.b1)
        return H, H @ self.W2 + self.b2

    def train(self, X, Y, lr=1e-3, epochs=200, batch=16, val_frac=0.2,
              patience=15, min_delta=1e-4, epoch_cb=None, stop_cb=None, *,
              validation_indices=None):
        """Adam training with standardized I/O and early stopping on val MSE.

        Returns a history dict (train/val loss lists, epochs_run,
        best_epoch, early_stopped); best weights are restored at the end.
        Fresh instances with the same seed use the same holdout regardless
        of hidden width. With the default row split, a zero fraction or fewer
        than five rows disables validation; otherwise at least two rows remain
        in each partition. ``validation_indices`` explicitly selects validation rows; its complement
        is the training set. Callers must keep related source networks together.
        Validation is for model selection, not an untouched final test set.
        """
        reject_masked(X, "X")
        reject_masked(Y, "Y")
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        n, d = X.shape
        if not np.isfinite(val_frac) or not 0 <= val_frac < 1:
            raise ValueError('val_frac must be finite and in [0, 1)')
        explicit = (_partition_validation_indices(n, validation_indices)
                    if validation_indices is not None else None)
        # Split before initialization consumes a width-dependent amount of RNG.
        idx = self.rng.permutation(n)
        if explicit is None:
            nv = max(2, min(n - 2, int(n * val_frac))) if n >= 5 and val_frac > 0 else 0
            vi, ti = idx[:nv], idx[nv:]
        else:
            ti, vi = explicit
            nv = len(vi)
        self.val_indices, self.train_indices = vi, ti
        if self.W1 is None or self.W1.shape[0] != d:
            self._init_weights(d)
        self.x_mean = X[ti].mean(axis=0)
        self.x_std = X[ti].std(axis=0)
        self.x_std[self.x_std < 1e-12] = 1.0
        self.y_mean = Y[ti].mean(axis=0)
        self.y_std = Y[ti].std(axis=0)
        self.y_std[self.y_std < 1e-12] = 1.0
        Xn = (X - self.x_mean) / self.x_std
        Yn = (Y - self.y_mean) / self.y_std
        if len(ti) == 0:
            ti = idx

        def mse(sel):
            _, out = self._forward(Xn[sel])
            return float(((out - Yn[sel]) ** 2).mean())

        state = {k: (np.zeros_like(p), np.zeros_like(p)) for k, p in
                 (('W1', self.W1), ('b1', self.b1),
                  ('W2', self.W2), ('b2', self.b2))}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = 0

        def step(name, grad):
            m, v = state[name]
            m[:] = beta1 * m + (1.0 - beta1) * grad
            v[:] = beta2 * v + (1.0 - beta2) * grad * grad
            return lr * (m / (1.0 - beta1 ** t)) / \
                (np.sqrt(v / (1.0 - beta2 ** t)) + eps)

        hist_tr, hist_va = [], []
        best, best_epoch, bad, best_w = np.inf, 0, 0, None
        for ep in range(1, int(epochs) + 1):
            if stop_cb is not None and stop_cb():
                break
            order = self.rng.permutation(len(ti))
            for s0 in range(0, len(order), int(batch)):
                bidx = ti[order[s0:s0 + int(batch)]]
                t += 1
                H, out = self._forward(Xn[bidx])
                err = 2.0 * (out - Yn[bidx]) / out.size
                gW2 = H.T @ err
                gb2 = err.sum(axis=0)
                dH = (err @ self.W2.T) * (1.0 - H ** 2)
                gW1 = Xn[bidx].T @ dH
                gb1 = dH.sum(axis=0)
                self.W2 -= step('W2', gW2)
                self.b2 -= step('b2', gb2)
                self.W1 -= step('W1', gW1)
                self.b1 -= step('b1', gb1)
            tr = mse(ti)
            va = mse(vi) if nv else tr
            hist_tr.append(tr)
            hist_va.append(va)
            if epoch_cb is not None:
                epoch_cb(ep, tr, va)
            if va < best - min_delta:
                best, best_epoch, bad = va, ep, 0
                best_w = (self.W1.copy(), self.b1.copy(),
                          self.W2.copy(), self.b2.copy())
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_w is not None:
            self.W1, self.b1, self.W2, self.b2 = best_w
        return {'train': hist_tr, 'val': hist_va,
                'epochs_run': len(hist_tr), 'best_epoch': best_epoch,
                'early_stopped': bad >= patience}

    def predict(self, x):
        reject_masked(x, "x")
        x = np.asarray(x, float)
        single = (x.ndim == 1)
        Xn = (x - self.x_mean) / self.x_std
        if single:
            Xn = Xn[None, :]
        _, out = self._forward(Xn)
        out = out * self.y_std + self.y_mean
        return out[0] if single else out


def r2_score(y_true, y_pred):
    """Uniform-average per-output R²; constant or singleton targets are undefined.

    A single column and a vector represent the same scalar-output samples.
    Other mismatched shapes are rejected rather than broadcast.
    """
    reject_masked(y_true, "y_true")
    reject_masked(y_pred, "y_pred")
    a = np.asarray(y_true, float)
    b = np.asarray(y_pred, float)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if (a.ndim != 2 or a.shape != b.shape or not a.size or
            not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("R² requires matching finite sample/output arrays")
    if len(a) < 2 or np.any(np.all(a == a[:1], axis=0)):
        return float('nan')
    # Translate both observations and predictions by the SAME reference
    # before scaling. Scaling a large common offset first can round away
    # the physically relevant variations even if the scores are representable.
    a = a.astype(np.longdouble)
    b = b.astype(np.longdouble)
    scores = []
    for col in range(a.shape[1]):
        target, prediction = a[:, col], b[:, col]
        origin = target[0]
        with np.errstate(over="ignore", invalid="ignore"):
            at, bt = target - origin, prediction - origin
        if not np.isfinite(at).all() or not np.isfinite(bt).all():
            # Windows longdouble may have only binary64 range. Opposite-sign
            # values can overflow on subtraction; prescale only in this case.
            # A common factor of two is exact for normal binary inputs
            # and avoids offset-dependent rounding from arbitrary prescaling.
            at, bt = target * 0.5, prediction * 0.5
            origin = at[0]
            at, bt = at - origin, bt - origin
        scale = max(np.max(np.abs(at)), np.max(np.abs(bt)))
        if not scale:
            raise ValueError("R² target variance is below computation precision")
        at, bt = at / scale, bt / scale
        centered = at - at.mean()
        ss_tot = np.sum(centered ** 2)
        ss_res = np.sum((at - bt) ** 2)
        if not ss_tot:
            raise ValueError("R² target variance is below computation precision")
        with np.errstate(over="ignore", invalid="ignore"):
            scores.append(1 - ss_res / ss_tot)
    # Average before summing to avoid unnecessary overflow of a finite mean.
    score = float(np.sum(np.asarray(scores) / len(scores)))
    if not np.isfinite(score):
        raise ValueError("R² is outside the representable numeric range")
    return score


def _partition_validation_indices(n_rows, validation_indices):
    """Validate explicit validation rows and return detached train/val arrays."""
    if np.ma.isMaskedArray(validation_indices):
        raise ValueError('validation_indices must not be masked')
    if not isinstance(validation_indices, (list, tuple, np.ndarray)):
        raise ValueError('validation_indices must be a list, tuple or 1-D array')
    if isinstance(validation_indices, np.ndarray) and validation_indices.ndim != 1:
        raise ValueError('validation_indices must be one-dimensional')
    values = list(validation_indices)
    if any(isinstance(i, (bool, np.bool_, np.timedelta64)) or not isinstance(i, (int, np.integer))
           for i in values):
        raise ValueError('validation_indices must contain integers, not booleans')
    if any(i < 0 or i >= n_rows for i in values):
        raise ValueError('validation_indices out of range')
    if len(set(values)) != len(values):
        raise ValueError('validation_indices must be unique')
    if len(values) < 2 or n_rows - len(values) < 2:
        raise ValueError('explicit validation requires at least two rows per partition')
    selected = set(values)
    train = np.array([i for i in range(n_rows) if i not in selected], dtype=np.intp)
    val = np.array(values, dtype=np.intp)
    return train, val
