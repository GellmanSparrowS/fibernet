"""Optional large finite electrode algebra, with numerical dual diagnostics.

Uses the finite transport owner's graph, conductance and Dirichlet assembly.
No change to the default direct solver or its validation contract.
"""
from inspect import signature
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.sparse.linalg import cg, spsolve

MAX_NODES = 288000
MAX_EDGES = 1100000
MAX_CONTRAST = 1e4
MAX_ITERATIONS = 400
MAX_COMPLEXITY = 5.
MAX_HIERARCHY_ENTRIES = 20_000_000
DUAL_TOL = 1e-8


def require_amg():
    try:
        import pyamg
    except ImportError as exc:
        raise ImportError("finite transport solver='amg-cg' requires FiberNet[solid-iterative]") from exc
    return pyamg


def admit_size(n, e):
    if n > MAX_NODES or e > MAX_EDGES:
        raise ValueError('finite iterative transport resource limit')


def admit(n, g):
    admit_size(n, len(g))
    positive = g[g > 0]
    if len(positive) and (positive.min() < 1e-100 or positive.max() > 1e100 or
                          positive.max()/positive.min() > MAX_CONTRAST):
        raise ValueError('finite iterative transport conductance scale or contrast limit')


def _solve_block(A, b, provider):
    A = A.tocsr()
    d = 1 / np.sqrt(A.diagonal())
    K = (diags(d) @ A @ diags(d)).tocsr()
    if not np.isfinite(K.data).all() or not np.isfinite(d).all() or np.any(d <= 0):
        raise ValueError('unresolved finite iterative transport diagonal scaling')
    scaled = d*b
    if not np.isfinite(scaled).all() or np.any((b != 0.) & (scaled == 0.)):
        raise ValueError('unresolved finite iterative transport load scaling')
    if not np.any(scaled):
        return np.zeros_like(b), dict(method='exact-zero', iterations=0, operator_complexity=1., hierarchy_entries=0)
    pre = provider.smoothed_aggregation_solver(K, B=(1/d)[:, None], symmetry='symmetric',
        max_coarse=40, max_levels=12,
        presmoother=('gauss_seidel', {'sweep': 'symmetric'}),
        postsmoother=('gauss_seidel', {'sweep': 'symmetric'}))
    complexity = float(pre.operator_complexity())
    entries = sum(level.A.nnz + getattr(level, 'P', csr_matrix((0,0))).nnz +
                  getattr(level, 'R', csr_matrix((0,0))).nnz for level in pre.levels)
    if not 1 <= complexity <= MAX_COMPLEXITY or entries > MAX_HIERARCHY_ENTRIES:
        raise ValueError('finite iterative transport preconditioner resource limit')
    M = pre.aspreconditioner()
    keyword = 'rtol' if 'rtol' in signature(cg).parameters else 'tol'
    iterations = [0]
    def count(_):
        iterations[0] += 1
    def correction(rhs, tolerance, limit):
        scale = float(np.max(abs(rhs), initial=0.))
        if not np.isfinite(scale):
            raise ValueError('unresolved finite iterative transport load')
        if scale == 0.:
            return np.zeros_like(rhs)
        normalized = rhs/scale
        if np.any((rhs != 0.) & (normalized == 0.)):
            raise ValueError('unresolved finite iterative transport load scaling')
        z, status = cg(K, normalized, M=M, atol=0., maxiter=limit, callback=count,
                       **{keyword: tolerance})
        x = d*(z*scale)
        if status or not np.isfinite(x).all() or np.any((z != 0.) & (x == 0.)):
            raise ValueError('unresolved finite iterative transport CG')
        return x
    x = correction(scaled, 1e-13, MAX_ITERATIONS)
    for _ in range(2):
        residual = b-A@x
        x += correction(d*residual, 1e-5, 100)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite finite iterative transport solution')
    return x, dict(method='amg-cg', iterations=iterations[0], operator_complexity=complexity, hierarchy_entries=int(entries))


def solve(A, b, provider):
    # Elimination of prescribed nodes can disconnect algebraic blocks within
    # one physical component. Normalize and solve them independently so a
    # large electrode load cannot determine a tiny separate block's accuracy.
    A = A.tocsr()
    if np.any(A.data == 0.):
        A = A.copy()
        A.eliminate_zeros()
    count, labels = connected_components(A, directed=False)
    if count == 1:
        return _solve_block(A, b, provider)
    sizes = np.bincount(labels, minlength=count)
    singles = sizes[labels] == 1
    result = np.zeros_like(b)
    result[singles] = b[singles]/A.diagonal()[singles]
    members = np.argsort(labels, kind='stable')
    offsets = np.r_[0,np.cumsum(sizes)]
    aggregate = dict(method='blockwise', iterations=0, operator_complexity=1., hierarchy_entries=0,
                     free_blocks=int(count), singleton_blocks=int(singles.sum()),
                     small_direct_blocks=0, amg_blocks=0, exact_zero_blocks=0)
    for block in np.flatnonzero(sizes > 1):
        ids = members[offsets[block]:offsets[block+1]]
        Q = A[ids,:][:,ids]
        if len(ids) <= 32:
            result[ids] = spsolve(Q.tocsc(), b[ids], use_umfpack=False)
            aggregate['small_direct_blocks'] += 1
        else:
            x, diag = _solve_block(Q, b[ids], provider)
            result[ids] = x
            aggregate['iterations'] += diag['iterations']
            aggregate['amg_blocks' if diag['method']=='amg-cg' else 'exact_zero_blocks'] += 1
            aggregate['operator_complexity'] = max(aggregate['operator_complexity'],diag['operator_complexity'])
            aggregate['hierarchy_entries'] = max(aggregate['hierarchy_entries'],diag['hierarchy_entries'])
    if not np.isfinite(result).all():
        raise ValueError('nonfinite finite iterative transport block solution')
    return result, aggregate


def dual_diagnostics(conn, g, v, q, power, injection, fixed, labels, node_limits, component_count):
    """Route each free-node residual to an electrode along an active tree.

    The squared current correction over conductance is a numerical energy-gap
    diagnostic; verify the corrected KCL and energy identity independently.
    This is not a rigorous floating-point bound on each voltage/current.
    """
    n = len(v)
    active = np.flatnonzero(g > 0.)
    a,b = conn[active].T
    roots = np.flatnonzero(fixed)
    row = np.r_[a,b,np.full(len(roots),n),roots]
    col = np.r_[b,a,roots,np.full(len(roots),n)]
    adj = coo_matrix((np.ones(len(row),dtype=np.int32),(row,col)),shape=(n+1,n+1)).tocsr()
    order,parent = breadth_first_order(adj,n,directed=False,return_predecessors=True)
    if len(order) != n+1:
        raise ValueError('unresolved finite iterative transport dual tree')
    child = order[1:].astype(np.int64); child = child[~fixed[child]]; p = parent[child].astype(np.int64)
    # Parallel members remain distinct; use the strongest active member for
    # each tree link. Stable input ordering breaks equal-conductance ties.
    key = np.minimum(a,b)*n + np.maximum(a,b)
    perm = np.lexsort((-g[active], key)); target = np.minimum(child,p)*n + np.maximum(child,p)
    ix = np.searchsorted(key[perm], target)
    if np.any(ix >= len(perm)):
        raise ValueError('unresolved finite iterative transport dual tree edge')
    route = perm[ix]
    if np.any(key[route] != target):
        raise ValueError('unresolved finite iterative transport dual tree edge')
    e = active[route]; sign = np.where(conn[e,0] == child,1.,-1.)
    pending = injection.copy(); delta = np.zeros(len(g))
    for j,k,l,s in zip(child[::-1],p[::-1],e[::-1],sign[::-1]):
        delta[l] = -pending[j]*s
        pending[k] += pending[j]
    y = q+delta
    f = conn[:,0]; t = conn[:,1]
    inj = np.bincount(f,weights=y,minlength=n)-np.bincount(t,weights=y,minlength=n)
    if not np.isfinite(inj).all() or np.any(abs(inj[~fixed]) > node_limits[~fixed]):
        raise ValueError('unresolved finite iterative transport dual KCL')
    gaps = np.zeros(len(g)); energies = np.zeros(len(g))
    gaps[active] = (delta[active]/g[active])*delta[active]
    energies[active] = (y[active]/g[active])*y[active]
    if not (np.isfinite(gaps).all() and np.isfinite(energies).all()):
        raise ValueError('unresolved finite iterative transport dual energy')
    component_power = np.bincount(labels[f[active]],weights=power[active],minlength=component_count)
    gap = np.bincount(labels[f[active]],weights=gaps[active],minlength=component_count)
    dual_energy = np.bincount(labels[f[active]],weights=energies[active],minlength=component_count)
    references = np.zeros(component_count)
    references[labels[roots]] = v[roots]
    work = np.bincount(labels[roots],weights=(v[roots]-references[labels[roots]])*inj[roots],minlength=component_count)
    lower = 2*work-dual_energy
    driven = component_power > 0.
    if np.any((~driven)&((gap != 0.)|(lower != 0.))):
        raise ValueError('unresolved finite iterative transport zero-power dual')
    rel = gap[driven]/component_power[driven]
    identity = abs(component_power[driven]-lower[driven]-gap[driven])/component_power[driven]
    if not np.isfinite(rel).all() or not np.isfinite(identity).all() or np.any(rel > DUAL_TOL) or np.any(identity > DUAL_TOL):
        raise ValueError('unresolved finite iterative transport dual energy gap')
    return dict(max_component_gap_relative=float(np.max(rel,initial=0.)),
                max_component_energy_identity_relative=float(np.max(identity,initial=0.)),
                max_free_current_residual_A=float(np.max(abs(inj[~fixed]),initial=0.)),
                scope='numerical component energy and KCL diagnostics, not pointwise forward bounds')
