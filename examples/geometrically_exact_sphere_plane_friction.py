"""Use public GE beam poses to verify a sphere against a fixed rigid plane.

An ideal rigid sphere is attached to a clamped elastic cantilever tip. This is
a synthetic, quasi-static boundary example: the plane normal is prescribed,
the sphere is the only permitted contact, and neither impact nor general
fiber contact is modeled. The relative rotation increment is the principal
world-frame logarithm; the small-step guard is not a convergence certificate.
All dimensional values are SI; 2D forces use a single circular Coulomb bound.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import root
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d
R = 0.0005
L = 0.008
H = 1e-07
RB = 0.0001
EU = 1000000000.0
FU, UU = (0.0001, 1e-06)
ARM = np.array([0.0, 0.0, -R])

# Principal world-frame increment; only the plane tangent part does work.
def _surface_increment(b, a):
    w = Rotation.from_matrix(b['Q'] @ a['Q'].T).as_rotvec()
    return (b['u'] - a['u'] + np.cross(w, ARM))[:2]

# Parallel traction also solves the angular equation but would create energy.
def _verify_slide(residual, traction, slip):
    if not np.all(np.isfinite(residual)) or np.linalg.norm(residual) > 1e-07 or (not float(traction @ slip) < 0.0):
        raise RuntimeError('no resolved dissipative Coulomb sliding root')

def run(substeps=2, friction=0.38):
    """Return scalar checks and endpoint history for the synthetic load path."""
    if not isinstance(substeps, int) or substeps < 1:
        raise ValueError('substeps must be a positive integer')
    if not np.isfinite(friction) or friction < 0:
        raise ValueError('friction must be finite and nonnegative')
    div, mu, mesh = (substeps, friction, 4)
    g = StructureGraph(dimension=3)
    a = g.add_node([0, 0, R + H + L])
    b = g.add_node([0, 0, R + H])
    e = g.add_edge(a, b, radius=RB, material=Material(youngs_modulus=EU, poissons_ratio=0.3))
    calls = 0
    evaluated = {}

    def equilibrate(F, ft):
        nonlocal calls
        key = (*F, *ft)
        if key in evaluated:
            return dict(evaluated[key])
        calls += 1
        Ft = FU * ft
        FF = FU * F
        force = FF + Ft
        M = np.cross(ARM, Ft)
        s = solve_geometrically_exact_frame_3d(g, length_unit='m', fixed_node_ids=[a], forces_by_id={b: force}, moments_by_id={b: M}, subdivisions=mesh, load_steps=6)
        i = s.node_ids.index(b)
        u = s.displacements_m[i]
        j = s.node_ids.index(a)
        ferr = np.linalg.norm(s.reaction_forces_N[j] + force)
        merr = np.linalg.norm(s.reaction_moments_Nm[j] + M + np.cross(np.array([0, 0, -L]) + u, force))
        if not (ferr <= 1e-10 and merr <= 1e-12):
            raise RuntimeError('native force or surface moment does not balance')
        geo = s.edge_geometry[e]
        z = geo.centerline_nodes_relative_m[:, 2] + s.geometry_origin_m[2]
        # The arc lies in an ellipsoid with endpoint foci and its length as major diameter.
        dd = np.diff(geo.centerline_nodes_relative_m, axis=0)
        c = np.linalg.norm(dd, axis=1)
        arc = geo.deformed_segment_arc_lengths_m
        p = 64 * np.finfo(float).eps * np.maximum(arc, c)
        clear = np.min((z[1:] + z[:-1]) * 0.5 - 0.5 * np.sqrt(dd[:, 2] ** 2 + (np.maximum(arc - c, 0) + p) * (arc + c + p))) - RB
        if not np.isfinite(clear) or clear <= 0:
            raise RuntimeError('cannot exclude bare-beam contact with the plane')
        if s.node_rotation_matrices is None:
            raise RuntimeError('this example needs public nodal rotations')
        result = dict(u=u, Q=s.node_rotation_matrices[i], gap=H + u[2], U=s.strain_energy_J, F=FF, t=Ft[:2], N=Ft[2], clear=clear, ferr=ferr, merr=merr)
        evaluated[key] = result
        return dict(result)
    onset = EU * np.pi * RB ** 2 * H / L / FU
    preload = -(onset + 0.01)
    # The shear direction rotates across axes and reverses before unloading.
    path = np.array([[0, 0, 0], [0, 0, -onset], [0, 0, preload], [1, 0, preload], [1.4, 1.4, preload], [0, 3.2, preload], [-3.2, 0, preload], [0, -0.7, preload], [0, 0, preload], [0, 0, -onset], [0, 0, 0.0]])
    path[:, :2] *= 0.0022
    start = equilibrate(path[0], np.zeros(3))
    start['kind'] = 'open'
    rows = [start]
    W = D = 0.0
    losses = []
    maxspin = rect = 0.0
    counts = {}
    maxgap = bd = 0
    for f0, f1 in zip(path[:-1], path[1:]):
        for k in range(1, div + 1):
            F = f0 + (f1 - f0) * (k / div)
            prev = rows[-1]
            free = equilibrate(F, np.zeros(3))
            wrong = None
            if free['gap'] >= -2e-12:
                q = free
                kind = 'open'
            else:
                base = np.r_[prev['t'] / FU, max(prev['N'] / FU, -F[2] - onset)]

                def stick(x):
                    v = equilibrate(F, x)
                    return np.r_[_surface_increment(v, prev), 10 * v['gap']] / UU
                if mu:
                    fit = root(stick, base, tol=1e-07)
                    residual = stick(fit.x)
                    if not np.all(np.isfinite(residual)) or np.linalg.norm(residual) > 1e-07:
                        raise RuntimeError('unresolved stick trial')
                    T = fit.x[:2]
                    n = fit.x[2]
                else:
                    T = np.zeros(2)
                    n = base[2]
                cap = mu * n
                if n >= 0 and np.linalg.norm(T) <= cap + 1e-08 and mu:
                    q = equilibrate(F, fit.x)
                    kind = 'stick'
                else:
                    if np.max(abs(T)) <= cap < np.linalg.norm(T):
                        rect += 1
                        wrong = np.r_[FU * T, FU * cap]
                    if not mu:
                        f = root(lambda x: [equilibrate(F, np.r_[0.0, 0.0, x[0]])['gap'] / UU], [n], tol=1e-08)
                        q = equilibrate(F, np.r_[0.0, 0.0, f.x[0]])
                        kind = 'frictionless'
                    else:
                        angle = np.arctan2(T[1], T[0])

                        def slide(x):
                            nn, theta = x
                            w = np.array([np.cos(theta), np.sin(theta)])
                            q = equilibrate(F, np.r_[mu * nn * w, nn])
                            ds = _surface_increment(q, prev)
                            return (q, ds, np.r_[np.cross(np.r_[w, 0.0], np.r_[ds, 0.0])[2], 10 * q['gap']] / UU)
                        h = root(lambda x: slide(x)[2], [n, angle], tol=1e-08)
                        q, ds, res = slide(h.x)
                        _verify_slide(res, q['t'], ds)
                        kind = 'slide'
                        losses.append(-float(q['t'] @ ds))
                if not np.isfinite(q['N']) or q['N'] < 0 or abs(q['gap']) >= 3e-12:
                    raise RuntimeError('normal complementarity did not resolve')
                if np.linalg.norm(q['t']) > mu * q['N'] + 1e-12:
                    raise RuntimeError('traction outside the Coulomb disk')
            ds = _surface_increment(q, prev)
            q['ds'] = ds
            q['rectangle_false_stick'] = wrong
            # Endpoint dissipation and signed trapezoid work are distinct quantities.
            if kind == 'slide':
                D -= q['t'] @ ds
            W += 0.5 * ((q['F'] + prev['F']) @ (q['u'] - prev['u']))
            bd += -0.5 * ((q['t'] + prev['t']) @ ds)
            maxgap = max(maxgap, -q['gap'])
            q['kind'] = kind
            rows.append(q)
            counts[kind] = counts.get(kind, 0) + 1
            maxspin = max(maxspin, np.linalg.norm(Rotation.from_matrix(q['Q'] @ prev['Q'].T).as_rotvec()))
    if maxspin >= 0.05:
        raise RuntimeError('rotation increment too large; refine the load path')
    checks = dict(div=div, mu=mu, mesh=mesh, counts=counts, calls=calls, rect=rect, maxgap=maxgap, D=D, minloss=min(losses) if losses else 0.0, W=W, Dtrap=bd, closure=W - bd - rows[-1]['U'] + rows[0]['U'], minclear=min((q['clear'] for q in rows)), maxspin=maxspin, maxf=max((q['ferr'] for q in rows)), maxm=max((q['merr'] for q in rows)))
    return (checks, rows)
if __name__ == '__main__':
    checks, _ = run()
    print(f"states: {checks['counts']}")
    print(f"Coulomb dissipation: {checks['D']:.3e} J")
    print(f"independent work residual: {checks['closure']:.3e} J")
