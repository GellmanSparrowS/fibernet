"""Synthetic measurement design for material identification, not experimental calibration.

Run from the repository with:
    python examples/periodic_axial_measurement_design.py --realizations 3

Uses the sibling periodic axial hyperelastic example. Known geometry, one
unknown material population, and eight scalar readouts per design: six
shared macro stresses plus either two member forces or two diameter ratios.
Each force or diameter is measured at the same bar and loading state. Diameter
assumes homogeneous free lateral contraction; no real metrology is modeled.
Assumed standard deviations: 25 Pa, 0.18 mN, and 0.002 diameter ratio.
The diameter noise is 0.2% of the initial diameter, not an instrument claim.
"""
from argparse import ArgumentParser
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

if __package__:
    from .periodic_axial_hyperelastic import Material, Network, StructureGraph, frame, free_lateral_batch
else:
    from periodic_axial_hyperelastic import Material, Network, StructureGraph, frame, free_lateral_batch


AXIAL = np.diag([1., .38, .28])  # diagonal prescribed F, not a free-lateral macro test
MIXED = np.array([[.73, .21, .08], [.21, 1., -.10], [.08, -.10, .61]])
HOLDOUT = np.array([[.83, -.18, .14], [-.18, .59, .11], [.14, .11, 1.]])
MODES = {"A": AXIAL, "M": MIXED, "H": HOLDOUT}
NOISE = {"Pxx":25., "Pzz":25., "Pxz":25., "f1":.00018, "f7":.00018, "d1":.002, "d7":.002}
SCALE = np.array([.20, .15, .50])  # [log E, nu, log Jm] scales for sensitivity
PRIOR = np.array([np.log(48e6), .30, np.log(.68)])
TRUTH = np.array([np.log(52e6), .27, np.log(.55)])
BOUNDS = ([np.log(32e6), .06, np.log(.32)], [np.log(75e6), .46, np.log(1.8)])


def readouts():
    common = tuple(("A", a, "Pxx") for a in (.065,.145,.225,.30)) + (
        ("M", .145, "Pzz"), ("M", .225, "Pzz"),
    )
    force = common + (("M", .145, "f1"), ("M", .30, "f7"))
    diameter = common + (("M", .145, "d1"), ("M", .30, "d7"))
    return force, diameter


def noise_sigma(rows):
    return np.array([NOISE[channel] for _,_,channel in rows])


def paired_noise(rows, seed):
    """Identical simulated noise for identical readouts, independent by key."""
    return noise_sigma(rows)*np.array([
        np.random.default_rng(np.random.SeedSequence(
            [seed, ord(path), int(round(s*1e6)), tuple(NOISE).index(channel)]
        )).normal() for path,s,channel in rows
    ])


def parameters(theta):
    return np.exp(theta[0]), theta[1], np.exp(theta[2])


def measurement_model():
    base = frame()
    template = base.graph.to_dict()
    unknown = {base.ids[i] for i in (1,3,5,7)}

    @lru_cache(maxsize=64)
    def cell(theta):
        E,nu,Jm = parameters(theta)
        material = Material(youngs_modulus=E, poissons_ratio=nu).to_dict()
        edges = [dict(e, material=material) if e["id"] in unknown else e for e in template["edges"]]
        jm = {eid:(Jm if eid in unknown else value) for eid,value in base.jm.items()}
        return Network(StructureGraph.from_dict(dict(template, edges=edges)), base.box, base.shift, jm)

    @lru_cache(maxsize=4096)
    def direct(theta,path,s):
        return state(theta,path,s,1)

    @lru_cache(maxsize=256)
    def state(theta,path,s,steps):
        model = cell(tuple(theta))
        F = np.eye(3)+s*MODES[path]
        _,(_,P,_,_,stretch,f,_),_ = model.equilibrate(F,"finite_gent",nstep=steps)
        J = free_lateral_batch(stretch,3*model.mu,model.nu,model.J)[3]
        diameter = np.sqrt(J/stretch)
        force = np.linalg.norm(f,axis=1)
        return dict(Pxx=P[0,0], Pzz=P[2,2], Pxz=P[0,2],
                    f1=force[1], f7=force[7], d1=diameter[1], d7=diameter[7])

    def observe(theta, rows, *, replay=False):
        return np.array([
            (state(tuple(theta), path,s,6) if replay else direct(tuple(theta),path,s))[channel]
            for path,s,channel in rows
        ])
    return observe


def scaled_jacobian(observe, theta, rows, step=2e-5):
    """Finite differences at identical imposed strain; noise-whitened, scaled columns."""
    h = step*np.eye(3)
    D = np.column_stack([(observe(theta+a,rows)-observe(theta-a,rows))/(2*step) for a in h])
    return D*SCALE/noise_sigma(rows)[:,None]


def fisher_summary(jacobian):
    s = np.linalg.svd(jacobian, compute_uv=False)
    rank = int(np.linalg.matrix_rank(jacobian))
    condition = float(s[0]/s[-1]) if rank==jacobian.shape[1] else float("inf")
    return rank, condition, s


def fit(observe, rows, values):
    result = least_squares(
        lambda t:(observe(t,rows)-values)/noise_sigma(rows),PRIOR,bounds=BOUNDS,
        jac="3-point",diff_step=2e-5,x_scale=SCALE,max_nfev=28,
        ftol=1e-8,gtol=1e-7,xtol=1e-8,
    )
    if not result.success:
        raise RuntimeError(f"unresolved synthetic fit: {result.message}")
    return result.x, result.active_mask


def heldout_errors(prediction, target, rows):
    is_P = np.array([c.startswith("P") for _,_,c in rows])
    is_f = np.array([c.startswith("f") for _,_,c in rows])
    is_d = ~(is_P|is_f)
    diff = prediction-target
    return (np.linalg.norm(diff[is_P])/np.linalg.norm(target[is_P]),
            np.linalg.norm(diff[is_f])/np.linalg.norm(target[is_f]),
            np.sqrt(np.mean(diff[is_d]**2)))


def main(realizations):
    print("Synthetic truth: E=52 MPa, nu=0.27, Jm=0.55.")
    print("Readout noise std: 25 Pa, 0.18 mN, 0.002 diameter ratio.")
    observe = measurement_model()
    heldout = tuple(("H",s,c) for s in (.075,.145,.235,.275) for c in NOISE)
    target = observe(TRUTH,heldout)
    for name,rows in zip(("six macro + two forces","six macro + two diameters"),readouts()):
        # This is a synthetic local sensitivity at the known truth, not a
        # universal rank result or a claimed attainable parameter covariance.
        rank,cond,s = fisher_summary(scaled_jacobian(observe,TRUTH,rows))
        print(f"{name}: rank {rank}, scaled condition {cond:.1f}, weakest singular value {s[-1]:.3g}")
        clean = observe(TRUTH,rows)
        for seed in (211,397,580)[:realizations]:
            theta,bounds = fit(observe,rows,clean+paired_noise(rows,seed))
            all_rows = rows+heldout
            predicted = observe(theta,all_rows)
            replayed = observe(theta,all_rows,replay=True)
            if np.max(abs(predicted-replayed)/noise_sigma(all_rows))>1e-6:
                raise RuntimeError("finite load endpoint differs from continuation replay")
            E,nu,Jm = parameters(theta)
            p,f,d = heldout_errors(predicted[len(rows):], target, heldout)
            print(f"  seed {seed}: E={E/1e6:.3f} MPa, nu={nu:.4f}, Jm={Jm:.4f}, bounds={bounds.tolist()}")
            print(f"  held out: Piola {p:.3%}, bar force {f:.3%}, diameter-ratio RMSE {d:.5f}")
    print("Good held-out force or stress prediction does not establish recovery of material parameters.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--realizations", type=int, choices=(1,2,3), default=1)
    main(parser.parse_args().realizations)
