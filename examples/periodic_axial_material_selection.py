"""Synthetic Gent versus Neo-Hookean model choice with a noisy tensile axial cell.

Choose eight equal-budget readouts from the measurement-design sibling. Fit
Young's modulus and Poisson ratio under both laws. Only one known population
has unknown material: alpha = 1/Jm. Alpha=0 is exact Neo-Hookean; surrounding
bars remain Gent. Run with --profile for more noisy cases and a coarse
nuisance-reoptimized profile. Sampled local profiles are not global bounds.
Score differences are descriptive: a handful of
synthetic draws and a null at a parameter boundary do not calibrate a test.
"""
from argparse import ArgumentParser
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

if __package__:
    from . import periodic_axial_measurement_design as design
    from .periodic_axial_hyperelastic import Material, Network, StructureGraph, frame, free_lateral_batch
else:
    import periodic_axial_measurement_design as design
    from periodic_axial_hyperelastic import Material, Network, StructureGraph, frame, free_lateral_batch


TRUTH = (*design.TRUTH[:2], 1/np.exp(design.TRUTH[2]))
BOUNDS = (np.r_[design.BOUNDS[0][:2], 0.], np.r_[design.BOUNDS[1][:2], 1/np.exp(design.BOUNDS[0][2])])
SCALE = (.20, .15, .8)  # [log E, nu, inverse Jm]


class _NestedCell(Network):
    """Uses exactly the sibling solver; varies only the constitutive response."""

    def __init__(self, *args, unknown_ids, alpha):
        super().__init__(*args)
        self._unknown = np.array([eid in unknown_ids for eid in self.ids])
        self._alpha = float(alpha)

    def _lateral(self, stretch):
        result = np.empty((6,len(stretch)))
        for mask,unknown in ((self._unknown,True),(~self._unknown,False)):
            if unknown:
                jm = None if self._alpha == 0. else np.full(np.count_nonzero(mask),1/self._alpha)
            else:
                jm = self.J[mask]
            result[:,mask] = free_lateral_batch(stretch[mask],3*self.mu[mask],self.nu[mask],jm)
        return result

    def _axial_response(self, stretch, kind):
        if kind != "finite_gent":
            raise ValueError("the nested comparison requires its mixed axial response")
        return self._lateral(stretch)[:3]


def measured_path(cap):
    return tuple((typ,s*cap/.30,channel) for typ,s,channel in design.readouts()[1])


def observation_model():
    base = frame()
    template = base.graph.to_dict()
    unknown = {base.ids[k] for k in (1,3,5,7)}

    @lru_cache(maxsize=64)
    def model(theta):
        logE,nu,alpha = theta
        if not np.isfinite(theta).all() or not 0. <= alpha <= BOUNDS[1][2]:
            raise ValueError("inverse Gent factor outside bounded synthetic design")
        material = Material(youngs_modulus=np.exp(logE), poissons_ratio=nu).to_dict()
        edges = [dict(e,material=material) if e["id"] in unknown else e for e in template["edges"]]
        graph = StructureGraph.from_dict(dict(template,edges=edges))
        return _NestedCell(graph,base.box,base.shift,base.jm,unknown_ids=unknown,alpha=alpha)

    @lru_cache(maxsize=4096)
    def state(theta,path,s,steps):
        cell = model(theta)
        F = np.eye(3)+s*design.MODES[path]
        _,(_,P,_,_,stretch,f,_),_ = cell.equilibrate(F,"finite_gent",nstep=steps)
        J = cell._lateral(stretch)[3]
        dia = np.sqrt(J/stretch)
        force = np.linalg.norm(f,axis=1)
        return dict(Pxx=P[0,0],Pzz=P[2,2],Pxz=P[0,2],
                    f1=force[1],f7=force[7],d1=dia[1],d7=dia[7])

    def observe(theta, rows, steps=1):
        return np.array([state(tuple(theta),typ,s,steps)[c] for typ,s,c in rows])
    return observe


def fit(observe, rows, y, sigma, *, alpha=None):
    start = np.r_[design.PRIOR[:2],.9]
    if alpha is None:
        parameters = lambda p:p
        low,high = BOUNDS
    else:
        parameters = lambda p:(*p,alpha)
        start,low,high = start[:2],BOUNDS[0][:2],BOUNDS[1][:2]
    def resid(x):
        return (observe(parameters(x),rows)-y)/sigma
    def jac(x):
        # Absolute bounded steps also resolve alpha near the exact NH boundary.
        H = 2e-5*np.eye(len(x))
        lo = np.maximum(x-H,low)
        hi = np.minimum(x+H,high)
        return np.column_stack([(resid(b)-resid(a))/(b[i]-a[i]) for i,(a,b) in enumerate(zip(lo,hi))])
    result = least_squares(resid,start,jac=jac,bounds=(low,high),x_scale=SCALE[:len(start)],
        max_nfev=25,xtol=2e-8,gtol=2e-7,ftol=2e-8)
    if not result.success:
        raise RuntimeError(f"unresolved synthetic fit: {result.message}")
    return np.array(parameters(result.x)),float(2*result.cost)


def experiment(observe, cap, diameter_std, seed, true_alpha, profile):
    rows = measured_path(cap)
    theta_true = (*TRUTH[:2],true_alpha)
    sigma = np.array([diameter_std if c.startswith("d") else design.NOISE[c] for _,_,c in rows])
    y = observe(theta_true,rows,6)
    if seed is not None:
        y += design.paired_noise(rows,seed)/design.noise_sigma(rows)*sigma
    null,null_cost = fit(observe,rows,y,sigma,alpha=0.)
    alt,alt_cost = fit(observe,rows,y,sigma)
    if null_cost < alt_cost:  # exact nested boundary is always eligible
        alt,alt_cost = null,null_cost
    heldout = tuple(("H",s,c) for s in (.095,.175,.255,.285) for c in design.NOISE)
    heldout_truth = observe(theta_true,heldout,6)
    case = "clean" if seed is None else f"seed {seed}"
    print(f"cap={cap:.2f}, diameter sigma={diameter_std:g}, truth alpha={true_alpha:.3f}, {case}")
    print(f"  weighted squared residual sums NH={null_cost:.4g}, Gent family={alt_cost:.4g}, difference={null_cost-alt_cost:.4g}")
    for label,theta in (("NH",null),("Gent family",alt)):
        y_fast = observe(theta,rows+heldout)
        y_path = observe(theta,rows+heldout,6)
        if np.max(abs(y_fast-y_path)/design.noise_sigma(rows+heldout))>1e-6:
            raise RuntimeError("fixed-F estimate differs from continuation replay")
        p,f,d = design.heldout_errors(y_path[len(rows):],heldout_truth,heldout)
        print(f"  {label}: E={np.exp(theta[0])/1e6:.3f} MPa, nu={theta[1]:.4f}, alpha={theta[2]:.4f};"
              f" held-out Piola {p:.3%}, local force {f:.3%}, diameter ratio RMSE {d:.5f}")
    if profile:
        # Refit both nuisance parameters at every point; not a confidence bound.
        for a in (0.,.9,1.4,1/.55,2.2,2.6,BOUNDS[1][2]):
            _,cost = fit(observe,rows,y,sigma,alpha=a)
            print(f"  profile alpha={a:.4f}: relative cost {cost-alt_cost:.5g}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile",action="store_true",help="also profile fresh clean and noisier synthetic cases")
    args = parser.parse_args()
    observe = observation_model()
    print("Eight readouts; macro stress sigma 25 Pa; other synthetic noise as listed.")
    print("Held-out opposite-shear amplitudes 0.095–0.285; above 0.12 is extrapolation for the low-range fit.")
    experiment(observe,.12,.002,None,TRUTH[2],False)
    experiment(observe,.30,.002,397,TRUTH[2],args.profile)
    experiment(observe,.30,.002,211,0.,False)
    if args.profile:
        experiment(observe,.30,.002,None,TRUTH[2],True)
        experiment(observe,.30,.02,211,TRUTH[2],False)
