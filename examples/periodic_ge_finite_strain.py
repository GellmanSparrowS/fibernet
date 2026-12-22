"""Track two finite-strain paths on a synthetic 3D welded periodic frame.

Run: python -m examples.periodic_ge_finite_strain [--study]
Requires the supported optional Exudyn backend. The fixed random seed gives
a two-phase, winding network of straight rods on bent paths. Readouts are
first Piola stress conjugate to the imposed F and energy per reference volume.
Default is a four-subdivision run; the study checks 2/4/8, uses 48 load steps
and audits a superposed rigid rotation. Shear mesh sensitivity remains; these
are path solutions, not stability, postbuckling or convergence estimates.
"""
import argparse
from contextlib import redirect_stdout
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from fibernet.sim.homogenization import homogenize_periodic_frame, solve_periodic_frame_response
from .periodic_frame_boundary_comparison import AMP_MM, make_cell


def run(study=False):
    field = np.random.default_rng(6331).normal(size=(2,2,2,3))
    field -= field.mean(axis=(0,1,2))
    field *= AMP_MM / np.sqrt(np.mean(np.sum(field**2,axis=-1)))
    graph, shifts, materials, _, _ = make_cell(1,field)
    cell = np.eye(3)
    options = dict(length_unit="mm",material_override=materials)
    refs = [homogenize_periodic_frame(graph,cell,shifts,beam_model=kind,**options)
            for kind in ("euler_bernoulli","timoshenko")]
    assert_order = ("xx","yy","zz","yz","xz","xy")
    if any(tuple(q.voigt_order)!=assert_order for q in refs):
        raise ValueError("unexpected engineering-Voigt basis")
    modes = [("axial",0,0,0),("simple_shear",0,1,5)]
    steps = 48 if study else 16
    rows = []
    for name,i,j,voigt in modes:
        H = np.zeros((3,3)); H[i,j] = 1.
        eb, timo = (float(q.stiffness[voigt,voigt]) for q in refs)
        for sd in ((2,4,8) if study else (4,)):
            def ge(F):
                return solve_periodic_frame_response(graph,cell,shifts,F,subdivisions=sd,
                                                     load_steps=steps,**options)
            def stress(q):
                return float(q.first_piola_Pa[i,j])
            delta = 3e-5
            tangent = (stress(ge(np.eye(3)+delta*H))-stress(ge(np.eye(3)-delta*H)))/(2*delta)
            for eps in ((.0001,.002,.01,.03) if study and sd==8 else (.03,)):
                F = np.eye(3)+eps*H
                q = ge(F)
                S = stress(q); V=q.reference_volume_m3
                row=dict(mode=name,subdivisions=sd,strain=eps,load_steps=steps,EB_Pa=eb,
                         Timoshenko_Pa=timo,centered_tangent_Pa=tangent,
                         secant_Pa=S/eps,secant_vs_tangent=S/(eps*tangent)-1,
                         energy_density_J_m3=q.strain_energy_J/V,
                         EB_energy_density_J_m3=.5*eb*eps**2,
                         angular_balance_Pa=q.periodic_angular_balance_residual_Pa,
                         work_relative=q.macro_work_error_J/q.strain_energy_J,
                         translation_error_m=q.periodic_translation_error_m,
                         rotation_error=q.periodic_rotation_error)
                if study and sd==8 and eps==.01:
                    Q=Rotation.from_rotvec([.05,-.035,.024]).as_matrix()
                    rotated=ge(Q@F)
                    np.testing.assert_allclose(rotated.strain_energy_J,q.strain_energy_J,
                                               rtol=1e-8,atol=0.)
                    covariance = np.linalg.norm(rotated.first_piola_Pa-Q@q.first_piola_Pa)
                    covariance /= np.linalg.norm(q.first_piola_Pa)
                    if covariance > 1e-8:
                        raise ValueError("rotated Piola work failed covariance")
                    h=2e-6
                    work=(ge(F+h*H).strain_energy_J-ge(F-h*H).strain_energy_J)/(2*h*V)
                    np.testing.assert_allclose(work,S,rtol=1e-7,atol=0.)
                    row.update(rotation_covariance_relative=covariance,
                               independent_work_relative=work/S-1.)
                rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",action="store_true")
    args=parser.parse_args()
    with redirect_stdout(sys.stderr):
        rows=run(args.study)
    for row in rows:
        print(json.dumps(row,sort_keys=True))


if __name__=="__main__":
    main()
