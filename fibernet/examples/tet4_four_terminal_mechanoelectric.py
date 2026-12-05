# SPDX-License-Identifier: MIT
"""Read a four-terminal voltage on a synthetic fused 3-D network under load.

Run after installing FiberNet: python -m fibernet.examples.tet4_four_terminal_mechanoelectric
The two sense pads remain equipotential, each with zero net current.
A pad may carry local current; removing the pad changes the boundary model.
The signed transfer resistance is sense voltage divided by drive current.
"""
from dataclasses import replace
import argparse
import json
import numpy as np
from fibernet.examples import tet4_mechanoelectric_looped_network as demo
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_dc import solve_dc_tet4

def model(refine):
    xyz, tet = demo._lattice(refinement=refine)
    mesh = demo._bundle(xyz, tet, "stiff_half")
    low = xyz[:,0] == xyz[:,0].min()
    high = xyz[:,0] == xyz[:,0].max()
    primary = (xyz[:,1] < 1.) & (xyz[:,2] < 1.)
    sensor = (xyz[:,1] > 1.) & (xyz[:,2] < 1.)
    masks = np.stack([high & primary, low & primary, high & sensor, low & sensor])
    assert np.max(masks.sum(axis=0)) == 1
    assert masks.sum(axis=1).min() >= 9
    left = list(map(int, mesh.node_ids[low]))
    right = list(map(int, mesh.node_ids[high]))
    solver = "banded" if refine == 1 else "cg"
    d = solve_static_tet4(mesh, forces_by_id={}, fixed_dofs_by_id={**dict.fromkeys(left,("x","y","z")),
                                                **dict.fromkeys(right,("y","z"))},
                         prescribed_displacements_m_by_id={k:{"x":1.5e-6} for k in right},
                         solver="banded" if refine == 1 else "amg-cg")
    loaded = replace(mesh, points=xyz+1e3*d.displacement_m)
    force=d.reaction_N[high,0].sum()
    assert force > 0
    np.testing.assert_allclose(d.reaction_N.sum(axis=0),0,atol=1e-9)
    np.testing.assert_allclose(d.strain_energy_J,.5*force*1.5e-6,rtol=1e-7)
    det = lambda x: np.linalg.det(x[tet][:,1:]-x[tet][:,:1])
    assert np.all(det(xyz)*det(loaded.points)>0)
    return mesh, loaded, masks, solver

def readout(mesh,masks,solver):
    sigma = {demo.BASE_ID:1.,demo.STIFF_ID:.7}
    nodes=[list(map(int,mesh.node_ids[m])) for m in masks]
    def solve(volts):
        r=solve_dc_tet4(mesh,conductivity_S_per_m_by_material=sigma,
                      electrode_voltage_V_by_id={n:float(v) for ids,v in zip(nodes,volts) for n in ids},
                      solver=solver)
        currents=masks @ r.electrode_current_into_solid_A
        np.testing.assert_allclose(np.dot(volts,currents),r.total_joule_power_W,rtol=1e-8)
        return currents,r
    columns=[solve(col)[0] for col in np.eye(4)]
    y=np.column_stack(columns)
    scale=np.max(abs(y))
    reciprocity=np.max(abs(y-y.T))/scale
    assert reciprocity < 1e-8
    assert np.max(abs(y.sum(axis=0)))/scale < 1e-8 and np.max(abs(y.sum(axis=1)))/scale < 1e-8
    eigen=np.linalg.eigvalsh((y+y.T)/2)
    assert np.min(eigen[1:])>0 and abs(eigen[0])<1e-8*scale
    current=1e-5
    j0=np.array([1.,-1.,0.,0.])*current
    j1=np.array([0.,0.,1.,-1.])*current
    def port(j):
        # Ground only fixes the gauge of this four-electrode system.
        v=np.r_[np.linalg.solve(y[:3,:3], j[:3]),0.]
        real,res=solve(v)
        delta=max(abs(real-j))/current
        assert delta < 1e-8
        return v,delta,res
    v,err,dc=port(j0)
    swap,err_rev,_=port(j1)
    transfer=(j1@v)/(current**2)
    rev=(j0@swap)/(current**2)
    np.testing.assert_allclose(transfer,rev,rtol=1e-8)
    # The two-terminal reference has no conducting voltage pads.
    two=solve_dc_tet4(mesh, conductivity_S_per_m_by_material=sigma,
                     electrode_voltage_V_by_id={**dict.fromkeys(nodes[0],1.),**dict.fromkeys(nodes[1],0.)},solver=solver)
    direct_r=1./np.sum(two.electrode_current_into_solid_A[masks[0]])
    assert direct_r > 0
    return {"two_terminal_ohm":float(direct_r), "max_probe_nodal_current_over_drive":float(np.max(abs(dc.electrode_current_into_solid_A[masks[2]|masks[3]]))/current), "r4_ohm":float(transfer), "drive_r_ohm":float((j0@v)/(current**2)), "y_reciprocity":float(reciprocity), "current_residual":float(max(err,err_rev)), "power_W":float(dc.total_joule_power_W), "swap_r4_ohm":float(rev)}

def run(refinement=1):
    """Return paired readouts for a 1.5 µm prescribed axial displacement."""
    unloaded, loaded, masks, solver = model(refinement)
    before = readout(unloaded, masks, solver)
    after = readout(loaded, masks, solver)
    return {
        "refinement": refinement, "nodes": len(unloaded.points),
        "cells": len(unloaded.tetrahedra), "drive_current_A": 1e-5,
        "grip_displacement_m": 1.5e-6, "unloaded": before, "loaded": after,
        "sense_voltage_change_V": 1e-5*(after["r4_ohm"]-before["r4_ohm"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=int, choices=(1, 2, 3), default=1,
                        help="2 and 3 require the solid-iterative extra")
    print(json.dumps(run(parser.parse_args().refinement), indent=2))


if __name__ == "__main__":
    main()
