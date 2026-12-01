"""Matched impact-onset controls for two connected axial grids."""
import argparse
import json
import math

import numpy as np

from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.interlayer_fiber_contact import InterlayerFiberContact


def build_grids():
    graph = StructureGraph(dimension=3, tolerance=1e-10)
    node_groups, edge_groups, fixed = [], [], []
    for k in (0, 1):
        c, s = math.cos(.32*k), math.sin(.32*k)
        xy = []
        for i in range(4):
            row = []
            for j in range(4):
                x,y=(i-1.5)*.012,(j-1.5)*.012
                loc=(c*x-s*y+.0014*k, s*x+c*y-.0008*k,
                     .00358*k+.00004*(i-1.5)*(j-1.5))
                n=graph.add_node(loc)
                row.append(n)
                if i in (0,3) or j in (0,3):
                    fixed.append(n)
            xy.append(row)
        node_groups.append(tuple(n for r in xy for n in r))
        edges=[]
        for i in range(4):
            for j in range(4):
                for m,n in ((i+1,j),(i,j+1)):
                    if m<4 and n<4:
                        edges.append(graph.add_edge(xy[i][j],xy[m][n],radius=.0015))
        edge_groups.append(tuple(edges))
    return graph, node_groups, edge_groups, tuple(fixed)


def _advance(graph, node_groups, edge_groups, anchors, work, dt, order):
    model=InterlayerFiberContact(graph, group_a_edge_ids=edge_groups[0],
        group_b_edge_ids=edge_groups[1], repulsion_stiffness_J_per_m4=2e6,
        work_per_pair_length_J_per_m2=work, interaction_range_m=.001,
        quadrature_order=order)
    ids=model.node_ids
    row={n:i for i,n in enumerate(ids)}
    d=np.array([graph.nodes[n].position for n in ids])
    x=d.copy()
    fixed=np.array([row[n] for n in anchors],dtype=int)
    moving=[np.array([row[n] for n in group if n not in anchors],dtype=int)
            for group in node_groups]
    i,j=np.array([(row[e.node_i],row[e.node_j]) for e in graph.edges.values()]).T
    rest=np.linalg.norm(x[j]-x[i],axis=1)
    mass=.001
    axial_EA=.9
    v=np.zeros_like(x)
    v[moving[1],2]=-.02

    def residual(pos):
        out=model.evaluate(dict(zip(ids,pos)))
        dr=pos[j]-pos[i]
        length=np.linalg.norm(dr,axis=1)
        dl=length-rest
        edge_force=dr*(axial_EA*dl/(rest*length))[:,None]
        node_force=out.forces_N.copy()
        np.add.at(node_force,i,edge_force)
        np.add.at(node_force,j,-edge_force)
        node_force[fixed]=0.
        return node_force/mass, .5*axial_EA*np.dot(dl,dl/rest),out

    steps=round(.016/dt)
    ac,ea,out=residual(x)
    drift=[]
    group_force=[]
    for it in range(steps+1):
        kin=.5*mass*float(np.sum(v*v))
        total=math.fsum((kin,ea,out.energy_J))
        if it==0:
            initial=total
            scale=kin+abs(ea)+abs(out.energy_J)
        rel=abs(total-initial)/scale
        if not math.isfinite(rel) or rel>2e-3:
            raise ValueError("energy drift exceeds 0.2%; refine the time step")
        drift.append(rel)
        group_force.append(float(out.forces_N[moving[1],2].sum()))
        if it==steps:
            break
        half=v+.5*dt*ac
        dx=dt*half
        if 2*np.max(np.linalg.norm(dx,axis=1))>.0002:
            raise ValueError("relative motion exceeds the example step budget")
        x=x+dx
        x[fixed]=d[fixed]
        ac,ea,out=residual(x)
        v=half+.5*dt*ac
        v[fixed]=0.
    return {
        "peak_relative_energy_residual":max(drift),
        "upper_contact_force_bounds_N":[min(group_force),max(group_force)],
        "final_interior_mean_displacement_z_m":[float(np.mean(x[g,2]-d[g,2])) for g in moving],
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-step-us", type=float, default=125, choices=(62.5,125))
    parser.add_argument("--quadrature-order", type=int, default=8, choices=(8,12))
    opts=parser.parse_args()
    dt=opts.time_step_us*1e-6
    g,ng,eg,fixed=build_grids()
    out={"nodes":g.num_nodes,"edges":g.num_edges,"duration_s":.016,"time_step_s":dt,
         "quadrature_order":opts.quadrature_order}
    for key,w in (("without_adhesion",0.),("with_adhesion",.05)):
        out[key]=_advance(g,ng,eg,fixed,w,dt,opts.quadrature_order)
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
