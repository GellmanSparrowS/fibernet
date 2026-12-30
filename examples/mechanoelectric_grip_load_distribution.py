# Historical braced-cubic motif retained for numerical replay; not standard BCC/Octet.
"""Matched material layouts under statically equivalent grip loads."""
import json
from collections import defaultdict
from contextlib import redirect_stdout
import sys

import numpy as np
import fibernet as fn
from fibernet.sim.fem import BeamFrameFEM
from fibernet.sim.deformed_transport import prepare_deformed_transport_3d
from fibernet.sim.linear_transport import solve_linear_transport


def compare(grid):
    """Compare two layouts at equal grip resultant and moment."""
    phase = 0
    graph=fn.pattern_3d(unit="bcc", legacy_geometry=True,box=(.002,)*3,grid=grid,radius=.0001)
    nids=tuple(graph.nodes)
    eids=tuple(graph.edges)
    rows={n:i for i,n in enumerate(nids)}
    nom=np.array([graph.nodes[n].position for n in nids])
    ends=np.array([(rows[graph.edges[e].node_i],rows[graph.edges[e].node_j]) for e in eids])
    radii=np.array([(.000125,.000075)[(i//3)%2] for i in range(len(eids))])
    for eid,radius in zip(eids,radii):
        graph.edges[eid].radius=radius
        graph.edges[eid].material=fn.Material(youngs_modulus=1e9,poissons_ratio=.3)
    hi=nom.max(axis=0)
    electrodes=[{n:float(nom[i,axis]==hi[axis]) for i,n in enumerate(nids)
                 if nom[i,axis] in (0,hi[axis])} for axis in range(3)]
    cells=np.rint(nom*1000).astype(np.int64)
    xyz=cells*1_000_000
    mask=(cells[:,0]>0)&(cells[:,0]<6)
    xyz[mask,1]+=((cells[mask,0]+cells[mask,2]+phase)%4*2-3)*20_000
    xyz[mask,2]+=((cells[mask,0]+cells[mask,1]+2*phase)%4*2-3)*20_000
    x=xyz*1e-9
    graph.set_node_positions(dict(zip(nids,x)))
    score=(3*xyz[:,0]+2*xyz[:,1]-xyz[:,2])[ends].sum(axis=1)
    db=defaultdict(list)
    for i,v in enumerate(xyz[ends[:,1]]-xyz[ends[:,0]]):
        key=tuple(v if next(j for j in v if j)>0 else -v)
        db[(key,radii[i])].append(i)
    rank=[sorted(idx,key=lambda i:(score[i],eids[i])) for idx in db.values()]
    small=[i for block in rank for i in block[:len(block)//2]]
    large=[i for block in rank for i in block[len(block)-len(block)//2:]]
    assert len(small)==len(large) and not set(small)&set(large)
    A=np.pi*radii*radii
    L=np.linalg.norm(x[ends[:, 1]]-x[ends[:, 0]],axis=1)
    np.testing.assert_allclose(np.dot(A[small],L[small]),np.dot(A[large],L[large]),rtol=1e-14)
    source=graph.to_dict()
    common=graph.with_edge_materials(youngs_modulus=1e9)
    pair=[common.with_edge_materials(edge_ids=[eids[i] for i in grp],youngs_modulus=2e9) for grp in (small,large)]
    assert graph.to_dict()==source
    left=np.flatnonzero(xyz[:,0]==0)
    right=np.flatnonzero(xyz[:,0]==6_000_000)

    fem = BeamFrameFEM()
    inputs = fem.graph_to_fem_input(graph, dim=3)
    np.testing.assert_array_equal(inputs["node_pos"], x)
    np.testing.assert_array_equal(inputs["edge_index"].T, ends)
    def mechanical(variant, **load):
        out = fem.solve_3d(
            inputs["edge_index"], inputs["node_pos"], inputs["radii"],
            fixed_nodes=left, damping=0.,
            edge_materials=tuple(variant.edges[eid].material for eid in eids),
            **load,
        )
        residual = out["numerical_diagnostics"]["physical_free_residual"]
        np.testing.assert_allclose(residual["values"], 0, atol=2e-11)
        return out

    # Use the axial part of the first layout's grip reactions for both layouts.
    seed = mechanical(pair[0], prescribed_disp={i: (.005*.006, 0., 0.) for i in right})
    pure = np.zeros_like(x)
    pure[right, 0] = seed["reactions"][right, 0]
    local = np.zeros_like(x)
    local[right, 1:] = seed["reactions"][right, 1:3]
    local[right] -= local[right].mean(axis=0)
    r = x - x[right].mean(axis=0)
    twist = np.zeros_like(x)
    twist[right, 1] = -r[right, 2]
    twist[right, 2] = r[right, 1]
    local -= twist * (np.sum(local * twist) / np.sum(twist**2))
    np.testing.assert_allclose(local.sum(axis=0), 0., atol=1e-15)
    np.testing.assert_allclose(np.cross(r, local).sum(axis=0), 0., atol=1e-17)

    # Fixed reference conductivity = 1 S/m; only chord length changes.
    ref_g = {edge: float(val) for edge, val in zip(eids, A/L)}
    def readout(g, translations):
        deformed, conductance, binding = prepare_deformed_transport_3d(
            g, translations_m_by_id=dict(zip(nids, translations)),
            reference_conductance_S=ref_g, length_unit="m",
        )
        state = [solve_linear_transport(deformed, conductance, pins,
                 model_metadata=binding, length_unit="m") for pins in electrodes]
        return 1./np.array([res.dissipated_power_W for res in state]) # 1 V across each axis

    result = []
    baseline = readout(graph, np.zeros_like(x))
    for variant in pair:
        values = []
        np.testing.assert_allclose(readout(variant, np.zeros_like(x)), baseline, rtol=1e-12)
        for load in (pure, pure+local):
            out = mechanical(variant, forces=load)
            np.testing.assert_allclose(out["reactions"][left, :3].sum(axis=0) + load.sum(axis=0),
                                       0, atol=2e-11)
            values.append(100.*(readout(variant, out["u"][:, :3])/baseline-1.))
        result.append(values)
    contrast = np.asarray(result)[1]-result[0]
    np.testing.assert_equal(graph.to_dict(),source)
    return {"grid": grid, "members":len(eids), "stiff_members_per_layout": len(small),
            "axis_order":["x","y","z"], "contrast_pure_axial_pp":contrast[0].tolist(),
            "contrast_statically_equivalent_pp":contrast[1].tolist()}


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        data = [compare(grid) for grid in ((3, 2, 3), (3, 4, 3))]
    print(json.dumps(data,indent=2,allow_nan=False))
