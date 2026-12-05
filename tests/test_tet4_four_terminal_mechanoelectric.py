# SPDX-License-Identifier: MIT
"""Check four-terminal transfer with a separately assembled current-source system."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from examples.tet4_four_terminal_mechanoelectric import model, readout


def collapsed(mesh, masks):
    points=mesh.points*1e-3
    elems=mesh.tetrahedra
    terminal=np.flatnonzero(masks.any(axis=0))
    internal=np.flatnonzero(~masks.any(axis=0))
    mapping=np.empty(len(points),dtype=int)
    mapping[terminal]=masks[:,terminal].argmax(axis=0)
    mapping[internal]=np.arange(len(internal))+4
    xyz=points[elems]
    jac=xyz[:,1:]-xyz[:,:1]
    # Invert transposed row vectors: rows of J^{-T} are gradients of the last three nodal basis functions.
    tail=np.swapaxes(np.linalg.inv(jac),1,2)
    grad=np.concatenate([-tail.sum(axis=1)[:,None,:],tail],axis=1)
    sig=np.where(mesh.material_ids==7,1.,.7)
    cell=(sig*abs(np.linalg.det(jac))/6)[:,None,None]*(grad@grad.swapaxes(1,2))
    ids=mapping[elems]
    n=4+len(internal)
    matrix=coo_matrix((cell.ravel(),(np.repeat(ids,4,axis=1).ravel(),np.tile(ids,(1,4)).ravel())),
                      shape=(n,n)).tocsr()
    free=np.flatnonzero(np.arange(n)!=3)
    imposed=np.zeros(n);imposed[0]=1e-5;imposed[1]=-1e-5
    potential=np.zeros(n)
    potential[free]=spsolve(matrix[free][:,free],imposed[free])
    np.testing.assert_allclose(matrix@potential,imposed,rtol=0,atol=5e-17)
    return (potential[2]-potential[3])/1e-5,(potential[0]-potential[1])*1e-5


def test_four_terminal_reciprocity_and_loaded_response_against_current_source():
    before, after, masks, solver = model(1)
    assert (len(before.points), len(before.tetrahedra)) == (387, 1056)
    values = []
    for mesh in (before, after):
        result = readout(mesh, masks, solver)
        independently = collapsed(mesh, masks)
        np.testing.assert_allclose(
            independently, [result["r4_ohm"], result["power_W"]], rtol=1e-10
        )
        np.testing.assert_allclose(result["r4_ohm"], result["swap_r4_ohm"], rtol=1e-9)
        assert result["max_probe_nodal_current_over_drive"] > 1e-5
        values.append(result["r4_ohm"])
    assert 9.7e-4 < values[1]/values[0]-1 < 9.9e-4
