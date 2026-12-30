"""Independent analytical regression of differentiable mechanics scope and precision."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from fibernet import StructureGraph
from fibernet.ml.differentiable_physics import (
    DifferentiableFEA, DifferentiableBeamNetwork, DifferentiableSpringNetwork,
)


@pytest.mark.parametrize("height", [.5, 3.])
def test_spatial_graph_preserves_geometry(height):
    p = np.array([[1.,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,height]])
    g = StructureGraph.from_numpy(p, [[i,4] for i in range(4)], .01, dimension=3)
    m, x, e = DifferentiableFEA.from_structure_graph(g, element_type="spring")
    assert x.shape == (5,3)
    assert torch.equal(x, torch.tensor(p, dtype=x.dtype))
    f = torch.zeros_like(x)
    f[4,0] = 10
    r = torch.full((4,), .01, dtype=x.dtype)
    result = m(e, x, r, f, torch.arange(4))
    exact = 100 * (1 + height**2)**1.5 / (2e9 * math.pi * .01**2)
    assert result["compliance"].item() == pytest.approx(exact, rel=1e-6)
    with pytest.raises(ValueError, match="3D graph"):
        DifferentiableFEA.from_structure_graph(g, element_type="beam")


@pytest.mark.parametrize("length", [1e-6, 1e-3])
def test_true_length_and_logarithmic_gradient(length):
    t = torch
    ell = t.tensor(length, dtype=t.float64, requires_grad=True)
    x = ell * t.tensor([[1.,0],[0,1],[0,0]], dtype=t.float64)
    r = t.full((2,),5e-8, dtype=t.float64)
    P = 1.e-4 * 1.e9 * math.pi * (5e-8)**2
    f = t.zeros_like(x)
    f[2,0] = P
    e = t.tensor([[0,1],[2,2]])
    m = DifferentiableFEA(1e9, "spring")
    result = m(e, x, r, f, t.tensor([0,1]))
    C = result["compliance"]
    exact = P**2 * length / (1e9 * math.pi * (5e-8)**2)
    assert C.item() == pytest.approx(exact, rel=1e-7)
    assert result["volume"].item() == pytest.approx(2*math.pi*(5e-8)**2*length, rel=1e-7)
    assert result["stresses"][0].item() == pytest.approx(-1e5, rel=1e-7)
    dC = t.autograd.grad(C,ell)[0]
    assert (dC*ell/C).item() == pytest.approx(1., rel=1e-7)
    # Independent central difference (coordinates, not a modified stiffness).
    def compliance(scale):
        return m(e,x.detach()*scale,r,f,t.tensor([0,1]))["compliance"].item()
    h = 1e-4
    assert (compliance(1+h)-compliance(1-h))/(2*h*length) == pytest.approx(dC.item(), rel=1e-6)


def _cantilever(n, dtype, damping=0):
    t = torch
    L,E,r = .01,1e9,.0001
    EI = E*math.pi*r**4/4
    F = 3*EI*.001/L**2
    x = t.zeros(n+1,2,dtype=dtype)
    x[:,0] = t.linspace(0,L,n+1,dtype=dtype)
    e = t.stack([t.arange(n),t.arange(1,n+1)])
    f = t.zeros_like(x); f[-1,1] = F
    radius = t.tensor(r,dtype=dtype,requires_grad=True)
    u, sigma = DifferentiableBeamNetwork(E,damping=damping).double().solve(
        e,x,radius.expand(n),f,t.tensor([0]))
    C = F*u[-1,1]
    return u,sigma,(t.autograd.grad(C,radius)[0]*radius/C)


@pytest.mark.parametrize("n",[1,4,16])
def test_beam_double_preserves_precision_independent_of_default(n):
    saved = torch.get_default_dtype()
    try:
        results = []
        for default in (torch.float32,torch.float64):
            torch.set_default_dtype(default)
            u,sigma,gradient = _cantilever(n,torch.float64)
            assert (u.dtype,sigma.dtype,gradient.dtype) == (torch.float64,)*3
            assert u[-1,1].item() == pytest.approx(1e-5,rel=1e-5)
            assert gradient.item() == pytest.approx(-4.,rel=1e-4)
            results.append((u.detach(),sigma.detach(),gradient.detach()))
        for a,b in zip(*results):
            assert torch.equal(a,b)
    finally:
        torch.set_default_dtype(saved)


def test_beam_low_precision_unresolved_mode_and_damping_refuse():
    u,_,gradient = _cantilever(1,torch.float32)
    assert u[-1,1].item() == pytest.approx(1e-5,rel=1e-5)
    assert gradient.item() == pytest.approx(-4.,rel=1e-4)
    with pytest.raises(ValueError,match="unresolved"):
        _cantilever(16,torch.float32)
    with pytest.raises(ValueError,match="artificial mixed-unit"):
        _cantilever(1,torch.float64,damping=1e-3)


def test_invalid_geometry_and_loaded_free_mode_refuse():
    t = torch
    m = DifferentiableSpringNetwork(1e9)
    e = t.tensor([[0],[1]])
    r = t.tensor([.1],dtype=t.float64)
    f = t.tensor([[0.,0],[0.,1]],dtype=t.float64)
    with pytest.raises(ValueError,match="edge length"):
        m.solve(e,t.zeros_like(f),r,f,t.tensor([0]))
    with pytest.raises(ValueError,match="singular stiffness"):
        m.solve(e,t.tensor([[0.,0],[1.,0]],dtype=t.float64),r,f,t.tensor([0]))
    with pytest.raises(ValueError,match="shape"):
        DifferentiableBeamNetwork().solve(e,t.zeros(2,3,dtype=t.float64),r,f,t.tensor([0]))


@pytest.mark.parametrize("offset,length",[(0.,.07),(1e6,.07),(0.,1e-6),(1.,1e-6)])
def test_graph_import_precision_translation_and_gradient(offset,length):
    t=torch
    points=np.array([[offset,0.,0.],[offset+length,0.,0.]],dtype=np.float64)
    g=StructureGraph.from_numpy(points,[[0,1]],.01,dimension=2)
    m,x,e=DifferentiableFEA.from_structure_graph(g,element_type="spring")
    assert x.dtype == t.float64
    np.testing.assert_array_equal(x.numpy(),points[:,:2])
    r=t.tensor([.01],dtype=t.float64,requires_grad=True)
    f=t.tensor([[0.,0.],[1.,0.]],dtype=t.float64)
    C=m(e,x,r,f,t.tensor([0]))["compliance"]
    exact=(points[1,0]-points[0,0])/(1e9*math.pi*.01**2)
    assert C.item() == pytest.approx(exact,rel=1e-10)
    grad=t.autograd.grad(C,r)[0]
    assert (grad*r/C).item()==pytest.approx(-2.,rel=1e-10)
