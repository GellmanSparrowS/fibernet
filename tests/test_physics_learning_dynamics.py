import math,numpy as np,pytest
torch=pytest.importorskip('torch')
from fibernet.ml.neural_ode import ODESolver,StressRelaxationODE,CreepODE,FatigueODE,FiberNeuralODE,NeuralODETrainer
from fibernet.ml.pinn import PhysicsLoss,PINNModel,train_pinn
from fibernet.ml.models import FiberMLP
from fibernet.ml.conservative_nn import LagrangianNN,HamiltonianNN,EnergyConservingNN,ConservativeLoss,DivergenceFreeNet
from fibernet.ml.field_prediction import FiberFieldMLP,train_field_model,field_multi_scale_loss
from fibernet.ml.transfer_learning import DomainAdapter
torch.set_num_threads(1)

def test_adaptive_decay_gradient_and_failed_domain():
    out=[]
    for tol in (1e-3,1e-10):
        calls=[]
        a=torch.tensor(1.,dtype=torch.float64,requires_grad=True)
        def f(t,x):
            calls.append(float(t));return -a*x
        times=torch.tensor([0.,5.],dtype=torch.float64)
        z=ODESolver('dopri5',rtol=tol,atol=tol*.01).solve(f,torch.ones(1,dtype=torch.float64),times)
        z[-1].sum().backward()
        out.append((float(z[-1,0]),float(a.grad),len(calls)))
    exact=math.exp(-5)
    assert abs(out[1][0]-exact)<1e-11
    assert abs(out[1][1]+5*exact)<1e-10
    assert abs(out[1][0]-exact)<abs(out[0][0]-exact) and out[1][2]>out[0][2]>7
    with pytest.raises(NotImplementedError): ODESolver(adjoint=True)
    with pytest.raises(ValueError): ODESolver('typo')
    with pytest.raises(ValueError): ODESolver('dopri5',rtol=1e-12).solve(lambda t,x:-x,torch.ones(1),torch.tensor([0.,1.]))
    with pytest.raises(ValueError,match="derivative"): ODESolver().solve(lambda t,x:torch.ones(2),torch.ones(1),torch.tensor([0.,1.]))

def test_time_dependent_reverse_and_irregular():
    t=torch.tensor([0.,.1,.1,.95,2.2],dtype=torch.float64)
    x=torch.tensor([2.],dtype=torch.float64)
    solver=ODESolver('dopri5',rtol=1e-9,atol=1e-11)
    answer=2+0.5*t*t
    y=solver.solve(lambda t,x:torch.ones_like(x)*t,x,t)
    np.testing.assert_allclose(y[:,0],answer,rtol=1e-12)
    rev=solver.solve(lambda t,x:torch.ones_like(x)*t,y[-1],t.flip(0))
    np.testing.assert_allclose(rev[:,0],answer.flip(0),rtol=1e-12)

@pytest.mark.parametrize("model",["maxwell","kelvin_voigt","sls"])
def test_relaxation_exact_hold_and_material_gradient(model):
    m=StressRelaxationODE(model,E=2e6,eta=2e7,E2=1e6).double()
    t,s=m.relax(3000.,(2.,102.),10)
    dt=(t-t[0]).numpy()
    want = 3000*np.exp(-dt/10.) if model=='maxwell' else (np.full_like(dt,3000.) if model=='kelvin_voigt' else 1000+2000*np.exp(-dt/10.))
    np.testing.assert_allclose(s.detach().numpy(),want,rtol=1e-6)
    np.testing.assert_allclose(m.analytical_solution(3000.,dt),s.detach().numpy(),rtol=1e-6)
    if model=='sls':
        s[-1].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        with pytest.raises(ValueError,match="initial_stress"):m.rhs(s[-1],t[-1])

@pytest.mark.parametrize("model",["power_law","logarithmic"])
def test_creep_stress_sign_zero_and_grid_independence(model):
    m=CreepODE(E=1e9,eta=1e12,model_type=model,n_creep=.3)
    for n in (10,1000):
        t,v=m.predict_creep(0.,1e6,(0.,1000.),n)
        want=(.001/.3 if model=='power_law' else .001*math.log(2.))
        assert abs(float(v[-1])-want)<1e-9
        _,neg=m.predict_creep(0.,-1e6,(0.,1000.),n)
        _,zero=m.predict_creep(.001,0.,(0.,1000.),n)
        assert torch.equal(v,-neg)
        assert torch.equal(zero,torch.full_like(zero,.001))

def test_fatigue_censored_and_initial_failure():
    m=FatigueODE(hidden=[])
    for p in m.damage_net.parameters():p.data.zero_()
    a=m.predict_fatigue_life(max_cycles=1)
    b=m.predict_fatigue_life(max_cycles=2)
    c=m.predict_fatigue_life(initial_damage=1.,max_cycles=20)
    assert a["failed"] is False and a["cycles_to_failure"] is None
    assert b["failed"] is True and b["cycles_to_failure"]==2
    assert c["cycles"]==0 and c["cycles_to_failure"]==0

def test_pinn_affine_shear_rigid_compatibility():
    xy=torch.tensor([[0.,0],[.25,.6],[.75,.1],[1.,1]],dtype=torch.float64,requires_grad=True)
    x,y=xy.T
    z=x*0
    u=torch.stack((.001*x+.002*y,.003*x-.001*y),dim=1)
    eps=torch.stack((z+.001,z-.001,z+.0025),dim=1)
    loss=PhysicsLoss(youngs_modulus=1e6)
    r=loss(dict(displacement=u,strain=eps,stress=1e6*eps),xy)
    assert float(r["total_physics"])<1e-28
    assert float(r["energy"])==pytest.approx(7.25)
    wrong=loss(dict(displacement=u,strain=eps*0,stress=eps*0),xy)
    assert float(wrong["total_physics"])>0
    rigid=torch.stack((-y+.5,x+.7),dim=1)
    r=loss(dict(displacement=rigid,strain=eps*0,stress=eps*0),xy)
    assert float(r["total_physics"])==0.
    with pytest.raises(ValueError):loss.equilibrium_loss(torch.zeros(4,6),torch.zeros(4,3))
    with pytest.raises(ValueError,match="coordinates"):loss(dict(displacement=u,strain=eps,stress=1e6*eps))

def test_pinn_actual_training_coordinate_graph():
    torch.manual_seed(41)
    X=np.array([[0.,0],[.25,.6],[.75,.1],[1.,1]],dtype=np.float32)
    y=.001*X
    model=PINNModel(FiberMLP(2,4,[8],dropout=0),PhysicsLoss(youngs_modulus=1e3))
    prior=model.stress_head[0].weight.detach().clone()
    train_pinn(model,X,y,coords=X,epochs=1,batch_size=4,verbose=False)
    assert not torch.equal(prior,model.stress_head[0].weight)
    with pytest.raises(ValueError,match="final two"):model.compute_loss(torch.tensor(X),torch.tensor(y),torch.tensor(X*2))
    with pytest.raises(ValueError,match="2-D"):PINNModel(FiberMLP(2,4,[8]),output_mode="scalar").compute_loss(torch.tensor(X),torch.tensor(y[:,:1]),torch.tensor(X))
    r=model.compute_loss(torch.tensor(X),torch.tensor(y))
    assert "total_physics" not in r

def test_lagrangian_mixed_mass_batch_and_derivatives():
    model=LagrangianNN(1,[1]).double()
    for name,p in model.named_parameters():p.data.fill_(0 if name.endswith('bias') else 1)
    v=torch.tensor([[0.],[1.],[3.]],dtype=torch.float64,requires_grad=True)
    q=-v.detach().clone()
    a=model(q,v)
    np.testing.assert_allclose(a.detach(),[[2.],[1.],[-1.]],rtol=1e-13)
    a.sum().backward()
    assert torch.isfinite(v.grad).all()
    # Analytic independent coupled L with parameter mass and mixed term.
    class Law(LagrangianNN):
        def __init__(self):
            super().__init__(1,[1]);self.coeff=torch.nn.Parameter(torch.tensor(.7,dtype=torch.float64))
        def lagrangian(self,q,v):
            return (0.5*(1+self.coeff*q)*v*v-.5*q*q).squeeze(-1)
    m=Law().double()
    q=torch.tensor([.3],dtype=torch.float64);v=torch.tensor([1.2],dtype=torch.float64)
    value=m(q,v)
    expected=(-.3-.5*.7*1.2**2)/(1+.7*.3)
    assert float(value)==pytest.approx(expected,rel=1e-13)
    value.backward()
    derivative=(-.5*1.2**2*(1+.7*.3)-(-.3-.5*.7*1.2**2)*.3)/(1+.7*.3)**2
    assert float(m.coeff.grad)==pytest.approx(derivative,rel=1e-12)

def test_hamiltonian_implicit_symplectic_map():
    m=HamiltonianNN(1,[1]).double()
    for name,p in m.named_parameters():p.data.fill_(0 if name.endswith('bias') else 1)
    def step(qp):
        q,p=m.simulate(torch.tensor([qp[0]],dtype=torch.float64),torch.tensor([qp[1]],dtype=torch.float64),torch.tensor([0.,1.],dtype=torch.float64),'symplectic')
        return np.r_[q[-1].detach().numpy(),p[-1].detach().numpy()]
    for h in (1e-4,1e-6):
        jac=np.column_stack([(step(np.eye(2)[i]*h)-step(-np.eye(2)[i]*h))/(2*h) for i in range(2)])
        assert abs(np.linalg.det(jac)-1)<2e-8
    p=step(np.zeros(2))
    assert abs(p[1]+1/(1+math.exp(-p[1])))<1e-13

def test_conservative_dynamics_gradient_finite_difference():
    torch.manual_seed(42);m=EnergyConservingNN(2,[4]).double()
    x=torch.tensor([[.2,.3],[.7,-.6]],dtype=torch.float64)
    fn=ConservativeLoss()
    def compute():return fn.energy_loss(m,x,dt=.3)
    compute().backward()
    for p in (m.A,m.dynamics_net[-1].bias,m.energy_net[0].weight):
        assert p.grad is not None
        i=np.unravel_index(int(p.grad.abs().argmax()),p.shape);g=float(p.grad[i]);h=1e-4
        with torch.no_grad():p[i]+=h
        plus=float(compute().detach())
        with torch.no_grad():p[i]-=2*h
        minus=float(compute().detach())
        with torch.no_grad():p[i]+=h
        assert (plus-minus)/(2*h)==pytest.approx(g,rel=1e-4,abs=1e-13)
    dm=DivergenceFreeNet(dim=2,hidden=[4]).double()
    div=fn.divergence_loss(dm,x)
    assert float(div)<1e-27 and not div.requires_grad

def test_field_loss_selection_grids_and_vector_reject():
    X=np.arange(12,dtype=np.float32).reshape(6,2)/5;y=X[:,:1]*2
    model=FiberFieldMLP(2,1,[8],positional_encoding=False)
    prior=[p.detach().clone() for p in model.parameters()]
    for kind in ('bad','multi_scale','gradient'):
        with pytest.raises(ValueError):train_field_model(model,X,y,epochs=1,loss_fn=kind,verbose=False)
    assert all(torch.equal(p,q) for p,q in zip(model.parameters(),prior))
    r=train_field_model(model,X,y,epochs=1,verbose=False)
    assert r["loss_fn"]=="mse"
    # A single grid module with no hidden restrictions; exercises all three criteria.
    xx=np.arange(32,dtype=np.float32).reshape(2,1,4,4)/10;yy=xx*2
    for kind in ('mse','gradient','multi_scale'):
        m=torch.nn.Conv2d(1,1,1)
        r=train_field_model(m,xx,yy,epochs=1,batch_size=2,loss_fn=kind,verbose=False)
        assert r["loss_fn"]==kind and np.isfinite(r["final_loss"])

def test_source_replay_and_batch_size_actual():
    X=np.arange(12,dtype=np.float32).reshape(6,2)/5;y=X[:,:1]*2
    results=[]
    for scale,batch in ((1,3),(100,3),(1,6)):
        torch.manual_seed(20);m=DomainAdapter(torch.nn.Linear(2,1))
        r=m.adapt(X*scale,y*scale,X,y,n_iter=3,batch_size=batch,verbose=False)
        results.append(r["losses"])
    assert results[0]!=results[1] and results[0]!=results[2]

def test_single_trajectory_training_and_validation_disabled():
    m=FiberNeuralODE(1,[4]);before=[p.detach().clone() for p in m.parameters()]
    data=np.array([[[0.],[1.]]]);t=np.array([0.,1.])
    tr=NeuralODETrainer(m).fit(t,data,epochs=2,val_split=0,verbose=False)
    assert tr["val_loss"]==[None,None] and any(not torch.equal(p,q) for p,q in zip(m.parameters(),before))
    with pytest.raises(ValueError,match="no training"):NeuralODETrainer(m).fit(t,data,val_split=.2)
