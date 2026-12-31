import numpy as np
import pytest
from fibernet.core import Fiber,FiberNetwork,Crosslink
from fibernet.core.single_junction_import import convert_single_welded_crosslink,convert_exact_welded_crosslinks
from fibernet.sim.reduced_beam import Engine2,Engine2Config

@pytest.mark.parametrize('convert',[convert_single_welded_crosslink,convert_exact_welded_crosslinks])
@pytest.mark.parametrize('swap',[False,True])
def test_old_weld_triplets_are_provenance_not_controls(convert,swap):
    fs=[Fiber([[-1.,0,0],[0,0,0],[1,0,0]],fiber_id=81),
        Fiber([[0.,-1,0],[0,0,0],[0,1,0]],fiber_id=42)]
    n=FiberNetwork(dimension=2,fibers=fs[::-1] if swap else fs,
       crosslinks=[Crosslink(int(swap),1-int(swap),.5,.5,np.zeros(3))],
       metadata={'weld_triplets':[[1,0,2]],'tag':'synthetic'})
    g,report=convert(n)
    assert 'weld_triplets' not in g.metadata and g.metadata['tag']=='synthetic'
    assert report['source_metadata']['weld_triplets']==[[1,0,2]]
    report['source_metadata']['weld_triplets'][0][0]=9
    assert n.metadata['weld_triplets']==[[1,0,2]]
    cfg=Engine2Config(target_stretch=1.1,use_contact=False,stiffness=100.,k_bend_frac=.25,num_steps=1,save_interval=1,ramp_fraction=1.,n_increments=1)
    assert Engine2(g,cfg).run().force_curve[-1]==pytest.approx(10.)
    # Explicit new-graph controls are still available.
    assert len(g.nodes)==5
    ids={tuple(node.position):i for i,node in g.nodes.items()}
    g.metadata['weld_triplets']=[[ids[(-1.,0.,0.)],ids[(0.,0.,0.)],ids[(1.,0.,0.)]]]
    assert Engine2(g,cfg).run().force_curve[-1]==pytest.approx(12.5)
