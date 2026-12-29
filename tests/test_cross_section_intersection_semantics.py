import numpy as np,pytest,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fibernet import FiberNetwork,Fiber
from fibernet.viz.advanced import plot_cross_section

def make(z):
    return Fiber(np.column_stack([np.zeros(len(z)),np.zeros(len(z)),z]),radius=.1)

@pytest.mark.parametrize("z,fill",[
 ([-1,1],[True]),
 ([-1,0,0,1],[True]),
 ([-1,0,0,0,1],[True]),
 ([-1,0,0,-1],[False]),
 ([-1,0,1,0,-1],[True,True]),
 ([0,0,1],[False]),
])
@pytest.mark.parametrize("reverse",[False,True])
def test_duplicate_sample_touch_and_crossing(z,fill,reverse):
    n=FiberNetwork([make(z[::-1] if reverse else z)])
    fig,ax=plot_cross_section(n,position=0)
    try:
        assert [p.get_fill() for p in ax.patches]==fill
        assert all(p.center==(0.,0.) for p in ax.patches)
    finally:plt.close(fig)

def test_independent_fibers_not_merged():
    n=FiberNetwork([make([-1,0,0,1]),make([-1,0,0,1])])
    fig,ax=plot_cross_section(n,position=0)
    try:assert len(ax.patches)==2 and all(p.get_fill() for p in ax.patches)
    finally:plt.close(fig)

def test_coplanar_run_has_open_ends_and_trace():
    n=FiberNetwork([Fiber(np.array([[0,0,-1],[0,0,0],[0,0,0],[1,0,0],[1,0,1.]]),radius=.1)])
    fig,ax=plot_cross_section(n,position=0)
    try:
        assert len(ax.patches)==2 and not any(p.get_fill() for p in ax.patches)
        assert len(ax.lines)==1
    finally:plt.close(fig)
