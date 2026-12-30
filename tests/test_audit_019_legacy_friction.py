"""FN-AUD-019: legacy state is inspectable, but invalid labels cannot escape."""
import numpy as np
import pytest
from fibernet.core.crosslinks import FrictionCrosslink, CrosslinkState, create_crosslink


def test_legacy_friction_does_not_return_unverified_force_or_energy():
    model=FrictionCrosslink(stiffness=100.,friction_force=1.)
    assert model.k==100. and model.f_friction==1.
    state=CrosslinkState()
    for x in (.030,.005,.005):
        with pytest.raises(NotImplementedError,match='prepare_interlayer_friction'):
            model.compute_force(np.zeros(3),np.array([x,0.,0.]),state)
        with pytest.raises(NotImplementedError,match='prepare_interlayer_friction'):
            model.energy(np.zeros(3),np.array([x,0.,0.]))
    with pytest.raises(ValueError,match='prepare_interlayer_friction'):
        create_crosslink('friction',stiffness=100.,friction_force=1.)
    assert create_crosslink('spring') is not None
