import numpy as np
import pytest
from fibernet.sim._ge_checkpoint_partition import validate_partition


@pytest.mark.parametrize('steps', [3, 7, 8, 15, 33, 97])
def test_generated_adaptive_partition(steps):
    rng = np.random.default_rng(steps)
    accepted, pending = [], [(i/steps, 0) for i in range(1, steps+1)]
    refinements = 0
    while pending:
        t, depth = pending.pop(0)
        last = accepted[-1] if accepted else 0.
        if depth < 6 and refinements < 4*steps and rng.random() < .65:
            pending[:0] = [(.5*(last+t), depth+1), (t, depth+1)]
            refinements += 1
        else:
            accepted.append(t)
        validate_partition(accepted, np.array(pending).reshape(-1, 2), refinements, steps)


@pytest.mark.parametrize('accepted,pending,refinements', [
    ([.25], [[.30, 1], [.5, 1], [.75, 0], [1., 0]], 1),
    ([.25], [[.375, 0], [.5, 1], [.75, 0], [1., 0]], 1),
    ([.25], [[.375, 1], [.5, 1], [.75, 0]], 0),
    ([.25], [[.5, 0], [.75, 0], [1., 0]], 1),
    ([.25, .25], [[.5, 0], [.75, 0], [1., 0]], 1),
])
def test_corrupt_partitions(accepted, pending, refinements):
    with pytest.raises(ValueError):
        validate_partition(accepted, pending, refinements, 4)
