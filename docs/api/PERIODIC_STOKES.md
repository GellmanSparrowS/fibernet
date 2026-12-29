# Periodic pore flow

Use the same x-periodic Stokes or Darcy interface for larger conforming
tetrahedral pore meshes, with the optional iterative backend:

```python
from fibernet.sim.tet4_pore import solve_x_periodic_stokes

flow = solve_x_periodic_stokes(
    pore,
    viscosity_Pa_s=1e-3,
    pressure_gradient_Pa_per_m=500.0,
    solver="amg-minres",
    workspace_limit_bytes=6 * 1024**3,
)
```

Install `fibernet[solid-iterative,pore-flow]`. The default remains the direct
solver. The opt-in backend also supports Darcy and matched geometry
comparisons. It retains the original boundary, continuity, power and
flow checks; iterative failure does not fall back to direct factorization.
The workspace estimate is an admission budget, not a process-memory bound.
