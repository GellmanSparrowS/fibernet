# FiberNet 4.92.27

`fibernet.sim.linear_transport.solve_periodic_linear_transport` supports sparse winding-component conductance contrasts up to 1e5. Above 1e4 it checks the resolved current subspace and may use optional graph-only AMG (`fibernet[solid-iterative]`) if CG or directional current acceptance fails. Other limits and the prior contrast-range solver remain unchanged; unresolved cases reject.

See [periodic resistor networks](PERIODIC_LINEAR_TRANSPORT.md) for the lattice/spatial distinction and explicit deformed geometry inputs.
