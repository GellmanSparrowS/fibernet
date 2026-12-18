# Explicit transient thermal network (isolated module)

Import `solve_transient_thermal` from `fibernet.sim.transient_thermal`. There is deliberately no root export or replacement of the legacy `simulate_thermal` API.

Supply a `StructureGraph`, complete stable-node-ID maps for `capacity_J_per_K` and `initial_temperature_K`, a complete stable-edge-ID map for `conductance_W_per_K`, and requested `times_s`. Keyword `source_W` is either omitted (all zero) or a complete node map; `fixed_temperature_K` is an ID map or iterable of pairs. Declare geometric `length_unit`, which is provenance only. Node rows are sorted stable IDs; edge rows retain insertion order. Parallel edges remain distinct.

Units are K, J/K, W/K, s and W. Inputs are explicit constant physical parameters, not inferred from material or geometry. Every node needs positive capacity, including fixed nodes. Zero heat conductance is allowed. Sources are nonnegative in this minimal model. Fixed temperatures equal initial values exactly. Disconnected/unanchored components are legal; their initial-value evolution is defined without artificial grounding. The time grid starts at zero and is uniform within the frozen floating-point tolerance; actual interval values are used, not silently rounded.

The method is backward Euler, solving increments and checking the fields reconstructed from returned absolute temperatures. A lost nonzero increment, nonrepresentable heat product, nonfinite result, excessive temperature-rounding allowance, local residual or component energy imbalance is an explicit failure. The local algebraic term is 1e-10 times a node-local energy scale, plus a representation allowance capped at 1e-6 of that scale. There is no universal dimensional absolute floor. See [transport-roundoff-2](transport_roundoff_contract_v2.json) for current numerical acceptance formulas. `thermal_frozen_contract.json` is retained unchanged as the historical capacity-only acceptance contract; its representation formulas are superseded by this amendment.

## Result interpretation

- `temperature_K`: time × node, including the initial frame
- `edge_heat_rate_W`: time × edge, positive from stored node_i to node_j; heat transfer rate, not heat-flux density
- `reservoir_injection_W`: positive external heat input at fixed nodes; zero at free nodes
- `node_stored_heat_change_J`: C(T−T_initial), with the initial reference explicit
- `free_node_residual_J`: backward-Euler interval energy residual; fixed-node entries are unavailable
- `component_energy_residual_J`: component storage change minus source/reservoir heat during that interval
- `node_acceptance_bound_J`, `component_acceptance_bound_J`: actual accepted numerical bounds
- `interval_diagnostics_available`: false at t=0, true thereafter. Unavailable numerical entries are NaN in NumPy arrays, **not valid JSON**. Use `to_dict()` for strict JSON export: it replaces unavailable values with null and preserves the availability mask
- `completed`: all requested intervals passed the discrete numerical checks. It does not certify time accuracy for arbitrary networks
- `provenance_json`: explicit method, units, SciPy version and `time_accuracy_verified=false`

Boundary reactions are legitimate heat inputs, not errors. The t=0 edge field and instantaneous boundary reaction are available, while interval residuals are not. For this model g(ΔT)^2 has units W K; it is not edge heat-generation power and is not returned as such.

For small components, a lost increment can be recovered only if the declared
backward Euler equations prove it is exactly zero. The ordinary residual and
energy checks still apply. Results that use this recovery record
`lost_increment_certificate` in provenance. Nonzero lost increments still fail.

## Failure contract

Invalid input raises `ValueError` before simulation. Numerical failures raise `ThermalSolveError`. Its `partial_result` is a detached, read-only-array prefix containing only accepted frames, with `completed=false`; `attempted_step` and `attempted_time_s` identify the rejected attempt. If initial heat rates cannot be represented, `partial_result=None` and attempted_step=0. No failed trial is appended. Input graph and maps are never mutated.

A conservative representability refusal does not mean the physical system is invalid. It means the requested absolute-temperature output cannot support the frozen numerical checks at that scale. Do not remove that guard merely to return a result.

## Validation scope

The saved two-node, two-parallel-edge reservoir fixture has an independent continuous exponential reference and a separate discrete recurrence. Step refinement is checked against the continuous reference; exact discrete energy accounting alone is insufficient. Dedicated tests exercise floating components, isolated heating, boundary signs, sparse/parallel IDs, invalid inputs, bias loss, underflow and deliberately wrong solves. There are no claims for thermo-mechanics, phase change, radiation, convection, temperature-dependent properties, changing topology or effective conductivity.


## Numerical validation amendment: transport-roundoff-2

Both transport solvers identify this validation contract in provenance. Physical parameters, public arguments/results, sparse solver, backward Euler, algebraic tolerance constants and the thermal 1e-6 representation cap are unchanged.

Thermal allowances now include the effect of rounding each returned absolute temperature on its incident conductive heat transfers. Only the current reconstruction from the previous accepted state is budgeted. Capacity, endpoint reconstruction, flux/product evaluation and accumulation errors are accounted for separately. Component bounds cancel internal free/free reconstruction fluxes and retain only free/fixed cut-edge transfers, plus capacity and actual component diagnostic evaluation. Nonnegative budget arithmetic is rounded conservatively upward, including subnormal products. Physical scalar inputs converted to nonzero subnormal binary64 values are checked by their stored bits before sign/zero decisions and require gradual underflow in the current thread. Arithmetic that depends on subnormal budget values has the same requirement. If a native runtime flushes those values to zero, the solver fails explicitly rather than accepting a zero bound. An active edge also fails if distinct stored endpoint values produce a zero computed temperature or voltage difference. These guards cover the stated input, difference and budget operations, not every possible floating-point environment effect or information lost before/during conversion to binary64. Normal-value budgets and genuine signed-zero operations remain supported; the solver does not change the process floating-point mode. This correction does not turn discrete balance acceptance into a time-convergence claim.

The electrical solver uses a component-local voltage reference and reconstructs absolute voltages before evaluating currents and power. Its existing 32*eps residual margin uses those returned absolute voltages, with a separate field-evaluation allowance. An arbitrarily large voltage offset can make small physical differences unresolved in the returned voltages. Component current and power checks may reject such cases.

### Capacity reconstruction profile: binary64-rn-capacity-rho-1

Transient and coupled electrothermal result provenance includes `thermal_capacity_reconstruction_profile: binary64-rn-capacity-rho-1`. The shared `validation_contract: transport-roundoff-2` label and electrical acceptance contract remain unchanged. Results without the thermal profile field do not identify this revised capacity formula and must not be retrospectively interpreted as using it.

For each free node, the capacity representation allowance is the outward-rounded product `C_i*rho_i`, where `rho_i` is an upward-rounded half-ulp of the returned temperature when the solved increment is nonzero, and zero otherwise. Both thermal callers reconstruct `Tnew = RN(Told + increment)` from the previous accepted binary64 state and retain zero increments at fixed nodes. This replaces the earlier `8*eps*C_i*(abs(Told_i)+abs(Tnew_i))` capacity allowance. Subtraction, product, conduction and component evaluation allowances remain separate.

Public call signatures and result fields are unchanged; provenance gains the profile field. Numerical bounds and accept/reject outcomes can change. Reducing an excessive allowance can avoid an overconservative precision-cap rejection, but the smaller residual bound is not universally more permissive. The `1e-10` algebraic coefficient and `1e-6` local/component precision caps are unchanged.

Very small heat increments at a nonzero absolute temperature can still be lost or exceed the permitted representation-to-heat ratio. Refining the time step can therefore trigger an explicit precision refusal rather than improve the computed trajectory. No dimensional absolute floor, automatic time-step adjustment or tolerance relaxation is introduced. Inspect the partial result and failure reason; a rejected interval is not an accepted state.

This profile bounds only the current reconstruction relative to the previous stored temperature. It does not bound solve, assembly, physical input or historical state error, and is not a forward-accuracy, time-convergence, nonlinear-convergence or coupled-energy certificate. Internal signed-source test fixtures do not expand the public nonnegative-source contract. Representative trajectory and independent balance checks remain necessary for application-specific accuracy claims.

## Graph admission and saved-field binding

The thermal solver shares [the electrical graph admission contract](LINEAR_TRANSPORT_USAGE.md#graph-admission-and-coordinate-provenance).
Every stable ID must fit nonnegative int64, and each node/edge record ID must
match its dictionary key, including isolated nodes and inactive edges. Node
positions are finite numeric triples. Masks (even all-false), booleans, complex
values, text and object arrays are refused before conversion; float64 conversion
cannot overflow or turn a nonzero coordinate into zero. Invalid input raises
`ValueError` before sparse assembly, without producing an accepted prefix.

For valid inputs, the copied positions, input hash, stable row order and thermal
solution are unchanged. This protects the field binding used when reopening a
saved thermal result; it does not authenticate a result or infer material laws.
Use `result.to_dict()` for detached strict-JSON data, then pass the saved object
to `prepare_saved_temperature` for a separately requested mechanics solve.
Unavailable interval diagnostics become JSON null while their availability mask
is retained. No interpolation, unit conversion or mechanical solve happens as
a side effect of the thermal solve or serialization.

### Short contact windows

Run `python -m examples.thermal_contact_windows` from a source checkout to compare
piecewise replay of known contact intervals with endpoint sampling and whole-step
conductance averaging. Carry the temperature state across intervals and check
signed heat per interface, not just total energy. The example prescribes contact
timing rather than detecting it.
