# FiberNet 4.92.26

Use `fibernet.sim.electrostatics.advance_passive_charge` to advance charge and Joule heat over a fixed electrical interval. Explicit canonical CSR adjacency and positive diagonal inverse capacitance support up to two million ordered rows and six million physical branches; dense mutual capacitance remains limited to 128 rows.

A bounded high-precision route handles otherwise unresolved small high-dynamic-range components (up to 32 rows each, 32 components, sum of squared sizes at most 4096). Other unresolved rates, intervals, cancellation and range remain explicit failures. Numeric inputs are checked before float64 coercion. Capacitance, geometry, contact and leakage laws remain explicit caller inputs.
