# Batch input validation

`fibernet.batch_simulate(configs, output="results.csv", strain=1.01)` validates the batch's input shape before generating or simulating a case.

## Accepted inputs

Pass a list of dictionaries. Tuples and other sized iterables are also supported: the input is snapshotted once before processing. Each entry must be a mapping with enumerable keys; mapping subclasses remain usable. An object exposing only `.get` cannot prove that unsupported physical inputs are absent, so it is rejected as a failed case. Unsized iterators, including generators, are rejected before consumption; materialize them as a list first.

Without `report_path`, a malformed entry produces an indexed `ValueError`, such as `configs[1] must provide a callable .get method`. All entry shapes are checked before any generation or simulation starts, so a malformed later entry cannot discard earlier case work. Default calls do not require JSON-safe configuration values.

## Optional reports

With `report_path`, the existing stricter report contract is unchanged: original inputs must be a list or tuple of plain dictionaries containing finite, acyclic JSON-safe values with string keys. These checks happen before normalization and retain their report-specific validation errors rather than indexed entry errors. Report destinations must meet the existing path requirements.

## Scope

The batch runs linear FEM stretch only. Pass an explicit ratio in [0.7, 1.3] as strain; omission or a large ratio is rejected before generation. Every case additionally validates executable input fields before generation: supported top-level keys are `unit`, `box`, `grid`, `seed`, `radius` and `kwargs`. Put other pattern_2d options in `kwargs`; unsupported or conflicting fields fail that case with its input index. For per-edge material, custom modulus or custom stable grip IDs call `simulate` directly. Default automatic grips reject coordinate ties. Explicit `grip_policy="extreme_faces"` uses all nodes at the minimum/maximum x, a distinct fixture condition. A report preserves the request and records the resolved pattern_2d call arguments (not a claim that every default affects this geometry), uniform material mode, stretch ratio, backend and the actual selected grip IDs for successful cases. Factory-specific unit_kwargs must be explicit parameters of that factory, not unspecified **kwargs; custom-point geometries do not accept unit_kwargs. Inactive non-default geometry controls are rejected rather than silently ignored. The CSV strain column stores the applied explicit ratio. Genuine generation and simulation failures retain their existing per-case handling. An empty batch still raises `RuntimeError`; when requested, its diagnostic report records an empty, all-failed batch.
