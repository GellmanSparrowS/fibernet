# Two-member removal analysis

Use `fibernet.analysis.frame_criticality.analyze_frame_pair_compliance` to identify interacting member removals in a fixed, three-dimensional welded frame. The input graph is unchanged.

```python
from fibernet.analysis.frame_criticality import analyze_frame_pair_compliance

result = analyze_frame_pair_compliance(
    graph,
    length_unit="mm",
    fixed_node_ids=clamped_ids,
    load_cases=[
        {"forces_by_id": {loaded_id: (0., 0., 1e-3)}},
        {"moments_by_id": {loaded_id: (0., 1e-6, 0.)}},
    ],
)
print(result.worst_resolved_pair)
print(result.worst_resolved_relative_trace_increase)
print(result.unresolved_count, result.first_unresolved_pair)
```

The load-work matrices are in joules, with rows and columns in load-case order. Each case must include a nonzero free-DOF load. The pilot admits 2–1,200 nodes, 2–3,000 members and radius/length ratios of at most 0.1. The objective is the relative increase in their trace, so changes in load intensity affect the objective. The result reports unresolved pairs separately from the highest resolved compliance. Each individual removal must be resolved before pair screening; otherwise the analysis rejects the batch. Beams between clamped nodes are excluded from the candidate list.

The numerical screen uses a shared stiffness factorization and streamed cross-interaction blocks. A two-member matrix is explicitly solved when the computed bound cannot exclude a better result or a near mechanism. The bound is exact in exact arithmetic; the floating-point guard is not an interval proof.

Scope: straight slender circular Euler–Bernoulli members, isotropic linear elasticity, welded junctions, fixed geometry, zero prescribed clamp displacement and static dead loads. This is prescribed simultaneous removal, not crack propagation or damage evolution.
