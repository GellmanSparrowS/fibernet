# 梁框架 FEM 公开接口与量纲口径

库端 `simulate(..., backend="fem", mode="stretch", strain=λ)` 的 `strain` 参数在当前 API 中表示**目标伸长比** λ，而不是工程应变；例如 λ=1.01 对应名义伸长 1%。二维梁框架节点有水平、竖直和平面转角三个自由度。每条边按自身半径 r 赋予圆截面积 A=πr² 与截面二次矩 I=πr⁴/4；线性解组装平面梁的轴向和弯曲刚度，位移控制在右侧节点施加沿 x 位移 (λ−1) 乘初始 x 跨度，并约束左侧节点。非线性选项使用原实现的增量更新；其具体收敛及反力近似尚需额外验证，不能与实验材料本构等同。

图的独立平行边代表独立纤维。公开拉伸快捷入口、直接梁组装/求解入口及稀疏梁组装/求解入口现在均默认**保留每个边 ID**，把全部边分别组装到刚度矩阵；若用户为了复现旧的简单图结果显式设置 `deduplicate=True`，则按无序端点对只保留一条边，不能用于独立平行纤维的力学分析。两节点同半径双梁的夹持反力和轴向能量均为单梁的两倍，直接及稀疏刚度组装亦给出相同的双边刚度，为该约束提供解析回归。线性 NumPy/SciPy 梁求解无需 PyTorch；仅当输入为 PyTorch 张量时才需该可选依赖。

统一结果中的 `max_force` 是所有已组装梁的**最大单边轴向力绝对值**，由逐梁截面及轴向应变得到，不是左右夹持反力总和。逐梁有符号轴向力和变形后长度/初始长度数组分别保存在 `edge_forces`、`edge_stretches`；`max_stretch`、`mean_stretch` 与标准差从后者计算，压缩边不会因为取应力绝对值而被误记为拉伸。线性解的夹持反力位于 `metadata["reactions"]`，须按边界节点及 x 分量聚合，并检查平衡；当前二维非线性增量路径的该字段为 `None`，不可聚合或视为零，详见下方可用性约束。`energy` 当前只按轴向应力积分近似，结果元数据标为 `axial_stress_proxy`；它不是包括弯曲、接触或损伤的总功。

本地修正前的非线性梁 FEM 方向性 18 案例位于 `benchmarks/results/recruitment_fem_validation.json`，旧最大边力以固定半径 0.05 换算，不能引用其力值。修正后含真实半径与平行边语义的复算结果位于 `benchmarks/results/recruitment_fem_validation_parallel.json`；18/18 个预设阈值下的贯通判定没有变化，而记录的最大单边轴力为旧值四倍。该结果只支持在两种不同数值假设下检查方向性阈值图，不证明简化求解器在定量力值或实验材料上准确。独立平行边、不同半径和压缩伸长的公开回归位于 `tests/test_fem_parallel_contract.py`。

## Start with explicit small-deformation settings

```python
import fibernet as fn

# SI units: coordinates and radius in m; E in Pa; forces in N.
graph = fn.pattern_2d(unit="honeycomb", box=(10, 10), grid=(2, 2), radius=0.05)
result = fn.simulate(
    graph, backend="fem", mode="stretch", stretch_ratio=1.01,
    nonlinear=False, E=1e9, nu=0.3,
)
```

Here `stretch_ratio=1.01` is 1% extension, `nu` is dimensionless, and displacement
is in m. These illustrative parameters are not an experimental calibration.
The shortcut still defaults to a stretch ratio of 2.0 for compatibility.
In 2-D, `nonlinear=None` selects incremental updated-geometry linear solves when
|λ−1|>0.3; explicit `nonlinear=True` selects them at any ratio. Both selections
warn that this is an experimental model with unverified final nonlinear
equilibrium and unavailable final stiffness, reactions and nodal moments.
With `nonlinear=False`, the solver stays linear even at large stretch and warns
when |λ−1|>0.3. The warnings describe the actual branch; they do not change its
numerical results. The legacy 0.3 switch is not a validated small-deformation
limit. A call without a warning still needs an appropriate model and loading.

## Uniform isotropic material admission

`BeamFrameFEM(E=..., nu=...)` requires finite Python/NumPy real scalars, excluding
booleans: `E > 0` and `-1 < nu < 0.5`. The derived shear modulus
`E / (2 * (1 + nu))` must also remain finite and positive. Invalid values raise
`ValueError` at construction, before graph conversion, stiffness assembly or
solving, including through `simulate(..., backend="fem", mode="stretch")`.
Negative Poisson ratios inside this range remain supported. This validates the
uniform isotropic constitutive parameters; it does not certify model applicability
or equilibrium. In default uniform mode, explicit constructor parameters still
take precedence over descriptive edge `Material` values. FEM history still uses its explicit
`LinearViscoelasticMaterial` law rather than the constructor's static `E`.

Finite admitted parameters can still overflow when combined with geometry.
The 2-D and 3-D assemblers reject nonfinite beam lengths, local stiffness,
transformed stiffness and summed sparse stiffness before solving. These are
calculation failures, distinct from invalid material inputs; nonfinite entries
are never silently treated as zero stiffness.

## Full linear beam energy

Linear 2-D/3-D results also carry an additive `beam_energy` record, retained in
`SimResult.metadata["beam_energy"]` and summary/detailed JSON. Its finite,
nonnegative `strain_energy` is `0.5 * u.T @ K_physical @ u`, including bending
and (3-D) torsion but excluding the numerical diagonal. `SimResult.energy`
remains the axial-stress proxy. Nonlinear final energy is explicitly unavailable;
no inner increment is relabeled as total energy. See [full beam energy](linear_beam_energy.rst)
for availability, units, copying and the physical-work correction.

## Opt-in per-edge linear elasticity

`simulate(..., backend="fem", material_mode="graph", nonlinear=False,
length_unit="m")` uses every edge's isotropic Material E/nu and derived G.
The facade rejects simultaneous explicit E/nu. Default uniform behavior is
unchanged. Direct linear raw solves accept an original-row `edge_materials`
sequence; 3-D torsional stiffness uses each member's derived G. The graph path
requires metre geometry and Pa moduli, without inferring or converting units.
It rejects nonplanar 2-D geometry and members shorter than the raw solver's
1e-12 omission threshold. See [the full contract and runnable example](heterogeneous_fem.rst).

Missing/custom materials, tensors and inconsistent stored shear moduli reject.
Only linear isotropic E/nu/G are consumed; welded joints and circular sections
are unchanged. Effective values and selected edge identity are retained in
`material_contract` metadata. The axial proxy uses the captured per-edge E,
not the current graph material or converter's uniform E. No nonlinear,
viscoelastic-history, failure or interface extension is implied.

## Circular-section radius admission

`BeamFrameFEM.section_properties` requires a finite positive Python/NumPy real
scalar radius. Zero, negative values, booleans, strings, complex values, arrays
and duration scalars are rejected with `ValueError`. Circular area and moments
of area must remain finite and positive in float64 arithmetic. Integer and
lower-precision NumPy radii are evaluated in float64 to avoid integer-power
overflow or premature low-precision underflow. The returned `r` field retains
the caller's original scalar.

`graph_to_fem_input`, and hence the direct and easy FEM stretch shortcuts,
validate each original edge radius before constructing a NumPy radius array
or selecting the solver. This prevents mixed boolean/float records from being
silently converted into numeric radii. Direct 2-D and 3-D `BeamFrameFEM` solves
use the same check when forming each participating section. Invalid inputs do
not mutate the graph. This contract is specific to `BeamFrameFEM`; it does not
change `StructureGraph` storage, generator admission, or the separate
`SparseBeamFrameFEM` implementation.

Previously, negative radii could produce the same stiffness as positive radii,
boolean radii could become one, and zero radii could produce invalid stress
divisions. Those outputs should be recomputed with physically meaningful
sections, rather than repaired by taking absolute values or replacing zeros.

Coordinates and radii must use the same chosen length unit. No unit conversion
is inferred: for N and metres use `E` in N/m²; for N and millimetres use `E` in
N/mm². In default uniform mode, stored edge `Material` does not override
explicit `E` or `nu`. The
regression `tests/test_fem_radius_admission.py` checks a metre/millimetre axial
bar pair with the caller explicitly converting both geometry and modulus, and
generated 2-D/3-D graphs through material-preserving serialization, FEM and
result save/reload. These are software interoperability checks, not a material
calibration or general unit-invariance proof for regularized solves.

## FEM automatic grip fraction

For FEM stretch, `pct` is a fraction of node rows per side, not a percentage
written as an integer: use `pct=0.10` for 10%, not `pct=10`. The default remains
0.10. `BeamFrameFEM.graph_to_fem_input`, and therefore both
`BeamFrameFEM.stretch_test` and `simulate(..., backend="fem", mode="stretch")`,
require a finite Python/NumPy integer or floating scalar in `[0, 0.5]`, excluding
booleans and duration scalars such as `numpy.timedelta64`, and at least two graph
nodes. Invalid values raise `ValueError` before raw FEM assembly or solving.

Selection uses `max(floor(n_nodes * pct), 1)` rows at each
end of the coordinate sort. In particular, `pct=0` retains the legacy minimum
of one node per side. The admitted range keeps opposite grip row sets disjoint;
it does not redefine coordinate ties as geometric boundary faces. Existing
argsort ordering, graph insertion-order rows and stable node identities are
unchanged. NumPy fractions use their represented numeric values without
narrowing the node count; `longdouble` precision is retained. Default Python
float selections are unchanged.

This contract is limited to FEM graph input conversion and its stretch
shortcuts; other backends and fixed-tolerance selection keep their existing
behavior.

## Explicit FEM stretch grips

Pass `grip_node_ids={"left": left_ids, "right": right_ids}` to
`BeamFrameFEM.stretch_test` or the FEM stretch facade to hold the same nodes after
reordering or when comparing material layouts. Each side must contain existing
stable node IDs, without duplicates or overlap; every left node must lie at a
smaller x coordinate than every right node. The sides may have different counts.

Do not combine these IDs with a nondefault `pct`. The prescribed right-side
travel remains `(stretch_ratio - 1) * (x_max - x_min)` for the full specimen,
not the distance between the selected grip nodes.

## Public shortcut dimension selection

`simulate(graph, backend="fem")` selects the existing beam solver from
`graph.dimension` when `dim` is omitted. A planar graph still uses the 2D model,
including when its stored coordinates have a zero z column. A generated 3D
graph uses six nodal degrees of freedom and the existing 3D linear beam solver.
An explicit `dim=2` or `dim=3` remains an override; other values are rejected.
The lower-level `BeamFrameFEM.stretch_test` default is unchanged.

Earlier easy-API versions silently used the lower-level default `dim=2` for
3D inputs. That projected the geometry and could omit beams with zero projected
length. Historical 3D shortcut outputs without an explicit dimension should be
recomputed before interpretation. This is a software model-selection correction,
not evidence of improved experimental agreement. The 3D solver remains linear;
selecting it does not introduce a nonlinear 3D formulation.

## Incremental nonlinear result availability

The 2D `solve_2d_nonlinear` path uses
`incremental_updated_geometry_linear_solves`. This availability guard does not
change its assembly, iteration order, or physical formulation. It does not establish
nonlinear equilibrium. In the raw result, `K`, `reactions`, and `node_moment` are
now `None`: their previous values belonged to the last inner linear increment,
not the accumulated displacement state. They must not be aggregated as final
clamp reactions or interpreted as physical zeros. No original-stiffness-times-total-
displacement replacement is supplied.

`field_status` explicitly describes each unavailable field with
`status="not_supported"`, its model, and these machine-readable reasons:

- `K`: `final_nonlinear_stiffness_not_recovered`
- `reactions`: `final_nonlinear_equilibrium_reactions_not_recovered`
- `node_moment`: `final_total_nodal_moments_not_recovered`

The existing recovery of `sigma_axial`, `sigma_bending`, `sigma_total`, `moments`,
`edge_forces`, and `node_stress` is unchanged but labeled `status="approximate"`
and `approximation="original_geometry_total_displacement_linear_reference"`.
These are original-geometry, total-displacement linear-reference estimates, not
verified nonlinear equilibrium stress/resultants. The unified result's signed
axial `edge_forces` inherits this label; its full `beam_resultants` metadata has
an explicit matching label. The energy remains `energy_kind="axial_stress_proxy"`
and must not be interpreted as a validated nonlinear stored energy.

`solver_status.equilibrium` is always `"unverified"` on this path. Per-step
`update_norm`, `update_threshold`, `update_criterion_met`, `iterations`, and
`iteration_limit_reached` describe only the existing translation-update stop
criterion. A limit is reported when the criterion was not met by `max_iter`;
meeting it on the final allowed iteration does not report a limit stop. Neither
case establishes equilibrium convergence. `update_criterion_is_equilibrium_check`
is false. Raw history's `max_disp` describes accumulated translation, whereas
`max_stress` is from the last inner linear increment; `history_field_scope`
records this distinction without changing historical values.

`to_sim_result` preserves availability and solver status in metadata, along with
null unavailable fields. Both existing summary and full JSON exports retain
these values and node/edge identity maps. Full JSON also carries the displacement
arrays needed for rendering. The renderer skips null reaction metadata and does
not synthesize replacement values. Linear 2D/3D outputs and metadata are
unchanged. Historical raw results and files without these status objects retain
unknown/legacy validity: absence does not certify them or convert old zero arrays
to missing fields.

Consumer limit: the standalone research exporter
`scripts/deformation_test/run_large_deformation_fem.py` safely writes null
reactions, verified using its real `run_fem_2d` function and nonlinear solver.
It does not yet copy `field_status` or `solver_status`, and its force aggregation
uses the approximate recovered edge resultants. Its JSON must therefore not be
used as proof of nonlinear reaction availability or equilibrium. Batch CSV
summaries likewise omit complete solver/availability provenance. These separate
export schema changes are outside this guard. Regression coverage is in
`tests/test_nonlinear_result_availability.py`; it is output-contract coverage,
not nonlinear physics validation.

Nonlinear iteration controls are validated before any solve: `n_steps` and
`max_iter` must be positive integers (including NumPy integer scalars, excluding
booleans), and `tol` must be a finite nonnegative real number (excluding booleans
and strings). Zero tolerance is allowed: the existing strict comparison cannot
be satisfied, so each step exhausts its iteration limit. Invalid controls raise
`ValueError` rather than divide by zero or return an uninitialized last result.
This validation does not add a finite-rotation or constitutive benchmark.

## Direct loads and material scope

Graph-based beam inputs accept straight members between actual graph nodes.
Nonempty edge-owned `internal_points` are rejected before array conversion,
including collinear visualization points. The beam assembly does not use these
points as finite-element nodes. To model a curved centerline with straight
elements, supply actual intermediate graph nodes, their connections, and the
intended joint and material assumptions. This discretization still requires
resolution and mechanical-model checks.

Earlier graph-based stretch calls ignored `internal_points` and solved the
endpoint chord while rendering could show the curve. Results from those inputs
should be recomputed with an explicitly constructed beam mesh.

`BeamFrameFEM.solve_2d` accepts `forces` with exactly `(N, 2)` columns
`Fx, Fy`; `solve_3d` requires `(N, 3)` columns `Fx, Fy, Fz`. Rows follow
`node_pos` array order, not numerical stable node IDs. `None` means zero load.
For linear `solve_3d`, supply applied couples separately as `moments` with
shape `(N, 3)`, in force × length units (N·m for SI). Extra rotational
columns are still rejected in `forces`. The 2D and nonlinear load interfaces
are unchanged. See the [force-shape contract](architecture/fem-force-shape-contract.md).

By default, this beam backend uses solver-wide `E` and `nu`, with `G=E/[2(1+nu)]`,
and per-edge radii. The public FEM shortcut defaults to `E=1e9`, `nu=0.3`
unless explicitly supplied. Stored graph `Material` records, including tensors
and unequal per-edge moduli, are not automatically applied as heterogeneous beam
constitutive parameters. The linear graph-material option described above must
be selected explicitly; stored tensors remain unsupported in that option.
These statements concern `BeamFrameFEM`, not every other backend.

Use consistent length and force units: translations have length units, rotations
are in radians, forces have force units and couples have force-times-length units.
`E` has force/length² units. No automatic geometry or material unit conversion is
performed; entering an SI modulus with geometry numerically in millimetres does
not produce an SI-consistent model without explicit conversion.

For the linear residual/status fields and a bounded usage example, see the
[linear FEM diagnostics usage guide](architecture/fem-linear-diagnostics-usage.md).
