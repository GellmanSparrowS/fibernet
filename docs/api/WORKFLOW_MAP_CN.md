# FiberNet 接口关系导航

[返回首页](../../README_CN.md) · [English](WORKFLOW_MAP.md)

<!-- locale:zh:start -->
<!-- api-navigation:zh:slot --><!-- api-navigation:zh:start -->

## API 关系导航

按 7 类工作流程浏览 93 个代表性接口。展开查看命名空间、输入输出及关系。模块清单：[`code_registry.json`](../../code_registry.json)。

![按工作流程查看接口之间的有向数据传递。完整文字表见下方。](../media/ui/api-relationship-map-zh.svg)

静态有向弦图，非交互或运行时调用图。展开下方接口查看关系；完整传递契约见表。

<details>
<summary>完整数据传递表 · 120 条</summary>

dataflow 由调用方衔接，非自动转换或运行时调用；源码列链接到两端声明。

| 来源接口 | 目标接口 | 数据传递契约 | 源码参考 |
| --- | --- | --- | --- |
| [`octet_fcc_v1`][z4] | [`StructureGraph`][z1] | 生成版本化几何 | [来源][zs4] / [目标][zs1] |
| [`pattern_2d`][z2] | [`StructureGraph`][z1] | 生成二维图 | [来源][zs2] / [目标][zs1] |
| [`pattern_3d`][z3] | [`StructureGraph`][z1] | 生成三维图 | [来源][zs3] / [目标][zs1] |
| [`register_unit`][z5] | [`pattern_2d`][z2] | 注册基元工厂 | [来源][zs5] / [目标][zs2] |
| [`tile_2d`][z6] | [`StructureGraph`][z1] | 传入焊接后的图，保留独立的物理平行边。 | [来源][zs6] / [目标][zs1] |
| [`prepare_nodal_controls`][z13] | [`PreparedNodalControls`][z14] | 返回已准备的控制 | [来源][zs13] / [目标][zs14] |
| [`StructureGraph.with_edge_materials`][z53] | [`BeamFrameFEM`][z19] | 把修改后的图传入 stretch_test(..., nonlinear=False, material_mode='graph', length_unit='m') | [来源][zs53] / [目标][zs19] |
| [`BilinearPointJunction`][z72] | [`simulate_fiber_sphere_adhesion`][z70] | 为指定交点或预设断裂位置传入各自的材料律。 | [来源][zs72] / [目标][zs70] |
| [`StructureGraph`][z1] | [`FractureSolver.run`][z69] | 用稳定 ID 指定焊接直梁、夹持节点和初始缺口 | [来源][zs1] / [目标][zs69] |
| [`StructureGraph`][z1] | [`prepare_nodal_controls`][z13] | 绑定支座与载荷 ID | [来源][zs1] / [目标][zs13] |
| [`StructureGraph`][z1] | [`render_deformation`][z52] | 原图与调用方提供的变形图 | [来源][zs1] / [目标][zs52] |
| [`StructureGraph`][z1] | [`prepare_deformed_transport_3d`][z54] | 三维直杆参考几何，明确长度单位 | [来源][zs1] / [目标][zs54] |
| [`StructureGraph`][z1] | [`StructureGraph.with_edge_materials`][z53] | 在共享结构图上按 ID 选物理边 | [来源][zs1] / [目标][zs53] |
| [`StructureGraph`][z1] | [`GraphFeatureExtractor`][z28] | 传入符合条件且无物理平行边的图；旧版特征模式会拒绝物理平行边。 | [来源][zs1] / [目标][zs28] |
| [`StructureGraph`][z1] | [`prepare_interlayer_friction`][z87] | 传递两个不相交的直纤维组。 | [来源][zs1] / [目标][zs87] |
| [`StructureGraph`][z1] | [`InterlayerFiberContact`][z73] | 将图分成两组不共用节点的边。 | [来源][zs1] / [目标][zs73] |
| [`StructureGraph`][z1] | [`PlanarFiberContact`][z85] | 传递三维直纤维几何。 | [来源][zs1] / [目标][zs85] |
| [`StructureGraph`][z1] | [`simulate_fiber_sphere_adhesion`][z70] | 传入符合条件的直纤维图，并显式指定质量和接触参数。 | [来源][zs1] / [目标][zs70] |
| [`StructureGraph`][z1] | [`split_straight_spans`][z71] | 按稳定物理边 ID 选择内部断点。 | [来源][zs1] / [目标][zs71] |
| [`StructureGraph`][z1] | [`Fixed-charge loads`][z79] | 传入三维图的直边 | [来源][zs1] / [目标][zs79] |
| [`StructureGraph`][z1] | [`solve_geometrically_exact_frame_3d`][z20] | 稳定几何与支座 ID。 | [来源][zs1] / [目标][zs20] |
| [`StructureGraph`][z1] | [`graph_batch`][z33] | 创建主结构图快照 | [来源][zs1] / [目标][zs33] |
| [`StructureGraph`][z1] | [`prepare_harmonic_beads`][z26] | 直边三维几何 | [来源][zs1] / [目标][zs26] |
| [`StructureGraph`][z1] | [`StructureGraph.to_networkx_lossless`][z50] | 携带原生记录的 MultiGraph 视图 | [来源][zs1] / [目标][zs50] |
| [`StructureGraph`][z1] | [`analyze_geometry_paths`][z31] | 已保存的 XYZ 几何 | [来源][zs1] / [目标][zs31] |
| [`StructureGraph`][z1] | [`homogenize_periodic_frame`][z22] | 指定晶胞与周期平移。 | [来源][zs1] / [目标][zs22] |
| [`StructureGraph`][z1] | [`homogenize_periodic_creep_frame`][z83] | 周期拓扑及稳定边 ID | [来源][zs1] / [目标][zs83] |
| [`StructureGraph`][z1] | [`homogenize_periodic_frame_history`][z91] | 显式指定周期胞及稳定ID。 | [来源][zs1] / [目标][zs91] |
| [`StructureGraph`][z1] | [`homogenize_periodic_frame_history_cases`][z92] | 显式指定周期胞及稳定ID。 | [来源][zs1] / [目标][zs92] |
| [`StructureGraph`][z1] | [`homogenize_periodic_relaxation_frame`][z82] | 周期拓扑及稳定边 ID | [来源][zs1] / [目标][zs82] |
| [`StructureGraph`][z1] | [`homogenize_periodic_viscoelastic_frame`][z81] | 周期拓扑及稳定边 ID | [来源][zs1] / [目标][zs81] |
| [`StructureGraph`][z1] | [`solve_periodic_geometrically_exact_frame_3d`][z21] | 指定周期提升几何及工程宏观应变。 | [来源][zs1] / [目标][zs21] |
| [`StructureGraph`][z1] | [`solve_periodic_linear_transport`][z80] | 周期拓扑及稳定边 ID | [来源][zs1] / [目标][zs80] |
| [`StructureGraph`][z1] | [`Prepared electrostatics`][z93] | 准备固定带电边拓扑 | [来源][zs1] / [目标][zs93] |
| [`StructureGraph`][z1] | [`ReducedBeamSolver`][z23] | 同一 XY 平面；拒绝非空 internal_points；调用方需先准备实际图节点与直边 | [来源][zs1] / [目标][zs23] |
| [`StructureGraph`][z1] | [`manufacturing_from_graph`][z44] | 连通全偶度图 | [来源][zs1] / [目标][zs44] |
| [`StructureGraph`][z1] | [`StructureGraph.save_json`][z48] | 原生图序列化 | [来源][zs1] / [目标][zs48] |
| [`StructureGraph`][z1] | [`show`][z51] | 图声明的维度 | [来源][zs1] / [目标][zs51] |
| [`StructureGraph`][z1] | [`simulate`][z17] | 几何输入；spring/taichi 默认采用 reject_internal_points；显式 endpoint_chord 只计算端点弦 | [来源][zs1] / [目标][zs17] |
| [`StructureGraph`][z1] | [`SnapshotFeatureExtractor`][z29] | extract_graph(graph) | [来源][zs1] / [目标][zs29] |
| [`StructureGraph`][z1] | [`tile_2d`][z6] | 基元图输入 | [来源][zs1] / [目标][zs6] |
| [`StructureGraph`][z1] | [`analyze_topology`][z30] | 物理拓扑 | [来源][zs1] / [目标][zs30] |
| [`StructureGraph`][z1] | [`manufacturing_trails_from_graph`][z46] | 允许奇度节点的连通图 | [来源][zs1] / [目标][zs46] |
| [`StructureGraph`][z1] | [`solve_linear_transport`][z24] | 几何与稳定 ID | [来源][zs1] / [目标][zs24] |
| [`StructureGraph`][z1] | [`write_vtu_bundle`][z75] | 传入不含边内部点的图，指定长度单位及新目录。 | [来源][zs1] / [目标][zs75] |
| [`StructureGraph`][z1] | [`write_polyline_vtu_bundle`][z76] | 传入保留原顺序采样点的图，并保留各段与源边的对应关系。 | [来源][zs1] / [目标][zs76] |
| [`Material`][z10] | [`StructureGraph.with_edge_materials`][z53] | 传入 Material 或覆盖指定属性 | [来源][zs10] / [目标][zs53] |
| [`Material`][z10] | [`pattern_2d`][z2] | 显式材料参数 | [来源][zs10] / [目标][zs2] |
| [`Material`][z10] | [`pattern_3d`][z3] | 显式材料参数 | [来源][zs10] / [目标][zs3] |
| [`PreparedNodalControls`][z14] | [`BeamFrameFEM`][z19] | 通过 fem_kwargs(graph) 传入原始求解 | [来源][zs14] / [目标][zs19] |
| [`PreparedNodalControls`][z14] | [`TaichiEngine`][z18] | taichi_kwargs(graph) | [来源][zs14] / [目标][zs18] |
| [`SimResult`][z15] | [`prepare_deformed_transport_3d`][z54] | 将完整 xyz 位移转换为米，并显式按参考图节点 ID 建立映射 | [来源][zs15] / [目标][zs54] |
| [`Tet4Bundle`][z56] | [`solve_dc_tet4`][z60] | 已校验的实体网格，按材料 ID 提供独立电导率表 | [来源][zs56] / [目标][zs60] |
| [`Tet4Bundle`][z56] | [`compare_tet4_resistance`][z77] | 传入未变形参考网格，并明确指定参考和改变后的电导率表 | [来源][zs56] / [目标][zs77] |
| [`Tet4Bundle`][z56] | [`solve_hyperelastic_tet4`][z88] | 传入参考实体。 | [来源][zs56] / [目标][zs88] |
| [`Tet4Bundle`][z56] | [`solve_modal_tet4`][z68] | 在弹性网格之外，按节点 ID 指定约束、按材料 ID 指定密度 | [来源][zs56] / [目标][zs68] |
| [`Tet4Bundle`][z56] | [`solve_open_pressure_stokes`][z66] | 传入一套符合条件的固定孔隙网格和一组压降、黏度参数 | [来源][zs56] / [目标][zs66] |
| [`Tet4Bundle`][z56] | [`sweep_open_pressure_stokes`][z67] | 传入一套符合条件的固定孔隙网格及驱动参数 | [来源][zs56] / [目标][zs67] |
| [`Tet4Bundle`][z56] | [`solve_x_periodic_stokes`][z65] | 传入 X 向两端周期匹配的流体网格，而非固体纤维网格。 | [来源][zs56] / [目标][zs65] |
| [`Tet4Bundle`][z56] | [`prepare_conforming_pore_wall`][z62] | 分别传入参考实体和孔隙网格，确保单位一致、界面共形 | [来源][zs56] / [目标][zs62] |
| [`Tet4Bundle`][z56] | [`solve_static_tet4`][z58] | 已校验的参考实体及其弹性材料定义 | [来源][zs56] / [目标][zs58] |
| [`Tet4Bundle`][z56] | [`solve_static_tet4_load_cases`][z59] | 使用同一实体，保持几何、弹性材料和约束方向不变 | [来源][zs56] / [目标][zs59] |
| [`Tet4Bundle`][z56] | [`nodal_forces_from_traction`][z57] | 在参考实体上按稳定节点 ID 选取外表面三角形 | [来源][zs56] / [目标][zs57] |
| [`Tet4Bundle`][z56] | [`solve_terminal_dc_tet4`][z61] | 传入单个连通实体网格，另行指定各电极组的稳定节点 ID 和净电流。 | [来源][zs56] / [目标][zs61] |
| [`LinearViscoelasticMaterial`][z11] | [`BeamFrameFEM`][z19] | history(material=...) | [来源][zs11] / [目标][zs19] |
| [`LinearViscoelasticMaterial`][z11] | [`homogenize_periodic_frame_history`][z91] | 传入被动 Maxwell 谱，必要时显式按边赋值。 | [来源][zs11] / [目标][zs91] |
| [`LinearViscoelasticMaterial`][z11] | [`homogenize_periodic_frame_history_cases`][z92] | 传入被动 Maxwell 谱，必要时显式按边赋值。 | [来源][zs11] / [目标][zs92] |
| [`FractureSolver.run`][z69] | [`solve_linear_transport`][z24] | 按原始边 ID 排序对齐有效边掩码，将断边电导置零，保持参考几何和电极不变 | [来源][zs69] / [目标][zs24] |
| [`conductance_from_segment_arclengths`][z55] | [`solve_linear_transport`][z24] | 将稳定边电导（S）传入独立直流求解。 | [来源][zs55] / [目标][zs24] |
| [`prepare_deformed_transport_3d`][z54] | [`solve_linear_transport`][z24] | 传入变形图和更新的边电导（S），另行指定电极电压 | [来源][zs54] / [目标][zs24] |
| [`BeamFrameFEM`][z19] | [`SimResult`][z15] | 通过 to_sim_result(...) 转换 | [来源][zs19] / [目标][zs15] |
| [`InterlayerFiberContact`][z73] | [`InterlayerFiberContact.evaluate`][z74] | 用已准备的接触评估器调用 evaluate。 | [来源][zs73] / [目标][zs74] |
| [`PlanarFiberContact`][z85] | [`PlanarFiberContact.evaluate`][z86] | 评估指定姿态。 | [来源][zs85] / [目标][zs86] |
| [`split_straight_spans`][z71] | [`simulate_fiber_sphere_adhesion`][z70] | 转移边属性并重算节点质量后，传入拆分后的图与接缝节点。 | [来源][zs71] / [目标][zs70] |
| [`Fixed-charge loads`][z79] | [`BeamFrameFEM`][z19] | 按节点 ID 准备节点力，再调用三维梁求解 | [来源][zs79] / [目标][zs19] |
| [`solve_geometrically_exact_frame_3d`][z20] | [`conductance_from_segment_arclengths`][z55] | 按边打包初始及变形的分段弧长。 | [来源][zs20] / [目标][zs55] |
| [`solve_geometrically_exact_frame_3d`][z20] | [`solve_linear_transport`][z24] | 用弧长、截面积和电导率计算边电导。 | [来源][zs20] / [目标][zs24] |
| [`prepare_harmonic_beads`][z26] | [`LAMMPSTask`][z27] | PreparedRun | [来源][zs26] / [目标][zs27] |
| [`homogenize_periodic_frame`][z22] | [`solve_periodic_linear_transport`][z80] | 由宏观应变与微观力热位移更新几何，再明确指定边电导规律。 | [来源][zs22] / [目标][zs80] |
| [`homogenize_periodic_frame`][z22] | [`solve_static_tet4`][z58] | 数值可分辨、正定的三维刚度经 Material 按工程 Voigt 顺序传参；另行划分网格。 | [来源][zs22] / [目标][zs58] |
| [`solve_periodic_linear_transport`][z80] | [`solve_dc_tet4`][z60] | 将可分辨的 SPD 有效电导张量显式赋给代表性实体材料 ID。 | [来源][zs80] / [目标][zs60] |
| [`Prepared electrostatics`][z93] | [`BeamFrameFEM`][z19] | 计算更新几何的载荷并传入力学 | [来源][zs93] / [目标][zs19] |
| [`ReducedBeamSolver`][z23] | [`PlanarPhysicalDataset`][z35] | 所配置的物理标签 | [来源][zs23] / [目标][zs35] |
| [`ReducedBeamSolver`][z23] | [`analyze_tensile_recruitment`][z32] | 提取对齐的应变、边与夹持数组 | [来源][zs23] / [目标][zs32] |
| [`simulate`][z17] | [`BeamFrameFEM`][z19] | fem 路径 | [来源][zs17] / [目标][zs19] |
| [`simulate`][z17] | [`SimResult`][z15] | 受支持的力学结果 | [来源][zs17] / [目标][zs15] |
| [`simulate`][z17] | [`TaichiEngine`][z18] | spring/taichi 路径 | [来源][zs17] / [目标][zs18] |
| [`TaichiEngine`][z18] | [`SimResult`][z15] | 弹簧结果 | [来源][zs18] / [目标][zs15] |
| [`solve_hyperelastic_tet4`][z88] | [`remesh_conforming_pore_wall`][z89] | 使用已求得的SI位移与稳定ID。 | [来源][zs88] / [目标][zs89] |
| [`solve_modal_tet4`][z68] | [`solve_dc_tet4`][z60] | 选定振型幅值，按稳定节点 ID 对齐位移，把米换为网格单位并检查单元取向；保持电极 ID 和电导率不变。 | [来源][zs68] / [目标][zs60] |
| [`solve_modal_tet4`][z68] | [`tet4_geometric_resistance_sensitivity`][z78] | 给振型方向指定以米为单位的实际幅值；对齐节点行，保持电导率和电极不变。 | [来源][zs68] / [目标][zs78] |
| [`remesh_conforming_pore_wall`][z89] | [`prepare_conforming_pore_wall`][z62] | 用匹配变形实体重新准备壁面。 | [来源][zs89] / [目标][zs62] |
| [`prepare_conforming_pore_wall`][z62] | [`PoreWallMotion.solve_fluid_load`][z90] | 评价当前匹配孔隙。 | [来源][zs62] / [目标][zs90] |
| [`prepare_conforming_pore_wall`][z62] | [`PoreWallMotion.solve_static_and_deform`][z63] | 在已准备的 PoreWallMotion 上用同一参考实体求解 | [来源][zs62] / [目标][zs63] |
| [`PoreWallMotion.solve_fluid_load`][z90] | [`solve_hyperelastic_tet4`][z88] | 按实体ID映射返回力，由调用者迭代。 | [来源][zs90] / [目标][zs88] |
| [`solve_static_tet4`][z58] | [`solve_dc_tet4`][z60] | 按参考节点 ID 对齐位移，将米换为网格单位，检查单元取向后再求解变形实体直流 | [来源][zs58] / [目标][zs60] |
| [`solve_static_tet4`][z58] | [`compare_tet4_resistance`][z77] | 传入同一参考实体的 displacement_m 和对应 node_ids，另行指定固定电极电压 | [来源][zs58] / [目标][zs77] |
| [`solve_static_tet4`][z58] | [`tet4_geometric_resistance_sensitivity`][z78] | 使用同一参考网格及节点 ID，将静力位移（m）作为求导方向。 | [来源][zs58] / [目标][zs78] |
| [`solve_static_tet4`][z58] | [`solve_terminal_dc_tet4`][z61] | 按参考节点 ID 对齐位移并将米换为网格单位；检查单元取向，保留电极组 ID，令净电流总和为零。 | [来源][zs58] / [目标][zs61] |
| [`PoreWallMotion.solve_static_and_deform`][z63] | [`solve_matched_open_pressure_stokes`][z64] | 传入返回的变形孔隙与原参考孔隙，另行指定压降和黏度 | [来源][zs63] / [目标][zs64] |
| [`nodal_forces_from_traction`][z57] | [`solve_static_tet4`][z58] | 在同一网格上将节点力（N）传入 forces_by_id，另行指定约束 | [来源][zs57] / [目标][zs58] |
| [`nodal_forces_from_traction`][z57] | [`solve_static_tet4_load_cases`][z59] | 把每组参考面牵引转换成节点力映射，再按工况顺序放入 force_cases 列表或元组 | [来源][zs57] / [目标][zs59] |
| [`nodal_forces_from_traction`][z57] | [`PoreWallMotion.solve_static_and_deform`][z63] | 使用同一实体参考网格，将转换后的节点力（N）传入 forces_by_id | [来源][zs57] / [目标][zs63] |
| [`solve_terminal_dc_tet4`][z61] | [`solve_dc_tet4`][z60] | 保留网格和电导率；将端电压施加到对应电极的每个节点，包括感测电极。 | [来源][zs61] / [目标][zs60] |
| [`solve_linear_transport`][z24] | [`run_joule_heating`][z25] | 以电结果构造热源 | [来源][zs24] / [目标][zs25] |
| [`solve_linear_transport`][z24] | [`write_vtu_bundle`][z75] | 在同一张图上按稳定 ID 对应电势和有符号电流，提供完整的节点及单元映射。 | [来源][zs24] / [目标][zs75] |
| [`GraphFeatureExtractor`][z28] | [`FiberNetDataset`][z34] | 将特征值与 feature_contract 元数据封装为 DatasetSample 记录 | [来源][zs28] / [目标][zs34] |
| [`CurveInverseDesigner`][z38] | [`ReducedBeamSolver`][z23] | 默认候选评估器 | [来源][zs38] / [目标][zs23] |
| [`graph_batch`][z33] | [`GraphBatch`][z16] | 返回 GraphBatch | [来源][zs33] / [目标][zs16] |
| [`light_features`][z36] | [`PhysicalRegressor`][z37] | 将 14 维向量逐行组成 X，并提供对应的 Y 标签 | [来源][zs36] / [目标][zs37] |
| [`PlanarPhysicalDataset`][z35] | [`PhysicalRegressor`][z37] | arrays()：X 与 Y | [来源][zs35] / [目标][zs37] |
| [`PlanarManufacturingConfig`][z41] | [`compile_planar`][z42] | 配置或工厂 | [来源][zs41] / [目标][zs42] |
| [`PlanarManufacturingConfig`][z41] | [`compile_surface`][z43] | 配置或工厂 | [来源][zs41] / [目标][zs43] |
| [`manufacturing_from_graph`][z44] | [`export_mapped_route`][z45] | network 与绑定快照 | [来源][zs44] / [目标][zs45] |
| [`manufacturing_from_graph`][z44] | [`GraphBatch`][z16] | 返回来源快照 | [来源][zs44] / [目标][zs16] |
| [`manufacturing_trails_from_graph`][z46] | [`export_mapped_trails`][z47] | trails 与绑定快照 | [来源][zs46] / [目标][zs47] |
| [`manufacturing_trails_from_graph`][z46] | [`GraphBatch`][z16] | 返回来源快照 | [来源][zs46] / [目标][zs16] |
| [`StructureGraph.load_json`][z49] | [`StructureGraph`][z1] | 重建的结构图 | [来源][zs49] / [目标][zs1] |
| [`from_numpy`][z84] | [`StructureGraph`][z1] | 构建带稳定ID的图。 | [来源][zs84] / [目标][zs1] |
| [`StructureGraph.save_json`][z48] | [`StructureGraph.load_json`][z49] | 配套原生 JSON 文件 | [来源][zs48] / [目标][zs49] |

**记录归属（containment，非数据传递）：**
- [`StructureGraph`][z1] → [`SNode`][z8] — 拥有节点记录
- [`StructureGraph`][z1] → [`SEdge`][z9] — 拥有物理边记录

下方按流程分组，非类继承。

[z1]: #user-content-api-zh-graph
[z2]: #user-content-api-zh-pattern_2d
[z3]: #user-content-api-zh-pattern_3d
[z4]: #user-content-api-zh-octet
[z5]: #user-content-api-zh-register_unit
[z6]: #user-content-api-zh-tile
[z7]: #user-content-api-zh-custom_cells
[z8]: #user-content-api-zh-snode
[z9]: #user-content-api-zh-sedge
[z10]: #user-content-api-zh-material
[z11]: #user-content-api-zh-visco_material
[z12]: #user-content-api-zh-units
[z13]: #user-content-api-zh-controls
[z14]: #user-content-api-zh-prepared_controls
[z15]: #user-content-api-zh-sim_result
[z16]: #user-content-api-zh-graph_batch_type
[z17]: #user-content-api-zh-simulate
[z18]: #user-content-api-zh-taichi
[z19]: #user-content-api-zh-fem
[z20]: #user-content-api-zh-geometrically_exact_frame
[z21]: #user-content-api-zh-periodic_geometrically_exact_frame
[z22]: #user-content-api-zh-periodic_frame
[z23]: #user-content-api-zh-reduced
[z24]: #user-content-api-zh-transport
[z25]: #user-content-api-zh-joule
[z26]: #user-content-api-zh-lammps_prepare
[z27]: #user-content-api-zh-lammps_task
[z28]: #user-content-api-zh-features94
[z29]: #user-content-api-zh-snapshot
[z30]: #user-content-api-zh-topology
[z31]: #user-content-api-zh-paths
[z32]: #user-content-api-zh-recruitment
[z33]: #user-content-api-zh-graph_batch
[z34]: #user-content-api-zh-dataset
[z35]: #user-content-api-zh-physical_dataset
[z36]: #user-content-api-zh-light_features
[z37]: #user-content-api-zh-regressor
[z38]: #user-content-api-zh-curve_inverse
[z39]: #user-content-api-zh-rl_train
[z40]: #user-content-api-zh-legacy_rl
[z41]: #user-content-api-zh-manufacturing_config
[z42]: #user-content-api-zh-compile_planar
[z43]: #user-content-api-zh-compile_surface
[z44]: #user-content-api-zh-route_from_graph
[z45]: #user-content-api-zh-export_route
[z46]: #user-content-api-zh-trails_from_graph
[z47]: #user-content-api-zh-export_trails
[z48]: #user-content-api-zh-save_graph
[z49]: #user-content-api-zh-load_graph
[z50]: #user-content-api-zh-networkx
[z51]: #user-content-api-zh-show
[z52]: #user-content-api-zh-deformation
[z53]: #user-content-api-zh-edge_materials
[z54]: #user-content-api-zh-deformed_transport_3d
[z55]: #user-content-api-zh-curved_transport
[z56]: #user-content-api-zh-tet4_bundle
[z57]: #user-content-api-zh-tet4_surface_traction
[z58]: #user-content-api-zh-tet4_static
[z59]: #user-content-api-zh-tet4_static_load_cases
[z60]: #user-content-api-zh-tet4_dc
[z61]: #user-content-api-zh-tet4_terminal_dc
[z62]: #user-content-api-zh-tet4_pore_wall
[z63]: #user-content-api-zh-tet4_static_pore
[z64]: #user-content-api-zh-tet4_open_matched
[z65]: #user-content-api-zh-tet4_periodic_stokes
[z66]: #user-content-api-zh-tet4_open_single
[z67]: #user-content-api-zh-tet4_open_sweep
[z68]: #user-content-api-zh-tet4_modal
[z69]: #user-content-api-zh-beam_fracture
[z70]: #user-content-api-zh-fiber_sphere_adhesion
[z71]: #user-content-api-zh-fiber_strand_split
[z72]: #user-content-api-zh-fiber_cohesive_junction
[z73]: #user-content-api-zh-fiber_interlayer_init
[z74]: #user-content-api-zh-fiber_interlayer_eval
[z75]: #user-content-api-zh-vtu_line_fields
[z76]: #user-content-api-zh-vtu_polyline_geometry
[z77]: #user-content-api-zh-tet4_dc_attribution
[z78]: #user-content-api-zh-tet4_dc_initial_geometry
[z79]: #user-content-api-zh-fixed_charge_loads
[z80]: #user-content-api-zh-periodic_linear_transport
[z81]: #user-content-api-zh-periodic_frame_viscoelastic
[z82]: #user-content-api-zh-periodic_frame_relaxation
[z83]: #user-content-api-zh-periodic_frame_creep
[z84]: #user-content-api-zh-numpy_graph
[z85]: #user-content-api-zh-fiber_plane_init
[z86]: #user-content-api-zh-fiber_plane_eval
[z87]: #user-content-api-zh-fiber_interlayer_friction
[z88]: #user-content-api-zh-tet4_hyperelastic
[z89]: #user-content-api-zh-tet4_pore_remesh
[z90]: #user-content-api-zh-tet4_pore_wall_load
[z91]: #user-content-api-zh-periodic_frame_history
[z92]: #user-content-api-zh-periodic_frame_history_cases
[z93]: #user-content-api-zh-prepared_fixed_charge_loads
[zs69]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/fracture/__init__.py#L251
[zs42]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/manufacturing.py#L298
[zs43]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/manufacturing.py#L407
[zs13]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/nodal_controls.py#L108
[zs38]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/ml/curve_inverse.py#L248
[zs55]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/deformed_transport.py#L435
[zs34]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/ml/dataset.py#L230
[zs52]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/viz/render.py#L444
[zs54]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/deformed_transport.py#L289
[zs53]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/structure_graph.py#L1576
[zs45]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/manufacturing_bridge.py#L296
[zs47]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/manufacturing_trails.py#L282
[zs28]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/analysis/graph_features.py#L98
[zs19]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/ml/beam_frame_fem.py#L324
[zs72]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/_cohesive_junction.py#L10
[zs74]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/interlayer_fiber_contact.py#L267
[zs87]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/_distributed_material_contact.py#L238
[zs73]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/interlayer_fiber_contact.py#L199
[zs86]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/planar_fiber_contact.py#L153
[zs85]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/planar_fiber_contact.py#L113
[zs70]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/fiber_adhesion.py#L104
[zs71]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/fiber_strand.py#L19
[zs79]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/electrostatics.py#L91
[zs20]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/geometrically_exact.py#L114
[zs1]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/structure_graph.py#L257
[zs33]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/ml/graph_data.py#L210
[zs16]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/ml/graph_data.py#L118
[zs25]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/joule_heating.py#L414
[zs26]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/integrations/lammps_backend.py#L141
[zs27]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/integrations/lammps_backend.py#L705
[zs36]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/ml/physical_surrogate.py#L5
[zs49]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/structure_graph.py#L1518
[zs41]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/manufacturing.py#L21
[zs10]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/material.py#L18
[zs50]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/structure_graph.py#L1063
[zs84]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/structure_graph.py#L1083
[zs4]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/standard_lattice.py#L99
[zs31]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/analysis/geometry_paths.py#L87
[zs2]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/pattern.py#L1946
[zs3]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/pattern.py#L2431
[zs22]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/_periodic_frame.py#L791
[zs83]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/_periodic_frame.py#L322
[zs91]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/_linear_periodic_history.py#L94
[zs92]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/_linear_periodic_history.py#L186
[zs82]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/_periodic_frame.py#L358
[zs81]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/_periodic_frame.py#L134
[zs21]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/geometrically_exact.py#L359
[zs80]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/linear_transport.py#L556
[zs35]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/ml/physical_dataset.py#L213
[zs14]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/nodal_controls.py#L28
[zs93]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/electrostatics.py#L139
[zs32]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/analysis/tensile_recruitment.py#L184
[zs23]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/reduced_beam.py#L195
[zs5]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/pattern.py#L1127
[zs37]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/ml/physical_learning.py#L113
[zs44]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/manufacturing_bridge.py#L154
[zs48]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/structure_graph.py#L1504
[zs51]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/easy.py#L69
[zs15]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/accelerated.py#L639
[zs17]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/easy.py#L126
[zs29]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/analysis/snapshot_features.py#L780
[zs18]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/accelerated.py#L1367
[zs56]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/io/tet4_meshio.py#L40
[zs60]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_dc.py#L131
[zs77]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_resistance_attribution.py#L67
[zs78]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_resistance_attribution.py#L197
[zs88]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_hyperelastic.py#L213
[zs68]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_modal.py#L71
[zs64]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_open_stokes.py#L452
[zs66]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_open_stokes.py#L382
[zs67]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_open_stokes.py#L417
[zs65]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_pore.py#L186
[zs89]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/_tet4_pore_remesh.py#L77
[zs62]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_pore_interface.py#L232
[zs90]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_pore_interface.py#L196
[zs58]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4.py#L933
[zs59]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4.py#L1132
[zs63]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_pore_interface.py#L163
[zs57]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_loads.py#L109
[zs61]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_dc.py#L288
[zs6]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/tiling.py#L259
[zs30]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/analysis/topology_metrics.py#L36
[zs46]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/manufacturing_trails.py#L149
[zs24]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/linear_transport.py#L164
[zs11]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/viscoelastic.py#L21
[zs75]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/io/meshio_adapter.py#L404
[zs76]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/io/meshio_adapter.py#L414

</details>


<details>
<summary><strong>几何生成</strong> · 6 个接口</summary>

<a name="api-zh-pattern_2d"></a>

<details>
<summary><code>pattern_2d</code> — 平面结构生成</summary>

构建平面基元，变换并平铺为结构图。

- **命名空间:** `fibernet.pattern_2d`
- **输入:** 基元名称或点列、尺寸、网格数、半径、材料、随机种子。
- **输出:** 二维 StructureGraph。

> n_pts_per_side 生成节点；n_internal 保存边内点。自定义 fit_to_box=True 时须 n_pts_per_side=0 且 point_displacements 为空。添加中间节点前须先缩放源点。历史 Kagome 需 legacy_geometry=True，非标准结构。

<details>
<summary>文档中的数据传递 · 3</summary>

- → [`StructureGraph`][z1]
- ← [`register_unit`][z5]
- ← [`Material`][z10]

</details>

[源码][zs2] · [公共导出][ze1] · [文档][zd2]

</details>

<a name="api-zh-pattern_3d"></a>

<details>
<summary><code>pattern_3d</code> — 三维结构生成</summary>

构建并平铺已注册的三维基元。

- **命名空间:** `fibernet.pattern_3d`
- **输入:** 三维基元、尺寸、网格数、半径、材料和随机种子。
- **输出:** 三维 StructureGraph。

> HCP/TPMS 连接修复不代表力学验证。历史 Octet/BCC/Diamond 需 legacy_geometry=True；标准晶格用已验证入口。

<details>
<summary>文档中的数据传递 · 2</summary>

- → [`StructureGraph`][z1]
- ← [`Material`][z10]

</details>

[源码][zs3] · [公共导出][ze1] · [文档][zd2]

</details>

<a name="api-zh-octet"></a>

<details>
<summary><code>octet_fcc_v1</code> — 版本化 FCC 晶格</summary>

按 v1 定义生成有限、闭边界的 FCC 最近邻结构图。

- **命名空间:** `fibernet.octet_fcc_v1`
- **输入:** 以米为单位的 a 与半径、整数网格数、Material。
- **输出:** 采用 SI 米制的版本化 StructureGraph。

> 与历史 pattern_3d(unit='octet') 几何定义不同。

<details>
<summary>文档中的数据传递 · 1</summary>

- → [`StructureGraph`][z1]

</details>

[源码][zs4] · [公共导出][ze1] · [文档][zd3]

</details>

<a name="api-zh-register_unit"></a>

<details>
<summary><code>register_unit</code> — 注册自定义基元</summary>

将可调用的二维基元工厂加入 pattern 名称表。

- **命名空间:** `fibernet.register_unit`
- **输入:** 名称和可调用的基元工厂。
- **输出:** 更新后的名称表供 pattern_2d 使用。

> 允许替换已有名称；这不是求解器注册表。

<details>
<summary>文档中的数据传递 · 1</summary>

- → [`pattern_2d`][z2]

</details>

[源码][zs5] · [公共导出][ze1] · [文档][zd4]

</details>

<a name="api-zh-tile"></a>

<details>
<summary><code>tile_2d</code> — 平铺与节点焊接</summary>

平铺已有基元图，保留独立的平行物理纤维。

- **命名空间:** `fibernet.tile_2d`
- **输入:** 基元 StructureGraph、网格数、尺寸和容差。
- **输出:** 节点焊接后的平铺 StructureGraph。

> 只有物理记录与有向几何匹配时才合并共享纤维。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`StructureGraph`][z1]

</details>

[源码][zs6] · [公共导出][ze1] · [文档][zd5]

</details>

<a name="api-zh-custom_cells"></a>

<details>
<summary><code>CustomCellRegistry</code> — 可复用基元记录</summary>

读写现有的“名称—基元”JSON 格式。

- **命名空间:** `fibernet.gen.custom_cells.CustomCellRegistry`
- **输入:** 注册文件路径和有效 CustomCell 记录。
- **输出:** 命名基元；通过 CustomCell.to_graph() 生成几何。

> 保存的基元名称不会自动变成包根目录的 API。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/custom_cells.py#L92) · [公共导出][ze6] · [文档][zd7]

</details>

</details>

<details>
<summary><strong>数据约定</strong> · 13 个接口</summary>

<a name="api-zh-graph"></a>

<details>
<summary><code>StructureGraph</code> — 共享结构</summary>

统一保存二维、三维几何、稳定节点与边 ID 及来源信息。

- **命名空间:** `fibernet.StructureGraph`
- **输入:** 维度、合并容差、节点和物理边。
- **输出:** 供下游接口复用的 StructureGraph。

```python
import fibernet as fn

graph = fn.pattern_2d(
    unit="honeycomb", box=(10, 10), grid=(2, 2), radius=0.05, seed=23
)
```

> 保存几何不等于选择物理模型，也不会自动换算单位。

<details>
<summary>文档中的数据传递 · 44</summary>

- ← [`pattern_2d`][z2]
- ← [`pattern_3d`][z3]
- ← [`octet_fcc_v1`][z4]
- → [`tile_2d`][z6]
- ← [`tile_2d`][z6]
- → [`prepare_nodal_controls`][z13]
- → [`simulate`][z17]
- → [`ReducedBeamSolver`][z23]
- → [`solve_linear_transport`][z24]
- → [`prepare_harmonic_beads`][z26]
- → [`GraphFeatureExtractor`][z28]
- → [`SnapshotFeatureExtractor`][z29]
- → [`analyze_topology`][z30]
- → [`analyze_geometry_paths`][z31]
- → [`graph_batch`][z33]
- → [`manufacturing_from_graph`][z44]
- → [`manufacturing_trails_from_graph`][z46]
- → [`StructureGraph.save_json`][z48]
- ← [`StructureGraph.load_json`][z49]
- → [`StructureGraph.to_networkx_lossless`][z50]
- → [`show`][z51]
- → [`render_deformation`][z52]
- → [`StructureGraph.with_edge_materials`][z53]
- → [`prepare_deformed_transport_3d`][z54]
- → [`simulate_fiber_sphere_adhesion`][z70]
- → [`split_straight_spans`][z71]
- → [`InterlayerFiberContact`][z73]
- → [`write_vtu_bundle`][z75]
- → [`write_polyline_vtu_bundle`][z76]
- → [`FractureSolver.run`][z69]
- → [`Fixed-charge loads`][z79]
- → [`solve_geometrically_exact_frame_3d`][z20]
- → [`homogenize_periodic_frame`][z22]
- → [`solve_periodic_linear_transport`][z80]
- → [`homogenize_periodic_viscoelastic_frame`][z81]
- → [`homogenize_periodic_relaxation_frame`][z82]
- → [`homogenize_periodic_creep_frame`][z83]
- ← [`from_numpy`][z84]
- → [`PlanarFiberContact`][z85]
- → [`prepare_interlayer_friction`][z87]
- → [`solve_periodic_geometrically_exact_frame_3d`][z21]
- → [`homogenize_periodic_frame_history`][z91]
- → [`homogenize_periodic_frame_history_cases`][z92]
- → [`Prepared electrostatics`][z93]

</details>

[源码][zs1] · [公共导出][ze1] · [文档][zd3]

</details>

<a name="api-zh-snode"></a>

<details>
<summary><code>SNode</code> — 节点与几何边界</summary>

保存节点坐标、稳定 ID、边界面标记和元数据。

- **命名空间:** `fibernet.SNode`
- **输入:** 坐标、node_id、六个边界面标记和元数据。
- **输出:** StructureGraph 中的节点记录。

> 边界标记描述几何面，不是力学支座约束。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/structure_graph.py#L194) · [公共导出][ze1] · [文档][zd8]

</details>

<a name="api-zh-sedge"></a>

<details>
<summary><code>SEdge</code> — 物理边</summary>

保存端点、稳定边 ID、半径、材料和边内几何。

- **命名空间:** `fibernet.SEdge`
- **输入:** 端点 ID、半径、Material、internal_points 与 segments。
- **输出:** 物理边记录；平行边可以保留独立身份。

> 保存曲线内点不代表所有求解器都支持曲梁。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/structure_graph.py#L221) · [公共导出][ze1] · [文档][zd3]

</details>

<a name="api-zh-material"></a>

<details>
<summary><code>Material</code> — 材料属性记录</summary>

记录力学、热学和电学材料属性。

- **命名空间:** `fibernet.Material`
- **输入:** E、密度、电导率等带有物理含义的属性。
- **输出:** 可附于边或传入明确接口的 Material 记录。

> 仅显式选择 material_mode='graph' 的线性 FEM 读取受支持的边材料属性；弹簧和直流使用各自显式输入。

<details>
<summary>文档中的数据传递 · 3</summary>

- → [`pattern_2d`][z2]
- → [`pattern_3d`][z3]
- → [`StructureGraph.with_edge_materials`][z53]

</details>

[源码][zs10] · [公共导出][ze1] · [文档][zd3]

</details>

<a name="api-zh-visco_material"></a>

<details>
<summary><code>LinearViscoelasticMaterial</code> — 线性黏弹性材料</summary>

组合平衡弹簧、Maxwell 分支与可选并联黏壶。

- **命名空间:** `fibernet.LinearViscoelasticMaterial`
- **输入:** Pa 单位的模量、s 单位的松弛时间、Pa·s 单位的黏度。
- **输出:** 供受支持历史或动力学路径使用的本构记录。

> 数值阻尼不是材料黏度；该记录不代表已经完成材料标定。

<details>
<summary>文档中的数据传递 · 3</summary>

- → [`BeamFrameFEM`][z19]
- → [`homogenize_periodic_frame_history`][z91]
- → [`homogenize_periodic_frame_history_cases`][z92]

</details>

[源码][zs11] · [公共导出][ze1] · [文档][zd9]

</details>

<a name="api-zh-units"></a>

<details>
<summary><code>convert_length</code> — 显式单位换算</summary>

按指定的源单位与目标单位换算长度。

- **命名空间:** `fibernet.units.convert_length`
- **输入:** 数值、from_unit 和 to_unit。
- **输出:** 换算后的长度数值。

> 不会自动缩放图、材料、结果或求解器输入。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/units.py#L40) · [公共导出][ze10] · [文档][zd3]

</details>

<a name="api-zh-controls"></a>

<details>
<summary><code>prepare_nodal_controls</code> — 支座与节点载荷</summary>

将稳定 ID 的支座、节点力和可选的三维节点力矩映射为求解器的行控制参数。

- **命名空间:** `fibernet.sim.prepare_nodal_controls`
- **输入:** 图、fixed_node_ids、forces_by_id、维度和可选 moments_by_id（仅三维 FEM）。
- **输出:** PreparedNodalControls。

> 图修改或重新读取后须重新准备；不换算单位，也不保证不同模型等价。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`PreparedNodalControls`][z14]

</details>

[源码][zs13] · [公共导出][ze11] · [文档][zd8]

</details>

<a name="api-zh-prepared_controls"></a>

<details>
<summary><code>PreparedNodalControls</code> — 经过校验的控制交接</summary>

保留图绑定，并提供 Taichi、FEM 的行序关键字参数。仅三维 FEM 接受节点力矩。

- **命名空间:** `fibernet.sim.PreparedNodalControls`
- **输入:** prepare_nodal_controls 的返回值。
- **输出:** taichi_kwargs(graph)、fem_kwargs(graph) 与来源记录。

> 来源记录不是可执行的重启检查点。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`prepare_nodal_controls`][z13]
- → [`TaichiEngine`][z18]
- → [`BeamFrameFEM`][z19]

</details>

[源码][zs14] · [公共导出][ze11] · [文档][zd8]

</details>

<a name="api-zh-sim_result"></a>

<details>
<summary><code>SimResult</code> — 含身份映射的力学结果</summary>

保存位移、边响应与后端专属元数据。

- **命名空间:** `fibernet.SimResult`
- **输入:** 受支持的弹簧、FEM 或 LAMMPS 路径输出。
- **输出:** 结果数组、身份映射与可选详细 JSON。

> 不同模型的能量与力含义不同；save() 默认保存摘要，不是重启状态。

<details>
<summary>文档中的数据传递 · 4</summary>

- ← [`simulate`][z17]
- ← [`TaichiEngine`][z18]
- ← [`BeamFrameFEM`][z19]
- → [`prepare_deformed_transport_3d`][z54]

</details>

[源码][zs15] · [公共导出][ze1] · [文档][zd3]

</details>

<a name="api-zh-graph_batch_type"></a>

<details>
<summary><code>GraphBatch</code> — 独立的图快照</summary>

对齐保存几何、物理边身份、双向消息及可选来源信息。

- **命名空间:** `fibernet.ml.GraphBatch`
- **输入:** graph_batch 校验后的输出。
- **输出:** 供接口和学习输入使用的只读数值快照。

> 它是派生视图，不是第二套可编辑图，也不是完整图存储格式。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`graph_batch`][z33]
- ← [`manufacturing_from_graph`][z44]
- ← [`manufacturing_trails_from_graph`][z46]

</details>

[源码][zs16] · [公共导出][ze12] · [文档][zd13]

</details>

<a name="api-zh-edge_materials"></a>

<details>
<summary><code>StructureGraph.with_edge_materials</code> — 修改选定纤维材料</summary>

按稳定边 ID 修改材料，返回独立的图。

- **命名空间:** `fibernet.StructureGraph.with_edge_materials`
- **输入:** 图、可选 edge_ids，以及完整 Material 或指定属性。
- **输出:** 新的 StructureGraph；几何、拓扑和 ID 不变。

> 不指定 edge_ids 时更新所有边；具体读取哪些字段由求解器决定。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`StructureGraph`][z1]
- ← [`Material`][z10]
- → [`BeamFrameFEM`][z19]

</details>

[源码][zs53] · [公共导出][ze1] · [文档][zd3]

</details>

<a name="api-zh-tet4_bundle"></a>

<details>
<summary><code>Tet4Bundle</code> — Tet4 实体网格</summary>

保存四面体几何、稳定节点和单元 ID 以及材料分配。

- **命名空间:** `fibernet.io.tet4_meshio.Tet4Bundle`
- **输入:** 坐标、四面体连接、节点和单元 ID、材料 ID 与材料表、长度单位。
- **输出:** 供支持的实体网格求解器使用的 Tet4Bundle。

> 不是梁模型的 StructureGraph；网格划分与材料分配需要明确的实体建模步骤。

<details>
<summary>文档中的数据传递 · 12</summary>

- → [`solve_static_tet4`][z58]
- → [`solve_dc_tet4`][z60]
- → [`solve_terminal_dc_tet4`][z61]
- → [`prepare_conforming_pore_wall`][z62]
- → [`solve_x_periodic_stokes`][z65]
- → [`solve_open_pressure_stokes`][z66]
- → [`sweep_open_pressure_stokes`][z67]
- → [`solve_modal_tet4`][z68]
- → [`nodal_forces_from_traction`][z57]
- → [`solve_static_tet4_load_cases`][z59]
- → [`compare_tet4_resistance`][z77]
- → [`solve_hyperelastic_tet4`][z88]

</details>

[源码][zs56] · [公共导出][ze14] · [文档][zd15]

</details>

<a name="api-zh-fiber_cohesive_junction"></a>

<details>
<summary><code>BilinearPointJunction</code> — 双线性黏结点材料律</summary>

指定点刚度、峰值力和断裂功。

- **命名空间:** `fibernet.sim.fiber_adhesion.BilinearPointJunction`
- **输入:** 正的刚度（N/m）、峰值力（N）和断裂功（J）。
- **输出:** 包含损伤起始和完全失效开口量的材料律。

> 交点脱黏和纤维断裂可分别指定材料律，不等同于小球界面的涂层参数。

<details>
<summary>文档中的数据传递 · 1</summary>

- → [`simulate_fiber_sphere_adhesion`][z70]

</details>

[源码][zs72] · [公共导出][ze16] · [文档][zd17]

</details>

</details>

<details>
<summary><strong>物理模拟</strong> · 46 个接口</summary>

<a name="api-zh-simulate"></a>

<details>
<summary><code>simulate</code> — 选择明确的模拟路径</summary>

分派受支持的后端、加载方式与材料控制组合。

- **命名空间:** `fibernet.simulate`
- **输入:** StructureGraph、明确的 backend/mode 及对应控制参数。
- **输出:** 按路径返回 SimResult 或 ViscoelasticResult。

> stretch_ratio=1.01 是 1% 伸长。FEM 需显式线性伸长比；spring/taichi 省略时 2.0。spring/taichi 默认 geometry_policy='reject_internal_points'；显式 'endpoint_chord' 忽略边内点，不是曲纤维力学。后端不能互换。

<details>
<summary>文档中的数据传递 · 4</summary>

- ← [`StructureGraph`][z1]
- → [`TaichiEngine`][z18]
- → [`BeamFrameFEM`][z19]
- → [`SimResult`][z15]

</details>

[源码][zs17] · [公共导出][ze1] · [文档][zd3]

</details>

<a name="api-zh-taichi"></a>

<details>
<summary><code>TaichiEngine</code> — 轴向弹簧动力学</summary>

采用明确设备与物理输入运行 Taichi 轴向弹簧路径。

- **命名空间:** `fibernet.TaichiEngine`
- **输入:** 图、系数、质量、支座、力和时间控制。按稳定节点 ID 指定位移时程时，用 `fibernet.sim.nodal_controls.prepare_taichi_schedule_by_id` 准备，再在 `dynamics` 调用中用 `**schedule.taichi_kwargs(graph)` 展开关键字参数。时间点使用积分步，不是秒。
- **输出:** 包含所选历史或状态记录的 SimResult。

> dynamics() 和 stretch_test() 均默认采用 geometry_policy='reject_internal_points'；显式选择 'endpoint_chord' 会在力学计算中忽略边内部点，并不提供曲纤维力学。需要受支持的 Taichi 运行时；导入成功不证明运行就绪或 GPU 加速效果。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`PreparedNodalControls`][z14]
- ← [`simulate`][z17]
- → [`SimResult`][z15]

</details>

[源码][zs18] · [公共导出][ze1] · [文档][zd18]

</details>

<a name="api-zh-fem"></a>

<details>
<summary><code>BeamFrameFEM</code> — 梁框架力学</summary>

提供梁框架原始求解与明确的二维黏弹性历史路径。

- **命名空间:** `fibernet.sim.fem.BeamFrameFEM`
- **输入:** E/nu 或历史材料、几何、自由度约束与载荷。
- **输出:** 原始框架结果、SimResult 转换结果或 ViscoelasticResult。

> 二维、三维拉伸均只支持线性，默认不加入人工刚度。自动夹具切分并列坐标时须显式给定稳定节点 ID；底层求解用行索引。含内部点的边会被拒绝；需用中间图节点表示分段直杆。

<details>
<summary>文档中的数据传递 · 7</summary>

- ← [`PreparedNodalControls`][z14]
- ← [`simulate`][z17]
- → [`SimResult`][z15]
- ← [`LinearViscoelasticMaterial`][z11]
- ← [`StructureGraph.with_edge_materials`][z53]
- ← [`Fixed-charge loads`][z79]
- ← [`Prepared electrostatics`][z93]

</details>

[源码][zs19] · [公共导出][ze19] · [文档][zd20]

</details>

<a name="api-zh-geometrically_exact_frame"></a>

<details>
<summary><code>solve_geometrically_exact_frame_3d</code> — 大转动焊接梁框架</summary>

有限转动焊接梁。

- **命名空间:** `fibernet.sim.geometrically_exact.solve_geometrically_exact_frame_3d`
- **输入:** 三维图、稳定ID载荷/位移、约束、材料（SI）。
- **输出:** 位移、反力、截面力、弹性能与功。

> Exudyn或实验性Torch/AMG；弹性、无接触。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`StructureGraph`][z1]
- → [`solve_linear_transport`][z24]
- → [`conductance_from_segment_arclengths`][z55]

</details>

[源码][zs20] · [公共导出][ze21] · [文档][zd22]

</details>

<a name="api-zh-periodic_geometrically_exact_frame"></a>

<details>
<summary><code>solve_periodic_geometrically_exact_frame_3d</code> — 非线性周期焊接梁</summary>

非线性周期平衡。

- **命名空间:** `fibernet.sim.geometrically_exact.solve_periodic_geometrically_exact_frame_3d`
- **输入:** 三维周期图、周期像、工程宏观应变（SI）。
- **输出:** 应力、平衡、能量与功。

> 实验性全贯通弹性梁，不保证稳定性。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs21] · [公共导出][ze21] · [文档][zd22]

</details>

<a name="api-zh-periodic_frame"></a>

<details>
<summary><code>homogenize_periodic_frame</code> — 周期焊接梁均匀化</summary>

小应变弹性及可选均匀温升响应。

- **命名空间:** `fibernet.sim.homogenization.homogenize_periodic_frame`
- **输入:** 三维图、晶胞、周期平移、弹性材料及可选轴向热膨胀。
- **输出:** 等效刚度、运动学秩、微观应变/温度位移与能量一致性。

> 线性焊接梁；全贯通大圆截面网络可选AMG-CG；RVE统计收敛另验。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`StructureGraph`][z1]
- → [`solve_static_tet4`][z58]
- → [`solve_periodic_linear_transport`][z80]

</details>

[源码][zs22] · [公共导出][ze23] · [文档][zd24]

</details>

<a name="api-zh-reduced"></a>

<details>
<summary><code>ReducedBeamSolver</code> — 共享简化模型</summary>

运行共享的 NumPy 轴向、二度节点弯曲与节点接触简化模型。

- **命名空间:** `fibernet.ReducedBeamSolver`
- **输入:** 位于同一 XY 平面的图，边为直线且 internal_points 为空；ReducedBeamConfig。
- **输出:** ReducedBeamResult：帧、边应变、力曲线和能量记录。

> 采用此路径前，应将存储的曲线点表示为实际图节点与直边，不会自动转换。这是简化模型，不是通用非线性梁或接触求解器。

<details>
<summary>文档中的数据传递 · 4</summary>

- ← [`StructureGraph`][z1]
- → [`analyze_tensile_recruitment`][z32]
- → [`PlanarPhysicalDataset`][z35]
- ← [`CurveInverseDesigner`][z38]

</details>

[源码][zs23] · [公共导出][ze1] · [文档][zd25]

</details>

<a name="api-zh-transport"></a>

<details>
<summary><code>solve_linear_transport</code> — 电传输</summary>

用显式边电导和电压边界求解电阻网络；默认稀疏直接法，大网络可选 AMG-CG。

- **命名空间:** `fibernet.solve_linear_transport`
- **输入:** 图、按边 ID 给出的 conductance_S、节点电压、length_unit、可选 solver。
- **输出:** 含 ID 对齐电压、电流和功率的 LinearTransportResult。

> 输入边电导单位为 S，不从 S/m 推断；浮置分量拒绝。AMG-CG 需要 solid-iterative 可选依赖，且有资源上限。

<details>
<summary>文档中的数据传递 · 7</summary>

- ← [`StructureGraph`][z1]
- → [`run_joule_heating`][z25]
- ← [`prepare_deformed_transport_3d`][z54]
- → [`write_vtu_bundle`][z75]
- ← [`FractureSolver.run`][z69]
- ← [`solve_geometrically_exact_frame_3d`][z20]
- ← [`conductance_from_segment_arclengths`][z55]

</details>

[源码][zs24] · [公共导出][ze1] · [文档][zd26]

</details>

<a name="api-zh-joule"></a>

<details>
<summary><code>run_joule_heating</code> — 单向焦耳热</summary>

将已有电求解结果作为热源，计算瞬态温度演化。

- **命名空间:** `fibernet.run_joule_heating`
- **输入:** 原始 graph、electrical_result、J/K 热容、W/K 热导、初始温度、times_s，以及必填的 endpoint_weights 和 length_unit。
- **输出:** 含 heat_load 与热结果的 JouleHeatingRun。

> 单向耦合：温度不会反向更新电导。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`solve_linear_transport`][z24]

</details>

[源码][zs25] · [公共导出][ze1] · [文档][zd26]

</details>

<a name="api-zh-lammps_prepare"></a>

<details>
<summary><code>prepare_harmonic_beads</code> — 准备有界 LAMMPS 模型</summary>

编译明确指定的三维珠粒—谐键模型，不启动原生运行。

- **命名空间:** `fibernet.integrations.lammps_backend.prepare_harmonic_beads`
- **输入:** Graph、length_unit、maximum_bond_length_m、masses_kg、HarmonicBond 映射及 RunSpec；可选控制项与有界 profile。
- **输出:** 包含模型与身份记录的 PreparedRun。

> 限非周期结构。采样边先用 expand_edge_samples 转为直段，并为新 ID 指定键参数。不自动转换力场。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`LAMMPSTask`][z27]

</details>

[源码][zs26] · [公共导出][ze27] · [文档][zd28]

</details>

<a name="api-zh-lammps_task"></a>

<details>
<summary><code>LAMMPSTask</code> — 有界原生任务</summary>

管理明确的一次性原生 CLI 生命周期并解析有界输出。

- **命名空间:** `fibernet.integrations.lammps_backend.LAMMPSTask`
- **输入:** PreparedRun、RuntimeSpec、专用工作目录与 ResourceLimits。
- **输出:** 任务状态及成功完成后的 LAMMPSRunResult。

> 运行就绪与物理适用性需要独立证据；构造对象不会运行引擎。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`prepare_harmonic_beads`][z26]

</details>

[源码][zs27] · [公共导出][ze27] · [文档][zd28]

</details>

<a name="api-zh-deformed_transport_3d"></a>

<details>
<summary><code>prepare_deformed_transport_3d</code> — 三维变形导电预处理</summary>

更新直纤维的长度和边电导，供独立直流求解。

- **命名空间:** `fibernet.sim.deformed_transport.prepare_deformed_transport_3d`
- **输入:** 三维 StructureGraph、按节点 ID 给出的完整 xyz 位移（m）、按边 ID 给出的正初始边电导（S），以及图长度单位。
- **输出:** 独立的三维图、更新后的边电导及几何报告。

> 保持初始电导率与截面积的乘积不变，不包含接触变化、本征压阻或力学反馈。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`StructureGraph`][z1]
- ← [`SimResult`][z15]
- → [`solve_linear_transport`][z24]

</details>

[源码][zs54] · [公共导出][ze29] · [文档][zd30]

</details>

<a name="api-zh-curved_transport"></a>

<details>
<summary><code>conductance_from_segment_arclengths</code> — 曲纤维电导归约</summary>

分段串联电阻。

- **命名空间:** `fibernet.sim.deformed_transport.conductance_from_segment_arclengths`
- **输入:** 边ID、偏移、初始/当前弧长（m）、电导（S）、面积规则。
- **输出:** 边电导映射。

> 分段对齐、电导率固定，无接触反馈。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`solve_geometrically_exact_frame_3d`][z20]
- → [`solve_linear_transport`][z24]

</details>

[源码][zs55] · [公共导出][ze29] · [文档][zd30]

</details>

<a name="api-zh-tet4_surface_traction"></a>

<details>
<summary><code>nodal_forces_from_traction</code> — 表面牵引转换为节点力</summary>

在指定的参考外表面三角形上积分固定笛卡尔方向的牵引。

- **命名空间:** `fibernet.sim.tet4_loads.nodal_forces_from_traction`
- **输入:** Tet4Bundle、按稳定节点 ID 指定的外表面三角形、牵引矢量（Pa）。
- **输出:** 稳定节点 ID 到三分量笛卡尔节点力（N）的映射。

> 不计算法向，不把合力当作牵引输入，也不调用求解器。

<details>
<summary>文档中的数据传递 · 4</summary>

- ← [`Tet4Bundle`][z56]
- → [`solve_static_tet4`][z58]
- → [`PoreWallMotion.solve_static_and_deform`][z63]
- → [`solve_static_tet4_load_cases`][z59]

</details>

[源码][zs57] · [公共导出][ze31] · [文档][zd32]

</details>

<a name="api-zh-tet4_static"></a>

<details>
<summary><code>solve_static_tet4</code> — 三维实体弹性</summary>

在共形四面体网格上求解小应变静力弹性。

- **命名空间:** `fibernet.sim.tet4.solve_static_tet4`
- **输入:** Tet4Bundle、力（N）、按ID约束自由度；可选规定位移（m）与均匀刚度张量。
- **输出:** Tet4StaticResult，含 SI 位移、反力、能量及可选单元场。

> 小应变；刚度张量仅用于带状单工况求解。

<details>
<summary>文档中的数据传递 · 7</summary>

- ← [`Tet4Bundle`][z56]
- → [`solve_terminal_dc_tet4`][z61]
- → [`solve_dc_tet4`][z60]
- ← [`nodal_forces_from_traction`][z57]
- → [`compare_tet4_resistance`][z77]
- → [`tet4_geometric_resistance_sensitivity`][z78]
- ← [`homogenize_periodic_frame`][z22]

</details>

[源码][zs58] · [公共导出][ze33] · [文档][zd34]

</details>

<a name="api-zh-tet4_static_load_cases"></a>

<details>
<summary><code>solve_static_tet4_load_cases</code> — 同一实体的多组载荷</summary>

在同一个弹性系统上依次求解一到八组力载荷。

- **命名空间:** `fibernet.sim.tet4.solve_static_tet4_load_cases`
- **输入:** 一个 Tet4Bundle、所有工况共用的零位移约束，以及每组工况各自的节点力映射（N）。
- **输出:** 按工况顺序返回 Tet4StaticResult，可逐组返回单元应变和应力。

> 几何、弹性材料和约束必须不变；不支持规定位移边界。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`Tet4Bundle`][z56]
- ← [`nodal_forces_from_traction`][z57]

</details>

[源码][zs59] · [公共导出][ze33] · [文档][zd34]

</details>

<a name="api-zh-tet4_dc"></a>

<details>
<summary><code>solve_dc_tet4</code> — 三维实体直流导电</summary>

在外表面绝缘的实体网格上求解固定电压直流导电。

- **命名空间:** `fibernet.sim.tet4_dc.solve_dc_tet4`
- **输入:** Tet4Bundle、按材料 ID 指定标量或 3×3 SPD 电导率（S/m）、按节点 ID 指定电极电压（V）。
- **输出:** Tet4DCResult，含恢复得到的电流和功率。

> 不同于 S 单位的边电导；不将秩亏电导率正则化。

<details>
<summary>文档中的数据传递 · 5</summary>

- ← [`Tet4Bundle`][z56]
- ← [`solve_terminal_dc_tet4`][z61]
- ← [`solve_static_tet4`][z58]
- ← [`solve_modal_tet4`][z68]
- ← [`solve_periodic_linear_transport`][z80]

</details>

[源码][zs60] · [公共导出][ze35] · [文档][zd36]

</details>

<a name="api-zh-tet4_terminal_dc"></a>

<details>
<summary><code>solve_terminal_dc_tet4</code> — 三维实体恒流测压</summary>

由净电流求单个连通实体的端口电压；固定网格、电导率和电极的 1–8 组工况用 solve_terminal_dc_tet4_cases。

- **命名空间:** `fibernet.sim.tet4_dc.solve_terminal_dc_tet4`
- **输入:** Tet4Bundle；材料标量或 3×3 SPD 电导率（S/m）；2–8 个互不重叠的等势节点组；总和为零的净电流（A），流入实体为正。
- **输出:** Tet4TerminalDCResult：按输入顺序返回端口电压（V）、最大电流残差与总焦耳功率。

> 净电流为零的端口浮置，末组为电压参考。默认 CG；带状求解需显式选择且受容量限制。不返回空间场。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`Tet4Bundle`][z56]
- ← [`solve_static_tet4`][z58]
- → [`solve_dc_tet4`][z60]

</details>

[源码][zs61] · [公共导出][ze35] · [文档][zd37]

</details>

<a name="api-zh-tet4_pore_wall"></a>

<details>
<summary><code>prepare_conforming_pore_wall</code> — 共形实体–孔隙界面</summary>

匹配闭合的实体–孔隙界面，准备可复用的孔隙网格运动。

- **命名空间:** `fibernet.sim.tet4_pore_interface.prepare_conforming_pore_wall`
- **输入:** 参考实体、孔隙的 Tet4Bundle，网格长度单位一致且界面几何吻合。
- **输出:** 绑定参考实体的 PoreWallMotion。若已算出位移，用 deform(displacement_m, node_ids=...)，传入以米为单位的位移及逐行对应的稳定节点 ID。

> 界面匹配不等于全域无重叠认证。

<details>
<summary>文档中的数据传递 · 4</summary>

- ← [`Tet4Bundle`][z56]
- → [`PoreWallMotion.solve_static_and_deform`][z63]
- ← [`remesh_conforming_pore_wall`][z89]
- → [`PoreWallMotion.solve_fluid_load`][z90]

</details>

[源码][zs62] · [公共导出][ze38] · [文档][zd39]

</details>

<a name="api-zh-tet4_static_pore"></a>

<details>
<summary><code>PoreWallMotion.solve_static_and_deform</code> — 实体变形传递到孔隙</summary>

求解已准备的实体，将壁面位移延拓到孔隙网格。

- **命名空间:** `fibernet.sim.tet4_pore_interface.PoreWallMotion.solve_static_and_deform`
- **输入:** 实体须沿用相同参考 ID、坐标、连接关系和单位；载荷为 N，规定位移为 m。
- **输出:** Tet4StaticResult 和变形后的孔隙 Tet4Bundle。

> 允许调整行顺序和材料；本接口不求解流动。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`prepare_conforming_pore_wall`][z62]
- → [`solve_matched_open_pressure_stokes`][z64]
- ← [`nodal_forces_from_traction`][z57]

</details>

[源码][zs63] · [公共导出][ze38] · [文档][zd39]

</details>

<a name="api-zh-tet4_open_matched"></a>

<details>
<summary><code>solve_matched_open_pressure_stokes</code> — 变形前后流动</summary>

在相同驱动条件下比较两套孔隙网格的稳态 Stokes 流动。

- **命名空间:** `fibernet.sim.tet4_open_stokes.solve_matched_open_pressure_stokes`
- **输入:** 参考与变形孔隙网格；带符号的压降（Pa）与黏度（Pa·s）。
- **输出:** 两个 OpenStokesResult，按参考态、变形态排列。

> 压降和黏度相同、要比较多组加载后几何时，见方法文档中的批量对照。流体载荷不反馈给实体。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`PoreWallMotion.solve_static_and_deform`][z63]

</details>

[源码][zs64] · [公共导出][ze40] · [文档][zd39]

</details>

<a name="api-zh-tet4_periodic_stokes"></a>

<details>
<summary><code>solve_x_periodic_stokes</code> — X 向周期 Stokes 流动</summary>

求解 x 周期 Stokes 流动；较大孔隙网格可选择有资源约束的 AMG-MINRES。

- **命名空间:** `fibernet.sim.tet4_pore.solve_x_periodic_stokes`
- **输入:** 两端三角网格须能平移匹配；传入孔隙 Tet4Bundle、驱动 −dp/dx（Pa/m）和黏度（Pa·s）。
- **输出:** PeriodicStokesResult，含轴向与端面流量（m³/s，统一按 +X 计符号）、耗散功率（W）及守恒诊断。

> 需可选 pore-flow 依赖。以体力施加 −dp/dx，不是开口端面压力。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`Tet4Bundle`][z56]

</details>

[源码][zs65] · [公共导出][ze41] · [文档][zd42]

</details>

<a name="api-zh-tet4_open_single"></a>

<details>
<summary><code>solve_open_pressure_stokes</code> — 单工况开口 Stokes 流动</summary>

在固定孔隙几何上求解稳态流动，两端施加压力，侧壁无滑移。

- **命名空间:** `fibernet.sim.tet4_open_stokes.solve_open_pressure_stokes`
- **输入:** 一个孔隙 Tet4Bundle、一组带符号压降（Pa）与黏度（Pa·s）。
- **输出:** 一个 OpenStokesResult，含端面积分流量、压力和速度；完整 P2 速度场按需保留。

> 需可选的 NGSolve 原生依赖；只计算固定几何上的开口流动，不是周期流。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`Tet4Bundle`][z56]

</details>

[源码][zs66] · [公共导出][ze40] · [文档][zd39]

</details>

<a name="api-zh-tet4_open_sweep"></a>

<details>
<summary><code>sweep_open_pressure_stokes</code> — 固定孔隙的压降–黏度扫描</summary>

在同一几何上，用一次原生稳态 Stokes 求解得到多组驱动积分量。

- **命名空间:** `fibernet.sim.tet4_open_stokes.sweep_open_pressure_stokes`
- **输入:** 一个固定孔隙 Tet4Bundle；1–32 对带符号压降（Pa）和黏度（Pa·s）。
- **输出:** 按输入驱动顺序返回积分量摘要。

> 不逐组输出速度场，也不涵盖几何变化或惯性。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`Tet4Bundle`][z56]

</details>

[源码][zs67] · [公共导出][ze40] · [文档][zd39]

</details>

<a name="api-zh-tet4_modal"></a>

<details>
<summary><code>solve_modal_tet4</code> — 有约束的三维实体振型</summary>

求解有约束弹性实体的小振幅固有振型。

- **命名空间:** `fibernet.sim.tet4_modal.solve_modal_tet4`
- **输入:** 弹性 Tet4Bundle，按节点 ID 约束方向，按材料 ID 显式指定正密度（kg/m³）。
- **输出:** 固有频率（Hz）及质量归一化的节点振型。

> 不求解时程、预应力、阻尼或接触。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`Tet4Bundle`][z56]
- → [`solve_dc_tet4`][z60]
- → [`tet4_geometric_resistance_sensitivity`][z78]

</details>

[源码][zs68] · [公共导出][ze43] · [文档][zd44]

</details>

<a name="api-zh-beam_fracture"></a>

<details>
<summary><code>FractureSolver.run</code> — 梁网络断裂历程</summary>

增加规定位移，求解各准静态断杆事件。

- **命名空间:** `fibernet.sim.fracture.FractureSolver.run`
- **输入:** 构造时传入 StructureGraph、长度单位、强度（Pa）、夹持节点 ID 及可选预断边 ID。
- **输出:** FractureResult：原始边 ID 对应的断裂事件、事件前后状态及贯通状态。

> 仅支持等半径均质直梁和刚性连接；断杆位置不等于实体裂纹尖端。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`solve_linear_transport`][z24]

</details>

[源码][zs69] · [公共导出][ze45] · [文档][zd46]

</details>

<a name="api-zh-fiber_sphere_adhesion"></a>

<details>
<summary><code>simulate_fiber_sphere_adhesion</code> — 纤维网络与小球冲击黏附</summary>

用软接触模型推进自由小球与有锚点的轴向纤维网络。

- **命名空间:** `fibernet.sim.fiber_adhesion.simulate_fiber_sphere_adhesion`
- **输入:** 米制三维直纤维图；显式给定节点质量、锚点、轴向刚度、小球初始状态、接触和时间参数。
- **输出:** 纤维位置采样、小球逐步轨迹、间隙和能量，以及可选失效记录。用 `energy_ledger_J` 核对包含黏性耗能与断裂功的能量平衡。

> 不含纤维间接触、梁弯曲或摩擦；计算结束时仍接触不能说明已截留。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`StructureGraph`][z1]
- ← [`split_straight_spans`][z71]
- ← [`BilinearPointJunction`][z72]

</details>

[源码][zs70] · [公共导出][ze16] · [文档][zd17]

</details>

<a name="api-zh-fiber_strand_split"></a>

<details>
<summary><code>split_straight_spans</code> — 准备纤维断裂位置</summary>

沿选定位置拆分直纤维，保留两段。

- **命名空间:** `fibernet.sim.fiber_strand.split_straight_spans`
- **输入:** 三维图与按稳定边 ID 指定的内部断点比例。
- **输出:** 独立的新图，以及旧边到新两段和接缝节点的映射。

> 求解前须转移按边定义的属性并重新计算节点质量。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`simulate_fiber_sphere_adhesion`][z70]

</details>

[源码][zs71] · [公共导出][ze47] · [文档][zd17]

</details>

<a name="api-zh-fiber_interlayer_init"></a>

<details>
<summary><code>InterlayerFiberContact</code> — 准备层间纤维接触</summary>

为两组直纤维建立保守软接触模型。

- **命名空间:** `fibernet.sim.interlayer_fiber_contact.InterlayerFiberContact`
- **输入:** 米制三维图、覆盖全图且不共用节点的两组边、相互作用参数。
- **输出:** 带稳定节点 ID 的层间接触评估器。

> 不保证硬接触不可穿透，不含摩擦、接触历史或组内接触。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`InterlayerFiberContact.evaluate`][z74]

</details>

[源码][zs73] · [公共导出][ze48] · [文档][zd49]

</details>

<a name="api-zh-fiber_interlayer_eval"></a>

<details>
<summary><code>InterlayerFiberContact.evaluate</code> — 评估层间接触力和能量</summary>

在参考坐标或指定坐标处评估一个状态。

- **命名空间:** `fibernet.sim.interlayer_fiber_contact.InterlayerFiberContact.evaluate`
- **输入:** 已准备的评估器；可选，按稳定 ID 给出所有节点的米制坐标。
- **输出:** 节点力、接触能量及稳定节点 ID。

> 不推进运动，也不自动接入其他求解器。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`InterlayerFiberContact`][z73]

</details>

[源码][zs74] · [公共导出][ze48] · [文档][zd49]

</details>

<a name="api-zh-tet4_dc_attribution"></a>

<details>
<summary><code>compare_tet4_resistance</code> — 实体电阻变化对照</summary>

区分位移和指定电导率变化对两端直流电阻的影响。

- **命名空间:** `fibernet.sim.tet4_resistance_attribution.compare_tet4_resistance`
- **输入:** 参考 Tet4Bundle、按节点 ID 对齐的位移（m）、两份材料电导率表（S/m）及按节点 ID 指定的电极电压表（恰好两个不同电位，V）。
- **输出:** 四个电阻值（Ω），以及几何、电导率及其交互对电阻对数变化的贡献。

> 只比较几何效应时，电导率和电极归属保持不变。若驱动与测压使用不同电极，见方法文档中的四端测压示例。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`Tet4Bundle`][z56]
- ← [`solve_static_tet4`][z58]

</details>

[源码][zs77] · [公共导出][ze50] · [文档][zd36]

</details>

<a name="api-zh-tet4_dc_initial_geometry"></a>

<details>
<summary><code>tet4_geometric_resistance_sensitivity</code> — 实体直流电阻初始斜率</summary>

沿给定的位移方向计算两端直流电阻的对数导数。

- **命名空间:** `fibernet.sim.tet4_resistance_attribution.tet4_geometric_resistance_sensitivity`
- **输入:** 参考 Tet4Bundle、按节点 ID 对齐的位移方向（m）、固定电导率（S/m）及两个电极电位。
- **输出:** 参考电阻（Ω），以及相对于无量纲路径参数的电阻对数几何导数。

> 仅给出初始斜率。电极归属和电导率不变；有限位移请用有限变化对照。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`solve_static_tet4`][z58]
- ← [`solve_modal_tet4`][z68]

</details>

[源码][zs78] · [公共导出][ze50] · [文档][zd36]

</details>

<a name="api-zh-fixed_charge_loads"></a>

<details>
<summary><code>Fixed-charge loads</code> — 固定电荷静电载荷</summary>

固定电荷载荷快照。

- **命名空间:** `fibernet.sim.electrostatics.evaluate_electrostatic_loads`
- **输入:** 直边图、边电荷、母纤维ID、集电板、可选张角。
- **输出:** 节点力、集电板反力、能量与诊断。

> 近似约束远场能量，不保证力误差。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`BeamFrameFEM`][z19]

</details>

[源码][zs79] · [公共导出][ze51] · [文档][zd52]

</details>

<a name="api-zh-periodic_linear_transport"></a>

<details>
<summary><code>solve_periodic_linear_transport</code> — 周期电传输</summary>

求解周期晶格电压差下的电阻网络电流。

- **命名空间:** `fibernet.sim.linear_transport.solve_periodic_linear_transport`
- **输入:** 三维图、晶胞、整数边周期像、S 单位边电导、长度单位。
- **输出:** 晶格电导（S）、空间电导率（S/m）、绕行秩与边电流响应。

> 有界稠密/稀疏计算，拒绝未收敛迭代和未分辨方向。几何及材料电导由调用者管理。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`StructureGraph`][z1]
- ← [`homogenize_periodic_frame`][z22]
- → [`solve_dc_tet4`][z60]

</details>

[源码][zs80] · [公共导出][ze53] · [文档][zd54]

</details>

<a name="api-zh-periodic_frame_viscoelastic"></a>

<details>
<summary><code>homogenize_periodic_viscoelastic_frame</code> — 周期焊接纤维黏弹性</summary>

焊接梁谐波响应。

- **命名空间:** `fibernet.sim.homogenization.homogenize_periodic_viscoelastic_frame`
- **输入:** 三维周期图、线性黏弹律、泊松比、rad/s。
- **输出:** 复刚度、储能/损耗（Pa）、工程Voigt。

> 小应变；直接≤2500节点/边；全贯通迭代≤4.8万边/8千节点。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs81] · [公共导出][ze23] · [文档][zd24]

</details>

<a name="api-zh-periodic_frame_relaxation"></a>

<details>
<summary><code>homogenize_periodic_relaxation_frame</code> — 周期纤维应变阶跃松弛</summary>

在给定无穷小应变阶跃后求解准静态等效刚度。

- **命名空间:** `fibernet.sim.homogenization.homogenize_periodic_relaxation_frame`
- **输入:** 三维图、晶胞、周期像、长度单位、弹性或 Maxwell 支路材料及秒单位时间。
- **输出:** 采样时刻松弛张量及瞬时/平衡刚度张量（Pa）。

> 有界稠密状态（1536 活跃支路坐标，256 节点/边）；小应变，无惯性或一般载荷历史。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs82] · [公共导出][ze23] · [文档][zd24]

</details>

<a name="api-zh-periodic_frame_creep"></a>

<details>
<summary><code>homogenize_periodic_creep_frame</code> — 周期纤维应力阶跃蠕变</summary>

求解指定应力阶跃下的准静态蠕变柔量和应变。

- **命名空间:** `fibernet.sim.homogenization.homogenize_periodic_creep_frame`
- **输入:** 三维周期图、晶胞、周期像、长度单位、黏弹性材料、时间（s）及六个应力分量（Pa）。
- **输出:** 柔量张量、应变及可承载应力投影矩阵。

> 有界稠密状态；拒绝不相容应力及未分辨秩。小应变，无惯性或一般载荷历史。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs83] · [公共导出][ze23] · [文档][zd24]

</details>

<a name="api-zh-fiber_plane_init"></a>

<details>
<summary><code>PlanarFiberContact</code> — 准备平面纤维接触</summary>

为直纤维准备保守法向接触与黏附。

- **命名空间:** `fibernet.sim.planar_fiber_contact.PlanarFiberContact`
- **输入:** 三维 StructureGraph、长度单位、平面和材料参数。
- **输出:** 带稳定节点和边 ID 的评估器。

> 无限平面、参考长度、法向软接触。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`PlanarFiberContact.evaluate`][z86]

</details>

[源码][zs85] · [公共导出][ze55] · [文档][zd56]

</details>

<a name="api-zh-fiber_plane_eval"></a>

<details>
<summary><code>PlanarFiberContact.evaluate</code> — 评估平面接触与黏附</summary>

在单一指定姿态评估力和能量。

- **命名空间:** `fibernet.sim.planar_fiber_contact.PlanarFiberContact.evaluate`
- **输入:** 已准备评估器、可选稳定 ID 顺序的米制坐标。
- **输出:** 节点力、平面反力、能量和接触长度。

> 不推进时间，不含摩擦或硬接触约束。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`PlanarFiberContact`][z85]

</details>

[源码][zs86] · [公共导出][ze55] · [文档][zd56]

</details>

<a name="api-zh-fiber_interlayer_friction"></a>

<details>
<summary><code>prepare_interlayer_friction</code> — 准备层间摩擦</summary>

准备采样法向接触与摩擦历史算子。

- **命名空间:** `fibernet.sim.interlayer_fiber_contact.prepare_interlayer_friction`
- **输入:** 三维 StructureGraph、相对边组、明确 SI 接触律和间距。
- **输出:** 可评估不可变试算状态、力、力矩和能量的算子。

> 指定姿态；不含黏附、硬碰撞或平衡求解。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs87] · [公共导出][ze48] · [文档][zd57]

</details>

<a name="api-zh-tet4_hyperelastic"></a>

<details>
<summary><code>solve_hyperelastic_tet4</code> — 实体有限变形超弹性</summary>

基于稳定节点约束求解可压缩Gent或Neo-Hookean有限变形。

- **命名空间:** `fibernet.sim.tet4_hyperelastic.solve_hyperelastic_tet4`
- **输入:** 实体Tet4Bundle；力N、约束、位移m、可选Gent参数与温度。
- **输出:** 位移、反力、参考体积能量、应力及功诊断。

> 准静态；不含断裂、接触、塑性或无锁死混合离散。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`Tet4Bundle`][z56]
- → [`remesh_conforming_pore_wall`][z89]
- ← [`PoreWallMotion.solve_fluid_load`][z90]

</details>

[源码][zs88] · [公共导出][ze58] · [文档][zd59]

</details>

<a name="api-zh-tet4_pore_remesh"></a>

<details>
<summary><code>remesh_conforming_pore_wall</code> — 精确共形孔隙重剖分</summary>

保留变形壁面三角形与固定周期端面，重新生成内部网格。

- **命名空间:** `fibernet.sim.tet4_pore_interface.remesh_conforming_pore_wall`
- **输入:** 参考实体与孔隙Tet4Bundle、位移m及对应ID、可选Gmsh。
- **输出:** 返回新孔隙网格与壁面映射。

> 原内部点及单元ID失效；不提供全局无重叠认证。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`solve_hyperelastic_tet4`][z88]
- → [`prepare_conforming_pore_wall`][z62]

</details>

[源码][zs89] · [公共导出][ze38] · [文档][zd59]

</details>

<a name="api-zh-tet4_pore_wall_load"></a>

<details>
<summary><code>PoreWallMotion.solve_fluid_load</code> — 功共轭稳态孔壁载荷</summary>

求解带符号压差驱动的稳态流动，并将牵引力传递至稳定实体节点。

- **命名空间:** `fibernet.sim.tet4_pore_interface.PoreWallMotion.solve_fluid_load`
- **输入:** 预处理壁面及匹配孔隙网格、带符号驱动力Pa/m、黏度Pa·s、显式均值压力Pa。
- **输出:** 总力、流动及恒压分量N；Stokes流动与力/功诊断。

> 单次载荷评价，不等于耦合平衡或瞬态模拟。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`prepare_conforming_pore_wall`][z62]
- → [`solve_hyperelastic_tet4`][z88]

</details>

[源码][zs90] · [公共导出][ze38] · [文档][zd59]

</details>

<a name="api-zh-periodic_frame_history"></a>

<details>
<summary><code>homogenize_periodic_frame_history</code> — 周期纤维应变历程</summary>

线性或兼容几何精确周期Maxwell历程。

- **命名空间:** `fibernet.sim.homogenization.homogenize_periodic_frame_history`
- **输入:** 三维周期图、时间（s）、六分量应变、边材料。
- **输出:** 应力、能量、耗散、功、平衡、ID涨落；非线性切线稳定性状态。

> 全贯通焊接圆梁；非线性须显式分段并检查时空收敛。未确定的切线状态不是稳定性证明。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- ← [`LinearViscoelasticMaterial`][z11]

</details>

[源码][zs91] · [公共导出][ze23] · [文档][zd24]

</details>

<a name="api-zh-periodic_frame_history_cases"></a>

<details>
<summary><code>homogenize_periodic_frame_history_cases</code> — 周期纤维多材料历程</summary>

复用弹性参考算子。

- **命名空间:** `fibernet.sim.homogenization.homogenize_periodic_frame_history_cases`
- **输入:** 周期图、单位、2–4个工况；瞬时模量不变。
- **输出:** 按序输出独立历程，材料状态重置。

> 仅小应变，瞬时模量不变。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- ← [`LinearViscoelasticMaterial`][z11]

</details>

[源码][zs92] · [公共导出][ze23] · [文档][zd24]

</details>

<a name="api-zh-prepared_fixed_charge_loads"></a>

<details>
<summary><code>Prepared electrostatics</code> — 可复用固定电荷静电计划</summary>

复用静电相互作用。

- **命名空间:** `fibernet.sim.electrostatics.prepare_electrostatic_loads`
- **输入:** 稳定带电边、母纤维ID、集电板、张角。
- **输出:** 计划：evaluate(graph)→载荷/诊断。

> ≤8192带电边；保护拒绝时重建计划。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`BeamFrameFEM`][z19]

</details>

[源码][zs93] · [公共导出][ze51] · [文档][zd52]

</details>

</details>

<details>
<summary><strong>结构分析</strong> · 5 个接口</summary>

<a name="api-zh-features94"></a>

<details>
<summary><code>GraphFeatureExtractor</code> — 含可用性状态的特征</summary>

通过 extract_with_status() 取得旧版 94 特征及其状态。

- **命名空间:** `fibernet.GraphFeatureExtractor`
- **输入:** 受支持的图与栅格、提取参数。
- **输出:** 数值、模式、参数与逐特征状态。

> 可用性约定覆盖其中 63 项；缺少依赖不等于测得零值。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`FiberNetDataset`][z34]

</details>

[源码][zs28] · [公共导出][ze1] · [文档][zd60]

</details>

<a name="api-zh-snapshot"></a>

<details>
<summary><code>SnapshotFeatureExtractor</code> — 平面快照特征</summary>

在给定规模内测量结构、平面孔隙与可选有限宽度重叠。

- **命名空间:** `fibernet.analysis.SnapshotFeatureExtractor`
- **输入:** 平面直边图，或坐标与稠密行边数组；可选区域与接触设置。
- **输出:** 快照特征字典。

> extract_graph 要求 StructureGraph 的边不含非空 internal_points。采样路径需显式表示为图节点和直边，这会改变节点数与边数。沿用调用方的长度单位；不是旧版 94 特征模式。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs29] · [公共导出][ze61] · [文档][zd62]

</details>

<a name="api-zh-topology"></a>

<details>
<summary><code>analyze_topology</code> — 物理拓扑度量</summary>

基于主结构图中的物理边统计拓扑。

- **命名空间:** `fibernet.analysis.analyze_topology`
- **输入:** StructureGraph。
- **输出:** TopologyMetricsV1。

> 拓扑度量不能证明刚度、平衡或材料响应。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs30] · [公共导出][ze61] · [文档][zd63]

</details>

<a name="api-zh-paths"></a>

<details>
<summary><code>analyze_geometry_paths</code> — 几何与路径</summary>

测量 XYZ 弦长、折线长及指定节点对的无向最短路径。

- **命名空间:** `fibernet.analysis.analyze_geometry_paths`
- **输入:** 图、明确的长度单位与坐标系、节点对和 distance_mode。
- **输出:** GeometryPathMetricsV1。

> 折线指已保存点列，不是推断的光滑曲线；规模预算需明确。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs31] · [公共导出][ze61] · [文档][zd64]

</details>

<a name="api-zh-recruitment"></a>

<details>
<summary><code>analyze_tensile_recruitment</code> — 应变招募分析</summary>

逐帧分析正应变边的招募与夹持端间连通路径。

- **命名空间:** `fibernet.analysis.analyze_tensile_recruitment`
- **输入:** 帧×边应变、对齐边数组、夹持节点行号和阈值参数。
- **输出:** PercolationResult。

> 应变列与边行必须对齐；阈值定义招募规则，不是新的本构定律。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`ReducedBeamSolver`][z23]

</details>

[源码][zs32] · [公共导出][ze61] · [文档][zd65]

</details>

</details>

<details>
<summary><strong>学习与搜索</strong> · 8 个接口</summary>

<a name="api-zh-graph_batch"></a>

<details>
<summary><code>graph_batch</code> — 图到学习输入的交接</summary>

保留物理边身份及双向消息，生成图的独立快照。

- **命名空间:** `fibernet.ml.graph_batch`
- **输入:** 图集合、graph_ids、单位与坐标系、可选边特征和来源记录。
- **输出:** GraphBatch v1 或含来源记录的 v2。

> 不推断标签、力学约束或数值材料特征。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`GraphBatch`][z16]

</details>

[源码][zs33] · [公共导出][ze12] · [文档][zd13]

</details>

<a name="api-zh-dataset"></a>

<details>
<summary><code>FiberNetDataset</code> — 特征与标签数据集</summary>

用配套读写接口保存样本、特征选择、目标和来源信息。

- **命名空间:** `fibernet.ml.FiberNetDataset`
- **输入:** DatasetSample 记录、feature_names 与 target_names。
- **输出:** 所选矩阵、数据划分和保存的数据集文件。

> 显式可用性检查使用 feature_matrix_checked()；普通矩阵仍沿用原有行为。 弹簧标签生成需无歧义且有记录的夹持协议；并列夹持应显式指定动力学边界。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`GraphFeatureExtractor`][z28]

</details>

[源码][zs34] · [公共导出][ze12] · [文档][zd60]

</details>

<a name="api-zh-physical_dataset"></a>

<details>
<summary><code>PlanarPhysicalDataset</code> — 可续算物理标签</summary>

通过共享简化求解流程生成受限规模的平面样本。

- **命名空间:** `fibernet.ml.PlanarPhysicalDataset`
- **输入:** 平面配置、种子、模式、采样策略和可选缓存路径。
- **输出:** X：14 个特征；Y：最大力、刚度与力—伸长比积分。

> 标签属于所配置的简化模型，不是通用材料属性。

<details>
<summary>文档中的数据传递 · 2</summary>

- → [`PhysicalRegressor`][z37]
- ← [`ReducedBeamSolver`][z23]

</details>

[源码][zs35] · [公共导出][ze12] · [文档][zd66]

</details>

<a name="api-zh-light_features"></a>

<details>
<summary><code>light_features</code> — 14 维结构描述符</summary>

用 NumPy 计算基于端点的平面结构描述符。

- **命名空间:** `fibernet.ml.light_features`
- **输入:** 有限坐标与整数稠密行端点对。
- **输出:** 14 维 float64 特征向量。

> 输入边使用行索引，不是任意稳定 ID。

<details>
<summary>文档中的数据传递 · 1</summary>

- → [`PhysicalRegressor`][z37]

</details>

[源码][zs36] · [公共导出][ze12] · [文档][zd67]

</details>

<a name="api-zh-regressor"></a>

<details>
<summary><code>PhysicalRegressor</code> — 物理响应代理模型</summary>

用仅训练集拟合的归一化与留出行训练三目标回归模型。

- **命名空间:** `fibernet.ml.PhysicalRegressor`
- **输入:** train(X, Y)：X 至少包含五行有限样本，Y 为行数对应的三列目标矩阵。
- **输出:** 拟合后的预测器、训练历史与留出信息。

> 性能取决于数据和划分；API 存在不代表预测精度已获验证。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`PlanarPhysicalDataset`][z35]
- ← [`light_features`][z36]

</details>

[源码][zs37] · [公共导出][ze12] · [文档][zd67]

</details>

<a name="api-zh-curve_inverse"></a>

<details>
<summary><code>CurveInverseDesigner</code> — 目标曲线搜索</summary>

在固定评估预算内搜索图构建参数。

- **命名空间:** `fibernet.ml.CurveInverseDesigner`
- **输入:** 构造时传入 factory_builder(unit, pert, line_displacements) -> graph，可选 unit_keys 和预算。调用 .run(target_name=..., evaluator=...) 时选择 `J`、`C`、`linear`、`max_peak`、`min_peak`、`max_stiffness`、`min_stiffness` 或 `max_toughness`。
- **输出:** 搜索记录与当前最优候选。

> 不接受目标曲线数组。构造时提供 unit_keys，或向 .run() 提供 fixed_unit。evaluator(graph, target_name) 必须返回 (objective_to_minimize, run)，其中目标值须为有限标量，越小越好；自定义最大化分数应先取负再返回。当前最优候选不代表全局最优或制造可行性保证。

<details>
<summary>文档中的数据传递 · 1</summary>

- → [`ReducedBeamSolver`][z23]

</details>

[源码][zs38] · [公共导出][ze12] · [文档][zd25]

</details>

<a name="api-zh-rl_train"></a>

<details>
<summary><code>rl.train_rl</code> — 策略训练</summary>

通过可选 SB3 包装器，在调用方管理的兼容环境中训练策略。

- **命名空间:** `fibernet.rl.train_rl`
- **输入:** 环境、算法、步数预算与可选独立 eval_env。
- **输出:** 训练后的策略模型与训练元数据。

> 物理评估器由调用方提供；此接口与 fibernet.train_rl 不同。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/rl/algorithms.py#L243) · [公共导出][ze68] · [文档][zd69]

</details>

<a name="api-zh-legacy_rl"></a>

<details>
<summary><code>train_rl (legacy)</code> — 历史随机采样包装器</summary>

保留旧的随机采样入口名称，不训练策略。

- **命名空间:** `fibernet.train_rl`
- **输入:** 历史 env_config 与回合数。
- **输出:** 当前内置 E*/ν* 路径在模拟前抛出 NotImplementedError。

> 当前不可用：安装可选依赖也不能启用这条内置路径。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/easy.py#L1257) · [公共导出][ze1] · [文档][zd69]

</details>

</details>

<details>
<summary><strong>制造导出</strong> · 7 个接口</summary>

<a name="api-zh-manufacturing_config"></a>

<details>
<summary><code>PlanarManufacturingConfig</code> — 平面路径配置</summary>

配置库中共享的平面拓扑与几何变形参数。

- **命名空间:** `fibernet.PlanarManufacturingConfig`
- **输入:** 基元、网格数、种子、位移谱和拓扑。
- **输出:** 供 compile_planar()/manufacturable_graph() 使用的配置。

> 基元尺度 10；路径不等于可打印。原 Kagome 基元改名 square_diamond（几何不变）。

<details>
<summary>文档中的数据传递 · 2</summary>

- → [`compile_planar`][z42]
- → [`compile_surface`][z43]

</details>

[源码][zs41] · [公共导出][ze1] · [文档][zd70]

</details>

<a name="api-zh-compile_planar"></a>

<details>
<summary><code>compile_planar</code> — 编译平面路径模型</summary>

从配置或工厂构建共享的制造拓扑。

- **命名空间:** `fibernet.compile_planar`
- **输入:** 平面配置或工厂及 boundary_twins 选项。
- **输出:** ManufacturingNetwork。

> 该生成器会构建自己的拓扑；保留已有图不变应使用图适配接口。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`PlanarManufacturingConfig`][z41]

</details>

[源码][zs42] · [公共导出][ze1] · [文档][zd70]

</details>

<a name="api-zh-compile_surface"></a>

<details>
<summary><code>compile_surface</code> — 将基元映射到曲面</summary>

将闭合基元映射到通过校验的四边形曲面网格。

- **命名空间:** `fibernet.compile_surface`
- **输入:** 三维顶点、四边形面、配置或工厂及 overscale。
- **输出:** 曲面 ManufacturingNetwork。

> 仅共享规定的网格角点身份；须满足规模预算和几何检查。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`PlanarManufacturingConfig`][z41]

</details>

[源码][zs43] · [公共导出][ze1] · [文档][zd70]

</details>

<a name="api-zh-route_from_graph"></a>

<details>
<summary><code>manufacturing_from_graph</code> — 从原图生成闭合路径</summary>

将已有连通、全偶度图转换为路径，不修补拓扑。

- **命名空间:** `fibernet.manufacturing_from_graph`
- **输入:** StructureGraph、graph_id、明确的 m/mm 单位与坐标系。
- **输出:** (ManufacturingNetwork, GraphBatch v2 快照)。

> 拒绝非空边内点；保留 ID、材料和半径来源记录。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`StructureGraph`][z1]
- → [`export_mapped_route`][z45]
- → [`GraphBatch`][z16]

</details>

[源码][zs44] · [公共导出][ze1] · [文档][zd71]

</details>

<a name="api-zh-export_route"></a>

<details>
<summary><code>export_mapped_route</code> — 导出带映射的闭合路径</summary>

输出毫米坐标 CSV 与稳定 ID 映射 JSON。

- **命名空间:** `fibernet.export_mapped_route`
- **输入:** 绑定的 network/snapshot 对与两个全新目标路径。
- **输出:** CSV、配套 JSON 与返回的映射元数据。

> CSV 旧列名中的 ID 为稠密行号，稳定 ID 由 JSON 映射；不是 G-code 或设备认证。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`manufacturing_from_graph`][z44]

</details>

[源码][zs45] · [公共导出][ze1] · [文档][zd71]

</details>

<a name="api-zh-trails_from_graph"></a>

<details>
<summary><code>manufacturing_trails_from_graph</code> — 物理边仅走一次的多段路径</summary>

为连通的奇度图生成多段路径，不添加物理纤维。

- **命名空间:** `fibernet.manufacturing_trails_from_graph`
- **输入:** 连通非空图、graph_id、明确的 m/mm 单位与坐标系。
- **输出:** (ManufacturingTrails, GraphBatch v2 快照)。

> 分段处是明确断点，不会自动生成段间行程。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`StructureGraph`][z1]
- → [`export_mapped_trails`][z47]
- → [`GraphBatch`][z16]

</details>

[源码][zs46] · [公共导出][ze1] · [文档][zd72]

</details>

<a name="api-zh-export_trails"></a>

<details>
<summary><code>export_mapped_trails</code> — 导出带映射的多段路径</summary>

输出含分段信息的毫米 CSV 与完整稳定 ID JSON 映射。

- **命名空间:** `fibernet.export_mapped_trails`
- **输入:** 绑定的 trails/snapshot 对与两个全新目标路径。
- **输出:** 分段 CSV、配套 JSON 和映射元数据。

> 各段之间没有连接；有效 JSON 与匹配 CSV 哈希共同表示导出完成。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`manufacturing_trails_from_graph`][z46]

</details>

[源码][zs47] · [公共导出][ze1] · [文档][zd72]

</details>

</details>

<details>
<summary><strong>读写与可视化</strong> · 8 个接口</summary>

<a name="api-zh-save_graph"></a>

<details>
<summary><code>StructureGraph.save_json</code> — 保存主结构图</summary>

在打开目标文件前完成原生图记录序列化。

- **命名空间:** `fibernet.StructureGraph.save_json`
- **输入:** StructureGraph 与父目录已存在的目标路径。
- **输出:** 原生图 JSON 文件。

> 不是原子文件事务，也不是求解器重启检查点。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- → [`StructureGraph.load_json`][z49]

</details>

[源码][zs48] · [公共导出][ze1] · [文档][zd73]

</details>

<a name="api-zh-load_graph"></a>

<details>
<summary><code>StructureGraph.load_json</code> — 重新读取原生几何</summary>

从配套的原生 JSON 模式重建图。

- **命名空间:** `fibernet.StructureGraph.load_json`
- **输入:** 原生 StructureGraph JSON 路径。
- **输出:** StructureGraph。

> 重新读取后须重新准备行控制，不能假设仍是旧的插入顺序。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph.save_json`][z48]
- → [`StructureGraph`][z1]

</details>

[源码][zs49] · [公共导出][ze1] · [文档][zd8]

</details>

<a name="api-zh-networkx"></a>

<details>
<summary><code>StructureGraph.to_networkx_lossless</code> — 原生 NetworkX 互换</summary>

导出携带 native-v1 记录的独立 MultiGraph。

- **命名空间:** `fibernet.StructureGraph.to_networkx_lossless`
- **输入:** StructureGraph。
- **输出:** 含稳定身份与顺序记录的 NetworkX MultiGraph。

> 通过 from_networkx_lossless 回读；任意 NetworkX 拓扑编辑不在该协议范围内。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs50] · [公共导出][ze1] · [文档][zd3]

</details>

<a name="api-zh-show"></a>

<details>
<summary><code>show</code> — 绘制结构图</summary>

按图声明的维度选择二维或三维绘制器。

- **命名空间:** `fibernet.show`
- **输入:** StructureGraph、主题与可选图片路径。
- **输出:** Matplotlib Figure 与可选保存的图片。

> 不同维度的绘制参数不同；该调用不进行模拟。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs51] · [公共导出][ze1] · [文档][zd2]

</details>

<a name="api-zh-deformation"></a>

<details>
<summary><code>render_deformation</code> — 比较几何状态</summary>

并排绘制原始与变形后的结构图。

- **命名空间:** `fibernet.render_deformation`
- **输入:** 两张图；可选位移数组与 node_ids。
- **输出:** Matplotlib Figure。

> 变形图与身份对齐数据由调用方提供；绘图不是求解。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs52] · [公共导出][ze1] · [文档][zd74]

</details>

<a name="api-zh-vtu_line_fields"></a>

<details>
<summary><code>write_vtu_bundle</code> — 导出直纤维及结果字段</summary>

用可选的 meshio 写出几何及完整的节点或单元字段。

- **命名空间:** `fibernet.io.meshio_adapter.write_vtu_bundle`
- **输入:** 直纤维 StructureGraph、指定长度单位、新目录，以及可选的完整节点或单元字段。
- **输出:** network.vtu 和 manifest.json，保留线单元端点顺序及稳定 ID。

> 拒绝含内部点的边；不插值、不补齐字段、不换算单位。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`][z1]
- ← [`solve_linear_transport`][z24]

</details>

[源码][zs75] · [公共导出][ze75] · [文档][zd76]

</details>

<a name="api-zh-vtu_polyline_geometry"></a>

<details>
<summary><code>write_polyline_vtu_bundle</code> — 导出原始纤维折线</summary>

用可选的 meshio 写出按原顺序排列的边采样点和分段来源。

- **命名空间:** `fibernet.io.meshio_adapter.write_polyline_vtu_bundle`
- **输入:** 坐标有限且可精确表示的三维 StructureGraph、指定长度单位及新目录。
- **输出:** VTU 线单元、源边 ID 与分段序号，以及清单文件。

> 仅导出几何；不拟合曲线，也不将求解字段分配给子段。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`][z1]

</details>

[源码][zs76] · [公共导出][ze75] · [文档][zd76]

</details>

<a name="api-zh-numpy_graph"></a>

<details>
<summary><code>from_numpy</code> — 数值数组导入</summary>

从经校验的密集数组构建直纤维图。

- **命名空间:** `fibernet.StructureGraph.from_numpy`
- **输入:** 节点坐标行、端点行索引、半径及可选稳定 ID。
- **输出:** 独立的 StructureGraph，保留稳定拓扑及正常缓存。

> 重合节点与平行边保留；不用于曲线或材料持久化。

<details>
<summary>文档中的数据传递 · 1</summary>

- → [`StructureGraph`][z1]

</details>

[源码][zs84] · [公共导出][ze1] · [文档][zd56]

</details>

</details>

关系链接指向本语言条目。完整表列出每条传递契约；数据衔接由调用方完成。

[ze1]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/__init__.py
[zd2]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/README.md
[zd3]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/API_LAYERS.md
[zd4]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/pattern.py
[zd5]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/tiling.py
[ze6]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/gen/custom_cells.py
[zd7]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/METHODS_CUSTOM_CELL_UNIFIED.md
[zd8]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/STABLE_NODAL_CONTROLS.md
[zd9]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/DYNAMIC_AXIAL_VISCOELASTICITY.md
[ze10]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/units.py
[ze11]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/__init__.py
[ze12]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/ml/__init__.py
[zd13]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/GRAPH_TRAINING_CONTRACT.md
[ze14]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/io/tet4_meshio.py
[zd15]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/TET4_VTU_BUNDLE.md
[ze16]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/fiber_adhesion.py
[zd17]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/FIBER_ADHESION.md
[zd18]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/TAICHI_API_DISPATCH.md
[ze19]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/fem.py
[zd20]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/METHODS_BEAM_FEM_CONTRACT.md
[ze21]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/geometrically_exact.py
[zd22]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/GEOMETRICALLY_EXACT_FRAME.md
[ze23]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/homogenization.py
[zd24]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/PERIODIC_FRAME_HOMOGENIZATION.md
[zd25]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/METHODS_CURVE_INVERSE_UNIFIED.md
[zd26]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/ONE_WAY_JOULE_HEATING.md
[ze27]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/integrations/lammps_backend.py
[zd28]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/integrations/LAMMPS_HARMONIC_CLI.md
[ze29]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/deformed_transport.py
[zd30]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/DEFORMED_TRANSPORT_PREPARATION.md
[ze31]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_loads.py
[zd32]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/TET4_TRACTION.md
[ze33]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4.py
[zd34]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/TET4_STATIC.md
[ze35]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_dc.py
[zd36]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/TET4_DC_JOULE.md
[zd37]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/TET4_DC_JOULE.md#calculate-four-terminal-voltage-directly-from-the-drive-current
[ze38]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_pore_interface.py
[zd39]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/TET4_OPEN_STOKES.md
[ze40]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_open_stokes.py
[ze41]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_pore.py
[zd42]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/api/PERIODIC_STOKES.md
[ze43]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_modal.py
[zd44]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/TET4_MODAL.md
[ze45]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/fracture/__init__.py
[zd46]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/FRACTURE_METHODS.md
[ze47]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/fiber_strand.py
[ze48]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/interlayer_fiber_contact.py
[zd49]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/INTERLAYER_CONTACT.md
[ze50]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_resistance_attribution.py
[ze51]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/electrostatics.py
[zd52]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/architecture/fixed-charge-electrostatic-loads.md
[ze53]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/linear_transport.py
[zd54]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/PERIODIC_LINEAR_TRANSPORT.md
[ze55]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/planar_fiber_contact.py
[zd56]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/api/ARRAY_AND_PLANAR_CONTACT.md
[zd57]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/api/INTERLAYER_FRICTION.md
[ze58]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/sim/tet4_hyperelastic.py
[zd59]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/TET4_COUPLED_WALL.md
[zd60]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/FEATURE_AVAILABILITY.md
[ze61]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/analysis/__init__.py
[zd62]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/examples/snapshot_features_workflow.py
[zd63]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/architecture/topology-metrics.md
[zd64]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/architecture/geometry-paths.md
[zd65]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/examples/tensile_recruitment_quickstart.py
[zd66]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/examples/physical_dataset_workflow.py
[zd67]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/examples/physical_learning_workflow.py
[ze68]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/rl/__init__.py
[zd69]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/RL_COMPATIBILITY.md
[zd70]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/METHODS_MANUFACTURING_UNIFIED.md
[zd71]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/MANUFACTURING_GRAPH_MAPPING.md
[zd72]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/MULTISTROKE_MANUFACTURING.md
[zd73]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/core/structure_graph.py
[zd74]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/architecture/result-identity-contract.md
[ze75]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/fibernet/io/meshio_adapter.py
[zd76]: https://github.com/GellmanSparrowS/fibernet/blob/7bb6976c48406d0370b7cc0e218e547b01563baa/docs/integrations/MESHIO_USAGE.md

<!-- api-navigation:zh:end -->
<!-- locale:zh:end -->
