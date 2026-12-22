# FiberNet 接口关系导航

[返回首页](../../README_CN.md) · [English](WORKFLOW_MAP.md)

<!-- locale:zh:start -->
<!-- api-navigation:zh:slot --><!-- api-navigation:zh:start -->

## API 关系导航

按 7 类工作流程浏览 83 个代表性接口。展开查看命名空间、输入输出及关系。模块清单：[`code_registry.json`](../../code_registry.json)。

![按工作流程查看接口之间的有向数据传递。完整文字表见下方。](../media/ui/api-relationship-map-zh.svg)

静态有向弦图，非交互或运行时调用图。展开下方接口查看关系。

<details>
<summary>完整数据传递表 · 106 条</summary>

dataflow 由调用方衔接，非自动转换或运行时调用；源码列链接到两端声明。

| 来源接口 | 目标接口 | 数据传递契约 | 源码参考 |
| --- | --- | --- | --- |
| [`fibernet.octet_fcc_v1`](#user-content-api-zh-octet) | [`fibernet.StructureGraph`](#user-content-api-zh-graph) | 生成版本化几何 | [来源][api-zh-s4] / [目标][api-zh-s1] |
| [`fibernet.pattern_2d`](#user-content-api-zh-pattern_2d) | [`fibernet.StructureGraph`](#user-content-api-zh-graph) | 生成二维图 | [来源][api-zh-s2] / [目标][api-zh-s1] |
| [`fibernet.pattern_3d`](#user-content-api-zh-pattern_3d) | [`fibernet.StructureGraph`](#user-content-api-zh-graph) | 生成三维图 | [来源][api-zh-s3] / [目标][api-zh-s1] |
| [`fibernet.register_unit`](#user-content-api-zh-register_unit) | [`fibernet.pattern_2d`](#user-content-api-zh-pattern_2d) | 注册基元工厂 | [来源][api-zh-s5] / [目标][api-zh-s2] |
| [`fibernet.tile_2d`](#user-content-api-zh-tile) | [`fibernet.StructureGraph`](#user-content-api-zh-graph) | 传入焊接后的图，保留独立的物理平行边。 | [来源][api-zh-s6] / [目标][api-zh-s1] |
| [`fibernet.sim.prepare_nodal_controls`](#user-content-api-zh-controls) | [`fibernet.sim.PreparedNodalControls`](#user-content-api-zh-prepared_controls) | 返回已准备的控制 | [来源][api-zh-s13] / [目标][api-zh-s14] |
| [`fibernet.StructureGraph.with_edge_materials`](#user-content-api-zh-edge_materials) | [`fibernet.sim.fem.BeamFrameFEM`](#user-content-api-zh-fem) | 把修改后的图传入 stretch_test(..., nonlinear=False, material_mode='graph', length_unit='m') | [来源][api-zh-s52] / [目标][api-zh-s19] |
| [`fibernet.sim.fiber_adhesion.BilinearPointJunction`](#user-content-api-zh-fiber_cohesive_junction) | [`fibernet.sim.fiber_adhesion.simulate_fiber_sphere_adhesion`](#user-content-api-zh-fiber_sphere_adhesion) | 为指定交点或预设断裂位置传入各自的材料律。 | [来源][api-zh-s70] / [目标][api-zh-s68] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.fracture.FractureSolver.run`](#user-content-api-zh-beam_fracture) | 用稳定 ID 指定焊接直梁、夹持节点和初始缺口 | [来源][api-zh-s1] / [目标][api-zh-s67] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.prepare_nodal_controls`](#user-content-api-zh-controls) | 绑定支座与载荷 ID | [来源][api-zh-s1] / [目标][api-zh-s13] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.render_deformation`](#user-content-api-zh-deformation) | 原图与调用方提供的变形图 | [来源][api-zh-s1] / [目标][api-zh-s51] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.deformed_transport.prepare_deformed_transport_3d`](#user-content-api-zh-deformed_transport_3d) | 三维直杆参考几何，明确长度单位 | [来源][api-zh-s1] / [目标][api-zh-s53] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.StructureGraph.with_edge_materials`](#user-content-api-zh-edge_materials) | 在共享结构图上按 ID 选物理边 | [来源][api-zh-s1] / [目标][api-zh-s52] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.GraphFeatureExtractor`](#user-content-api-zh-features94) | 传入符合条件且无物理平行边的图；旧版特征模式会拒绝物理平行边。 | [来源][api-zh-s1] / [目标][api-zh-s27] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.interlayer_fiber_contact.InterlayerFiberContact`](#user-content-api-zh-fiber_interlayer_init) | 将图分成两组不共用节点的边。 | [来源][api-zh-s1] / [目标][api-zh-s71] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.fiber_adhesion.simulate_fiber_sphere_adhesion`](#user-content-api-zh-fiber_sphere_adhesion) | 传入符合条件的直纤维图，并显式指定质量和接触参数。 | [来源][api-zh-s1] / [目标][api-zh-s68] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.fiber_strand.split_straight_spans`](#user-content-api-zh-fiber_strand_split) | 按稳定物理边 ID 选择内部断点。 | [来源][api-zh-s1] / [目标][api-zh-s69] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.electrostatics.evaluate_electrostatic_loads`](#user-content-api-zh-fixed_charge_loads) | 传入三维图的直边 | [来源][api-zh-s1] / [目标][api-zh-s77] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.analysis.frame_criticality.analyze_frame_pair_compliance`](#user-content-api-zh-frame_pair_compliance) | 使用直三维杆与稳定图ID；另给夹持和工况。 | [来源][api-zh-s1] / [目标][api-zh-s78] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.geometrically_exact.solve_geometrically_exact_frame_3d`](#user-content-api-zh-geometrically_exact_frame) | 稳定几何与支座 ID。 | [来源][api-zh-s1] / [目标][api-zh-s20] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.ml.graph_batch`](#user-content-api-zh-graph_batch) | 创建主结构图快照 | [来源][api-zh-s1] / [目标][api-zh-s32] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.integrations.lammps_backend.prepare_harmonic_beads`](#user-content-api-zh-lammps_prepare) | 直边三维几何 | [来源][api-zh-s1] / [目标][api-zh-s25] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.StructureGraph.to_networkx_lossless`](#user-content-api-zh-networkx) | 携带原生记录的 MultiGraph 视图 | [来源][api-zh-s1] / [目标][api-zh-s49] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.analysis.analyze_geometry_paths`](#user-content-api-zh-paths) | 已保存的 XYZ 几何 | [来源][api-zh-s1] / [目标][api-zh-s30] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.voxel_pore.rasterize_periodic_fiber_pore`](#user-content-api-zh-periodic_fiber_pore_raster) | 使用主晶胞坐标及明确周期像。 | [来源][api-zh-s1] / [目标][api-zh-s80] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.homogenization.homogenize_periodic_frame`](#user-content-api-zh-periodic_frame) | 指定晶胞与周期平移。 | [来源][api-zh-s1] / [目标][api-zh-s21] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.homogenization.solve_periodic_frame_response`](#user-content-api-zh-periodic_ge_frame_response) | 传稳定图ID、晶胞和明确边周期像；选择F。 | [来源][api-zh-s1] / [目标][api-zh-s81] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.sim.linear_transport.solve_periodic_linear_transport`](#user-content-api-zh-periodic_linear_transport) | 周期拓扑及稳定边 ID | [来源][api-zh-s1] / [目标][api-zh-s83] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.ReducedBeamSolver`](#user-content-api-zh-reduced) | 同一 XY 平面；拒绝非空 internal_points；调用方需先准备实际图节点与直边 | [来源][api-zh-s1] / [目标][api-zh-s22] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.manufacturing_from_graph`](#user-content-api-zh-route_from_graph) | 连通全偶度图 | [来源][api-zh-s1] / [目标][api-zh-s43] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.StructureGraph.save_json`](#user-content-api-zh-save_graph) | 原生图序列化 | [来源][api-zh-s1] / [目标][api-zh-s47] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.show`](#user-content-api-zh-show) | 图声明的维度 | [来源][api-zh-s1] / [目标][api-zh-s50] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.simulate`](#user-content-api-zh-simulate) | 几何输入；spring/taichi 默认采用 reject_internal_points；显式 endpoint_chord 只计算端点弦 | [来源][api-zh-s1] / [目标][api-zh-s17] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.analysis.SnapshotFeatureExtractor`](#user-content-api-zh-snapshot) | extract_graph(graph) | [来源][api-zh-s1] / [目标][api-zh-s28] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.tile_2d`](#user-content-api-zh-tile) | 基元图输入 | [来源][api-zh-s1] / [目标][api-zh-s6] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.analysis.analyze_topology`](#user-content-api-zh-topology) | 物理拓扑 | [来源][api-zh-s1] / [目标][api-zh-s29] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.manufacturing_trails_from_graph`](#user-content-api-zh-trails_from_graph) | 允许奇度节点的连通图 | [来源][api-zh-s1] / [目标][api-zh-s45] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.solve_linear_transport`](#user-content-api-zh-transport) | 几何与稳定 ID | [来源][api-zh-s1] / [目标][api-zh-s23] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.io.meshio_adapter.write_vtu_bundle`](#user-content-api-zh-vtu_line_fields) | 传入不含边内部点的图，指定长度单位及新目录。 | [来源][api-zh-s1] / [目标][api-zh-s73] |
| [`fibernet.StructureGraph`](#user-content-api-zh-graph) | [`fibernet.io.meshio_adapter.write_polyline_vtu_bundle`](#user-content-api-zh-vtu_polyline_geometry) | 传入保留原顺序采样点的图，并保留各段与源边的对应关系。 | [来源][api-zh-s1] / [目标][api-zh-s74] |
| [`fibernet.Material`](#user-content-api-zh-material) | [`fibernet.StructureGraph.with_edge_materials`](#user-content-api-zh-edge_materials) | 传入 Material 或覆盖指定属性 | [来源][api-zh-s10] / [目标][api-zh-s52] |
| [`fibernet.Material`](#user-content-api-zh-material) | [`fibernet.pattern_2d`](#user-content-api-zh-pattern_2d) | 显式材料参数 | [来源][api-zh-s10] / [目标][api-zh-s2] |
| [`fibernet.Material`](#user-content-api-zh-material) | [`fibernet.pattern_3d`](#user-content-api-zh-pattern_3d) | 显式材料参数 | [来源][api-zh-s10] / [目标][api-zh-s3] |
| [`fibernet.sim.PreparedNodalControls`](#user-content-api-zh-prepared_controls) | [`fibernet.sim.fem.BeamFrameFEM`](#user-content-api-zh-fem) | 通过 fem_kwargs(graph) 传入原始求解 | [来源][api-zh-s14] / [目标][api-zh-s19] |
| [`fibernet.sim.PreparedNodalControls`](#user-content-api-zh-prepared_controls) | [`fibernet.TaichiEngine`](#user-content-api-zh-taichi) | taichi_kwargs(graph) | [来源][api-zh-s14] / [目标][api-zh-s18] |
| [`fibernet.SimResult`](#user-content-api-zh-sim_result) | [`fibernet.sim.deformed_transport.prepare_deformed_transport_3d`](#user-content-api-zh-deformed_transport_3d) | 将完整 xyz 位移转换为米，并显式按参考图节点 ID 建立映射 | [来源][api-zh-s15] / [目标][api-zh-s53] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_dc.solve_dc_tet4`](#user-content-api-zh-tet4_dc) | 已校验的实体网格，按材料 ID 提供独立电导率表 | [来源][api-zh-s54] / [目标][api-zh-s58] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_resistance_attribution.compare_tet4_resistance`](#user-content-api-zh-tet4_dc_attribution) | 传入未变形参考网格，并明确指定参考和改变后的电导率表 | [来源][api-zh-s54] / [目标][api-zh-s75] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_hyperelastic.solve_hyperelastic_tet4`](#user-content-api-zh-tet4_hyperelastic) | 用稳定ID和各向同性材料；传入载荷、支撑及可选Jm标签。 | [来源][api-zh-s54] / [目标][api-zh-s82] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_modal.solve_modal_tet4`](#user-content-api-zh-tet4_modal) | 在弹性网格之外，按节点 ID 指定约束、按材料 ID 指定密度 | [来源][api-zh-s54] / [目标][api-zh-s66] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_open_stokes.solve_open_pressure_stokes`](#user-content-api-zh-tet4_open_single) | 传入一套符合条件的固定孔隙网格和一组压降、黏度参数 | [来源][api-zh-s54] / [目标][api-zh-s64] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_open_stokes.sweep_open_pressure_stokes`](#user-content-api-zh-tet4_open_sweep) | 传入一套符合条件的固定孔隙网格及驱动参数 | [来源][api-zh-s54] / [目标][api-zh-s65] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_pore.solve_x_periodic_stokes`](#user-content-api-zh-tet4_periodic_stokes) | 传入 X 向两端周期匹配的流体网格，而非固体纤维网格。 | [来源][api-zh-s54] / [目标][api-zh-s63] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_pore_interface.prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall) | 分别传入参考实体和孔隙网格，确保单位一致、界面共形 | [来源][api-zh-s54] / [目标][api-zh-s60] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4.solve_static_tet4`](#user-content-api-zh-tet4_static) | 已校验的参考实体及其弹性材料定义 | [来源][api-zh-s54] / [目标][api-zh-s56] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4.solve_static_tet4_load_cases`](#user-content-api-zh-tet4_static_load_cases) | 使用同一实体，保持几何、弹性材料和约束方向不变 | [来源][api-zh-s54] / [目标][api-zh-s57] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_loads.nodal_forces_from_traction`](#user-content-api-zh-tet4_surface_traction) | 在参考实体上按稳定节点 ID 选取外表面三角形 | [来源][api-zh-s54] / [目标][api-zh-s55] |
| [`fibernet.io.tet4_meshio.Tet4Bundle`](#user-content-api-zh-tet4_bundle) | [`fibernet.sim.tet4_dc.solve_terminal_dc_tet4`](#user-content-api-zh-tet4_terminal_dc) | 传入单个连通实体网格，另行指定各电极组的稳定节点 ID 和净电流。 | [来源][api-zh-s54] / [目标][api-zh-s59] |
| [`fibernet.LinearViscoelasticMaterial`](#user-content-api-zh-visco_material) | [`fibernet.sim.fem.BeamFrameFEM`](#user-content-api-zh-fem) | history(material=...) | [来源][api-zh-s11] / [目标][api-zh-s19] |
| [`fibernet.sim.fracture.FractureSolver.run`](#user-content-api-zh-beam_fracture) | [`fibernet.solve_linear_transport`](#user-content-api-zh-transport) | 按原始边 ID 排序对齐有效边掩码，将断边电导置零，保持参考几何和电极不变 | [来源][api-zh-s67] / [目标][api-zh-s23] |
| [`fibernet.sim.deformed_transport.prepare_deformed_transport_3d`](#user-content-api-zh-deformed_transport_3d) | [`fibernet.solve_linear_transport`](#user-content-api-zh-transport) | 传入变形图和更新的边电导（S），另行指定电极电压 | [来源][api-zh-s53] / [目标][api-zh-s23] |
| [`fibernet.sim.fem.BeamFrameFEM`](#user-content-api-zh-fem) | [`fibernet.SimResult`](#user-content-api-zh-sim_result) | 通过 to_sim_result(...) 转换 | [来源][api-zh-s19] / [目标][api-zh-s15] |
| [`fibernet.sim.interlayer_fiber_contact.InterlayerFiberContact`](#user-content-api-zh-fiber_interlayer_init) | [`fibernet.sim.interlayer_fiber_contact.InterlayerFiberContact.evaluate`](#user-content-api-zh-fiber_interlayer_eval) | 用已准备的接触评估器调用 evaluate。 | [来源][api-zh-s71] / [目标][api-zh-s72] |
| [`fibernet.sim.fiber_strand.split_straight_spans`](#user-content-api-zh-fiber_strand_split) | [`fibernet.sim.fiber_adhesion.simulate_fiber_sphere_adhesion`](#user-content-api-zh-fiber_sphere_adhesion) | 转移边属性并重算节点质量后，传入拆分后的图与接缝节点。 | [来源][api-zh-s69] / [目标][api-zh-s68] |
| [`fibernet.sim.electrostatics.evaluate_electrostatic_loads`](#user-content-api-zh-fixed_charge_loads) | [`fibernet.sim.fem.BeamFrameFEM`](#user-content-api-zh-fem) | 按节点 ID 准备节点力，再调用三维梁求解 | [来源][api-zh-s77] / [目标][api-zh-s19] |
| [`fibernet.sim.geometrically_exact.solve_geometrically_exact_frame_3d`](#user-content-api-zh-geometrically_exact_frame) | [`fibernet.solve_linear_transport`](#user-content-api-zh-transport) | 用弧长、截面积和电导率计算边电导。 | [来源][api-zh-s20] / [目标][api-zh-s23] |
| [`fibernet.integrations.lammps_backend.prepare_harmonic_beads`](#user-content-api-zh-lammps_prepare) | [`fibernet.integrations.lammps_backend.LAMMPSTask`](#user-content-api-zh-lammps_task) | PreparedRun | [来源][api-zh-s25] / [目标][api-zh-s26] |
| [`fibernet.sim.voxel_pore.rasterize_periodic_fiber_pore`](#user-content-api-zh-periodic_fiber_pore_raster) | [`fibernet.sim.voxel_pore.solve_periodic_voxel_permeability`](#user-content-api-zh-periodic_voxel_permeability) | 传入流体掩膜及相同周期和单位。 | [来源][api-zh-s80] / [目标][api-zh-s79] |
| [`fibernet.sim.homogenization.homogenize_periodic_frame`](#user-content-api-zh-periodic_frame) | [`fibernet.sim.tet4.solve_static_tet4`](#user-content-api-zh-tet4_static) | 数值可分辨、正定的三维刚度经 Material 按工程 Voigt 顺序传参；另行划分网格。 | [来源][api-zh-s21] / [目标][api-zh-s56] |
| [`fibernet.sim.homogenization.solve_periodic_frame_response`](#user-content-api-zh-periodic_ge_frame_response) | [`fibernet.sim.linear_transport.solve_periodic_linear_transport`](#user-content-api-zh-periodic_linear_transport) | 传入变形晶胞及独立根据弧长计算的边电导。 | [来源][api-zh-s81] / [目标][api-zh-s83] |
| [`fibernet.ReducedBeamSolver`](#user-content-api-zh-reduced) | [`fibernet.ml.PlanarPhysicalDataset`](#user-content-api-zh-physical_dataset) | 所配置的物理标签 | [来源][api-zh-s22] / [目标][api-zh-s34] |
| [`fibernet.ReducedBeamSolver`](#user-content-api-zh-reduced) | [`fibernet.analysis.analyze_tensile_recruitment`](#user-content-api-zh-recruitment) | 提取对齐的应变、边与夹持数组 | [来源][api-zh-s22] / [目标][api-zh-s31] |
| [`fibernet.simulate`](#user-content-api-zh-simulate) | [`fibernet.sim.fem.BeamFrameFEM`](#user-content-api-zh-fem) | fem 路径 | [来源][api-zh-s17] / [目标][api-zh-s19] |
| [`fibernet.simulate`](#user-content-api-zh-simulate) | [`fibernet.SimResult`](#user-content-api-zh-sim_result) | 受支持的力学结果 | [来源][api-zh-s17] / [目标][api-zh-s15] |
| [`fibernet.simulate`](#user-content-api-zh-simulate) | [`fibernet.TaichiEngine`](#user-content-api-zh-taichi) | spring/taichi 路径 | [来源][api-zh-s17] / [目标][api-zh-s18] |
| [`fibernet.TaichiEngine`](#user-content-api-zh-taichi) | [`fibernet.SimResult`](#user-content-api-zh-sim_result) | 弹簧结果 | [来源][api-zh-s18] / [目标][api-zh-s15] |
| [`fibernet.sim.tet4_hyperelastic.solve_hyperelastic_tet4`](#user-content-api-zh-tet4_hyperelastic) | [`fibernet.sim.tet4_pore_interface.prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall) | 调用方可传入匹配实体稳定ID的SI位移，在孔隙几何包络内更新形状。 | [来源][api-zh-s82] / [目标][api-zh-s60] |
| [`fibernet.sim.tet4_modal.solve_modal_tet4`](#user-content-api-zh-tet4_modal) | [`fibernet.sim.tet4_dc.solve_dc_tet4`](#user-content-api-zh-tet4_dc) | 选定振型幅值，按稳定节点 ID 对齐位移，把米换为网格单位并检查单元取向；保持电极 ID 和电导率不变。 | [来源][api-zh-s66] / [目标][api-zh-s58] |
| [`fibernet.sim.tet4_modal.solve_modal_tet4`](#user-content-api-zh-tet4_modal) | [`fibernet.sim.tet4_resistance_attribution.tet4_geometric_resistance_sensitivity`](#user-content-api-zh-tet4_dc_initial_geometry) | 给振型方向指定以米为单位的实际幅值；对齐节点行，保持电导率和电极不变。 | [来源][api-zh-s66] / [目标][api-zh-s76] |
| [`fibernet.sim.tet4_open_stokes.solve_open_pressure_stokes`](#user-content-api-zh-tet4_open_single) | [`fibernet.sim.tet4_pore_interface.prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall) | 将当前共形孔隙P2/P1解及黏度传入weak_open_stokes_wall_forces。 | [来源][api-zh-s64] / [目标][api-zh-s60] |
| [`fibernet.sim.tet4_pore_interface.prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall) | [`fibernet.sim.tet4.solve_static_tet4`](#user-content-api-zh-tet4_static) | 使用返回的离散流体载荷（N）及参考实体支撑条件。 | [来源][api-zh-s60] / [目标][api-zh-s56] |
| [`fibernet.sim.tet4_pore_interface.prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall) | [`fibernet.sim.tet4_pore_interface.PoreWallMotion.solve_static_and_deform`](#user-content-api-zh-tet4_static_pore) | 在已准备的 PoreWallMotion 上用同一参考实体求解 | [来源][api-zh-s60] / [目标][api-zh-s61] |
| [`fibernet.sim.tet4.solve_static_tet4`](#user-content-api-zh-tet4_static) | [`fibernet.sim.tet4_dc.solve_dc_tet4`](#user-content-api-zh-tet4_dc) | 按参考节点 ID 对齐位移，将米换为网格单位，检查单元取向后再求解变形实体直流 | [来源][api-zh-s56] / [目标][api-zh-s58] |
| [`fibernet.sim.tet4.solve_static_tet4`](#user-content-api-zh-tet4_static) | [`fibernet.sim.tet4_resistance_attribution.compare_tet4_resistance`](#user-content-api-zh-tet4_dc_attribution) | 传入同一参考实体的 displacement_m 和对应 node_ids，另行指定固定电极电压 | [来源][api-zh-s56] / [目标][api-zh-s75] |
| [`fibernet.sim.tet4.solve_static_tet4`](#user-content-api-zh-tet4_static) | [`fibernet.sim.tet4_resistance_attribution.tet4_geometric_resistance_sensitivity`](#user-content-api-zh-tet4_dc_initial_geometry) | 使用同一参考网格及节点 ID，将静力位移（m）作为求导方向。 | [来源][api-zh-s56] / [目标][api-zh-s76] |
| [`fibernet.sim.tet4.solve_static_tet4`](#user-content-api-zh-tet4_static) | [`fibernet.sim.tet4_dc.solve_terminal_dc_tet4`](#user-content-api-zh-tet4_terminal_dc) | 按参考节点 ID 对齐位移并将米换为网格单位；检查单元取向，保留电极组 ID，令净电流总和为零。 | [来源][api-zh-s56] / [目标][api-zh-s59] |
| [`fibernet.sim.tet4_pore_interface.PoreWallMotion.solve_static_and_deform`](#user-content-api-zh-tet4_static_pore) | [`fibernet.sim.tet4_open_stokes.solve_matched_open_pressure_stokes`](#user-content-api-zh-tet4_open_matched) | 传入返回的变形孔隙与原参考孔隙，另行指定压降和黏度 | [来源][api-zh-s61] / [目标][api-zh-s62] |
| [`fibernet.sim.tet4_loads.nodal_forces_from_traction`](#user-content-api-zh-tet4_surface_traction) | [`fibernet.sim.tet4.solve_static_tet4`](#user-content-api-zh-tet4_static) | 在同一网格上将节点力（N）传入 forces_by_id，另行指定约束 | [来源][api-zh-s55] / [目标][api-zh-s56] |
| [`fibernet.sim.tet4_loads.nodal_forces_from_traction`](#user-content-api-zh-tet4_surface_traction) | [`fibernet.sim.tet4.solve_static_tet4_load_cases`](#user-content-api-zh-tet4_static_load_cases) | 把每组参考面牵引转换成节点力映射，再按工况顺序放入 force_cases 列表或元组 | [来源][api-zh-s55] / [目标][api-zh-s57] |
| [`fibernet.sim.tet4_loads.nodal_forces_from_traction`](#user-content-api-zh-tet4_surface_traction) | [`fibernet.sim.tet4_pore_interface.PoreWallMotion.solve_static_and_deform`](#user-content-api-zh-tet4_static_pore) | 使用同一实体参考网格，将转换后的节点力（N）传入 forces_by_id | [来源][api-zh-s55] / [目标][api-zh-s61] |
| [`fibernet.sim.tet4_dc.solve_terminal_dc_tet4`](#user-content-api-zh-tet4_terminal_dc) | [`fibernet.sim.tet4_dc.solve_dc_tet4`](#user-content-api-zh-tet4_dc) | 保留网格和电导率；将端电压施加到对应电极的每个节点，包括感测电极。 | [来源][api-zh-s59] / [目标][api-zh-s58] |
| [`fibernet.solve_linear_transport`](#user-content-api-zh-transport) | [`fibernet.run_joule_heating`](#user-content-api-zh-joule) | 以电结果构造热源 | [来源][api-zh-s23] / [目标][api-zh-s24] |
| [`fibernet.solve_linear_transport`](#user-content-api-zh-transport) | [`fibernet.io.meshio_adapter.write_vtu_bundle`](#user-content-api-zh-vtu_line_fields) | 在同一张图上按稳定 ID 对应电势和有符号电流，提供完整的节点及单元映射。 | [来源][api-zh-s23] / [目标][api-zh-s73] |
| [`fibernet.GraphFeatureExtractor`](#user-content-api-zh-features94) | [`fibernet.ml.FiberNetDataset`](#user-content-api-zh-dataset) | 将特征值与 feature_contract 元数据封装为 DatasetSample 记录 | [来源][api-zh-s27] / [目标][api-zh-s33] |
| [`fibernet.ml.CurveInverseDesigner`](#user-content-api-zh-curve_inverse) | [`fibernet.ReducedBeamSolver`](#user-content-api-zh-reduced) | 默认候选评估器 | [来源][api-zh-s37] / [目标][api-zh-s22] |
| [`fibernet.ml.graph_batch`](#user-content-api-zh-graph_batch) | [`fibernet.ml.GraphBatch`](#user-content-api-zh-graph_batch_type) | 返回 GraphBatch | [来源][api-zh-s32] / [目标][api-zh-s16] |
| [`fibernet.ml.light_features`](#user-content-api-zh-light_features) | [`fibernet.ml.PhysicalRegressor`](#user-content-api-zh-regressor) | 将 14 维向量逐行组成 X，并提供对应的 Y 标签 | [来源][api-zh-s35] / [目标][api-zh-s36] |
| [`fibernet.ml.PlanarPhysicalDataset`](#user-content-api-zh-physical_dataset) | [`fibernet.ml.PhysicalRegressor`](#user-content-api-zh-regressor) | arrays()：X 与 Y | [来源][api-zh-s34] / [目标][api-zh-s36] |
| [`fibernet.PlanarManufacturingConfig`](#user-content-api-zh-manufacturing_config) | [`fibernet.compile_planar`](#user-content-api-zh-compile_planar) | 配置或工厂 | [来源][api-zh-s40] / [目标][api-zh-s41] |
| [`fibernet.PlanarManufacturingConfig`](#user-content-api-zh-manufacturing_config) | [`fibernet.compile_surface`](#user-content-api-zh-compile_surface) | 配置或工厂 | [来源][api-zh-s40] / [目标][api-zh-s42] |
| [`fibernet.manufacturing_from_graph`](#user-content-api-zh-route_from_graph) | [`fibernet.export_mapped_route`](#user-content-api-zh-export_route) | network 与绑定快照 | [来源][api-zh-s43] / [目标][api-zh-s44] |
| [`fibernet.manufacturing_from_graph`](#user-content-api-zh-route_from_graph) | [`fibernet.ml.GraphBatch`](#user-content-api-zh-graph_batch_type) | 返回来源快照 | [来源][api-zh-s43] / [目标][api-zh-s16] |
| [`fibernet.manufacturing_trails_from_graph`](#user-content-api-zh-trails_from_graph) | [`fibernet.export_mapped_trails`](#user-content-api-zh-export_trails) | trails 与绑定快照 | [来源][api-zh-s45] / [目标][api-zh-s46] |
| [`fibernet.manufacturing_trails_from_graph`](#user-content-api-zh-trails_from_graph) | [`fibernet.ml.GraphBatch`](#user-content-api-zh-graph_batch_type) | 返回来源快照 | [来源][api-zh-s45] / [目标][api-zh-s16] |
| [`fibernet.StructureGraph.load_json`](#user-content-api-zh-load_graph) | [`fibernet.StructureGraph`](#user-content-api-zh-graph) | 重建的结构图 | [来源][api-zh-s48] / [目标][api-zh-s1] |
| [`fibernet.StructureGraph.save_json`](#user-content-api-zh-save_graph) | [`fibernet.StructureGraph.load_json`](#user-content-api-zh-load_graph) | 配套原生 JSON 文件 | [来源][api-zh-s47] / [目标][api-zh-s48] |

**记录归属（containment，非数据传递）：**
- [`fibernet.StructureGraph`](#user-content-api-zh-graph) → [`fibernet.SNode`](#user-content-api-zh-snode) — 拥有节点记录
- [`fibernet.StructureGraph`](#user-content-api-zh-graph) → [`fibernet.SEdge`](#user-content-api-zh-sedge) — 拥有物理边记录

下方按流程分组，非类继承。

[api-zh-s67]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/fracture/__init__.py#L251
[api-zh-s41]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/manufacturing.py#L291
[api-zh-s42]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/manufacturing.py#L400
[api-zh-s13]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/nodal_controls.py#L87
[api-zh-s37]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/ml/curve_inverse.py#L248
[api-zh-s33]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/ml/dataset.py#L230
[api-zh-s51]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/viz/render.py#L424
[api-zh-s53]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/deformed_transport.py#L273
[api-zh-s52]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/structure_graph.py#L1358
[api-zh-s44]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/manufacturing_bridge.py#L296
[api-zh-s46]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/manufacturing_trails.py#L282
[api-zh-s27]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/analysis/graph_features.py#L98
[api-zh-s19]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/ml/beam_frame_fem.py#L49
[api-zh-s70]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/_cohesive_junction.py#L10
[api-zh-s72]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/interlayer_fiber_contact.py#L267
[api-zh-s71]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/interlayer_fiber_contact.py#L199
[api-zh-s68]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/fiber_adhesion.py#L104
[api-zh-s69]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/fiber_strand.py#L19
[api-zh-s77]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/electrostatics.py#L49
[api-zh-s78]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/analysis/frame_criticality.py#L46
[api-zh-s20]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/geometrically_exact.py#L75
[api-zh-s1]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/structure_graph.py#L256
[api-zh-s32]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/ml/graph_data.py#L210
[api-zh-s16]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/ml/graph_data.py#L118
[api-zh-s24]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/joule_heating.py#L384
[api-zh-s25]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/integrations/lammps_backend.py#L141
[api-zh-s26]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/integrations/lammps_backend.py#L705
[api-zh-s35]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/ml/physical_surrogate.py#L4
[api-zh-s48]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/structure_graph.py#L1308
[api-zh-s40]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/manufacturing.py#L20
[api-zh-s10]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/material.py#L16
[api-zh-s49]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/structure_graph.py#L1043
[api-zh-s4]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/standard_lattice.py#L99
[api-zh-s30]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/analysis/geometry_paths.py#L87
[api-zh-s2]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/pattern.py#L1888
[api-zh-s3]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/pattern.py#L2331
[api-zh-s80]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/_periodic_pore_raster.py#L14
[api-zh-s21]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/_periodic_frame.py#L164
[api-zh-s81]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/_periodic_ge_response.py#L64
[api-zh-s83]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/linear_transport.py#L429
[api-zh-s79]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/voxel_pore.py#L268
[api-zh-s34]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/ml/physical_dataset.py#L208
[api-zh-s14]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/nodal_controls.py#L28
[api-zh-s31]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/analysis/tensile_recruitment.py#L184
[api-zh-s22]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/reduced_beam.py#L195
[api-zh-s5]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/pattern.py#L1102
[api-zh-s36]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/ml/physical_learning.py#L109
[api-zh-s43]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/manufacturing_bridge.py#L154
[api-zh-s47]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/structure_graph.py#L1294
[api-zh-s50]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/easy.py#L66
[api-zh-s15]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/accelerated.py#L630
[api-zh-s17]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/easy.py#L123
[api-zh-s28]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/analysis/snapshot_features.py#L763
[api-zh-s18]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/accelerated.py#L1266
[api-zh-s54]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/io/tet4_meshio.py#L40
[api-zh-s58]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_dc.py#L84
[api-zh-s75]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_resistance_attribution.py#L67
[api-zh-s76]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_resistance_attribution.py#L197
[api-zh-s82]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_hyperelastic.py#L45
[api-zh-s66]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_modal.py#L71
[api-zh-s62]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_open_stokes.py#L452
[api-zh-s64]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_open_stokes.py#L382
[api-zh-s65]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_open_stokes.py#L417
[api-zh-s63]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_pore.py#L175
[api-zh-s60]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_pore_interface.py#L212
[api-zh-s56]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4.py#L937
[api-zh-s57]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4.py#L1120
[api-zh-s61]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_pore_interface.py#L140
[api-zh-s55]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_loads.py#L109
[api-zh-s59]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_dc.py#L228
[api-zh-s6]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/tiling.py#L253
[api-zh-s29]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/analysis/topology_metrics.py#L36
[api-zh-s45]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/manufacturing_trails.py#L149
[api-zh-s23]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/linear_transport.py#L163
[api-zh-s11]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/viscoelastic.py#L21
[api-zh-s73]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/io/meshio_adapter.py#L404
[api-zh-s74]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/io/meshio_adapter.py#L414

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

> n_pts_per_side 生成图节点；n_internal 保存边内点。自定义 points 使用 fit_to_box=True 时，要求 n_pts_per_side=0，point_displacements 为 None、空列表、空元组或形状为 (0, 2) 的空数组。若需添加中间节点或位移，请先显式缩放源点，再使用 fit_to_box=False。

<details>
<summary>文档中的数据传递 · 3</summary>

- → [`StructureGraph`](#user-content-api-zh-graph) — 生成二维图
- ← [`register_unit`](#user-content-api-zh-register_unit)
- ← [`Material`](#user-content-api-zh-material)

</details>

[源码][api-zh-s2] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-2]

</details>

<a name="api-zh-pattern_3d"></a>

<details>
<summary><code>pattern_3d</code> — 三维结构生成</summary>

构建并平铺已注册的三维基元。

- **命名空间:** `fibernet.pattern_3d`
- **输入:** 三维基元、尺寸、网格数、半径、材料和随机种子。
- **输出:** 三维 StructureGraph。

> HCP、TPMS 平铺后的连接修复有单独记录，不代表力学稳定性已验证。

<details>
<summary>文档中的数据传递 · 2</summary>

- → [`StructureGraph`](#user-content-api-zh-graph) — 生成三维图
- ← [`Material`](#user-content-api-zh-material)

</details>

[源码][api-zh-s3] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-2]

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

- → [`StructureGraph`](#user-content-api-zh-graph) — 生成版本化几何

</details>

[源码][api-zh-s4] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-3]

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

- → [`pattern_2d`](#user-content-api-zh-pattern_2d) — 注册基元工厂

</details>

[源码][api-zh-s5] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-4]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`StructureGraph`](#user-content-api-zh-graph) — 传入焊接后的图，保留独立的物理平行边。

</details>

[源码][api-zh-s6] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-5]

</details>

<a name="api-zh-custom_cells"></a>

<details>
<summary><code>CustomCellRegistry</code> — 可复用基元记录</summary>

读写现有的“名称—基元”JSON 格式。

- **命名空间:** `fibernet.gen.custom_cells.CustomCellRegistry`
- **输入:** 注册文件路径和有效 CustomCell 记录。
- **输出:** 命名基元；通过 CustomCell.to_graph() 生成几何。

> 保存的基元名称不会自动变成包根目录的 API。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/custom_cells.py#L90) · [公共导出][api-zh-export-6] · [文档][api-zh-doc-7]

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
<summary>文档中的数据传递 · 37</summary>

- ← [`pattern_2d`](#user-content-api-zh-pattern_2d)
- ← [`pattern_3d`](#user-content-api-zh-pattern_3d)
- ← [`octet_fcc_v1`](#user-content-api-zh-octet)
- → [`tile_2d`](#user-content-api-zh-tile) — 基元图输入
- ← [`tile_2d`](#user-content-api-zh-tile)
- → [`prepare_nodal_controls`](#user-content-api-zh-controls) — 绑定支座与载荷 ID
- → [`simulate`](#user-content-api-zh-simulate) — 几何输入；spring/taichi 默认采用 reject_internal_points；显式 endpoint_chord 只计算端点弦
- → [`ReducedBeamSolver`](#user-content-api-zh-reduced) — 同一 XY 平面；拒绝非空 internal_points；调用方需先准备实际图节点与直边
- → [`solve_linear_transport`](#user-content-api-zh-transport) — 几何与稳定 ID
- → [`prepare_harmonic_beads`](#user-content-api-zh-lammps_prepare) — 直边三维几何
- → [`GraphFeatureExtractor`](#user-content-api-zh-features94) — 传入符合条件且无物理平行边的图；旧版特征模式会拒绝物理平行边。
- → [`SnapshotFeatureExtractor`](#user-content-api-zh-snapshot) — extract_graph(graph)
- → [`analyze_topology`](#user-content-api-zh-topology) — 物理拓扑
- → [`analyze_geometry_paths`](#user-content-api-zh-paths) — 已保存的 XYZ 几何
- → [`graph_batch`](#user-content-api-zh-graph_batch) — 创建主结构图快照
- → [`manufacturing_from_graph`](#user-content-api-zh-route_from_graph) — 连通全偶度图
- → [`manufacturing_trails_from_graph`](#user-content-api-zh-trails_from_graph) — 允许奇度节点的连通图
- → [`StructureGraph.save_json`](#user-content-api-zh-save_graph) — 原生图序列化
- ← [`StructureGraph.load_json`](#user-content-api-zh-load_graph)
- → [`StructureGraph.to_networkx_lossless`](#user-content-api-zh-networkx) — 携带原生记录的 MultiGraph 视图
- → [`show`](#user-content-api-zh-show) — 图声明的维度
- → [`render_deformation`](#user-content-api-zh-deformation) — 原图与调用方提供的变形图
- → [`StructureGraph.with_edge_materials`](#user-content-api-zh-edge_materials) — 在共享结构图上按 ID 选物理边
- → [`prepare_deformed_transport_3d`](#user-content-api-zh-deformed_transport_3d) — 三维直杆参考几何，明确长度单位
- → [`simulate_fiber_sphere_adhesion`](#user-content-api-zh-fiber_sphere_adhesion) — 传入符合条件的直纤维图，并显式指定质量和接触参数。
- → [`split_straight_spans`](#user-content-api-zh-fiber_strand_split) — 按稳定物理边 ID 选择内部断点。
- → [`InterlayerFiberContact`](#user-content-api-zh-fiber_interlayer_init) — 将图分成两组不共用节点的边。
- → [`write_vtu_bundle`](#user-content-api-zh-vtu_line_fields) — 传入不含边内部点的图，指定长度单位及新目录。
- → [`write_polyline_vtu_bundle`](#user-content-api-zh-vtu_polyline_geometry) — 传入保留原顺序采样点的图，并保留各段与源边的对应关系。
- → [`FractureSolver.run`](#user-content-api-zh-beam_fracture) — 用稳定 ID 指定焊接直梁、夹持节点和初始缺口
- → [`Fixed-charge loads`](#user-content-api-zh-fixed_charge_loads) — 传入三维图的直边
- → [`solve_geometrically_exact_frame_3d`](#user-content-api-zh-geometrically_exact_frame) — 稳定几何与支座 ID。
- → [`homogenize_periodic_frame`](#user-content-api-zh-periodic_frame) — 指定晶胞与周期平移。
- → [`analyze_frame_pair_compliance`](#user-content-api-zh-frame_pair_compliance) — 使用直三维杆与稳定图ID；另给夹持和工况。
- → [`rasterize_periodic_fiber_pore`](#user-content-api-zh-periodic_fiber_pore_raster) — 使用主晶胞坐标及明确周期像。
- → [`solve_periodic_frame_response`](#user-content-api-zh-periodic_ge_frame_response) — 传稳定图ID、晶胞和明确边周期像；选择F。
- → [`solve_periodic_linear_transport`](#user-content-api-zh-periodic_linear_transport) — 周期拓扑及稳定边 ID

</details>

[源码][api-zh-s1] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-3]

</details>

<a name="api-zh-snode"></a>

<details>
<summary><code>SNode</code> — 节点与几何边界</summary>

保存节点坐标、稳定 ID、边界面标记和元数据。

- **命名空间:** `fibernet.SNode`
- **输入:** 坐标、node_id、六个边界面标记和元数据。
- **输出:** StructureGraph 中的节点记录。

> 边界标记描述几何面，不是力学支座约束。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/structure_graph.py#L193) · [公共导出][api-zh-export-1] · [文档][api-zh-doc-8]

</details>

<a name="api-zh-sedge"></a>

<details>
<summary><code>SEdge</code> — 物理边</summary>

保存端点、稳定边 ID、半径、材料和边内几何。

- **命名空间:** `fibernet.SEdge`
- **输入:** 端点 ID、半径、Material、internal_points 与 segments。
- **输出:** 物理边记录；平行边可以保留独立身份。

> 保存曲线内点不代表所有求解器都支持曲梁。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/structure_graph.py#L220) · [公共导出][api-zh-export-1] · [文档][api-zh-doc-3]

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

- → [`pattern_2d`](#user-content-api-zh-pattern_2d) — 显式材料参数
- → [`pattern_3d`](#user-content-api-zh-pattern_3d) — 显式材料参数
- → [`StructureGraph.with_edge_materials`](#user-content-api-zh-edge_materials) — 传入 Material 或覆盖指定属性

</details>

[源码][api-zh-s10] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-3]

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
<summary>文档中的数据传递 · 1</summary>

- → [`BeamFrameFEM`](#user-content-api-zh-fem) — history(material=...)

</details>

[源码][api-zh-s11] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-9]

</details>

<a name="api-zh-units"></a>

<details>
<summary><code>convert_length</code> — 显式单位换算</summary>

按指定的源单位与目标单位换算长度。

- **命名空间:** `fibernet.units.convert_length`
- **输入:** 数值、from_unit 和 to_unit。
- **输出:** 换算后的长度数值。

> 不会自动缩放图、材料、结果或求解器输入。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/units.py#L40) · [公共导出][api-zh-export-10] · [文档][api-zh-doc-3]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`PreparedNodalControls`](#user-content-api-zh-prepared_controls) — 返回已准备的控制

</details>

[源码][api-zh-s13] · [公共导出][api-zh-export-11] · [文档][api-zh-doc-8]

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

- ← [`prepare_nodal_controls`](#user-content-api-zh-controls)
- → [`TaichiEngine`](#user-content-api-zh-taichi) — taichi_kwargs(graph)
- → [`BeamFrameFEM`](#user-content-api-zh-fem) — 通过 fem_kwargs(graph) 传入原始求解

</details>

[源码][api-zh-s14] · [公共导出][api-zh-export-11] · [文档][api-zh-doc-8]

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

- ← [`simulate`](#user-content-api-zh-simulate)
- ← [`TaichiEngine`](#user-content-api-zh-taichi)
- ← [`BeamFrameFEM`](#user-content-api-zh-fem)
- → [`prepare_deformed_transport_3d`](#user-content-api-zh-deformed_transport_3d) — 将完整 xyz 位移转换为米，并显式按参考图节点 ID 建立映射

</details>

[源码][api-zh-s15] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-3]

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

- ← [`graph_batch`](#user-content-api-zh-graph_batch)
- ← [`manufacturing_from_graph`](#user-content-api-zh-route_from_graph)
- ← [`manufacturing_trails_from_graph`](#user-content-api-zh-trails_from_graph)

</details>

[源码][api-zh-s16] · [公共导出][api-zh-export-12] · [文档][api-zh-doc-13]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- ← [`Material`](#user-content-api-zh-material)
- → [`BeamFrameFEM`](#user-content-api-zh-fem) — 把修改后的图传入 stretch_test(..., nonlinear=False, material_mode='graph', length_unit='m')

</details>

[源码][api-zh-s52] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-3]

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

- → [`solve_static_tet4`](#user-content-api-zh-tet4_static) — 已校验的参考实体及其弹性材料定义
- → [`solve_dc_tet4`](#user-content-api-zh-tet4_dc) — 已校验的实体网格，按材料 ID 提供独立电导率表
- → [`solve_terminal_dc_tet4`](#user-content-api-zh-tet4_terminal_dc) — 传入单个连通实体网格，另行指定各电极组的稳定节点 ID 和净电流。
- → [`prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall) — 分别传入参考实体和孔隙网格，确保单位一致、界面共形
- → [`solve_x_periodic_stokes`](#user-content-api-zh-tet4_periodic_stokes) — 传入 X 向两端周期匹配的流体网格，而非固体纤维网格。
- → [`solve_open_pressure_stokes`](#user-content-api-zh-tet4_open_single) — 传入一套符合条件的固定孔隙网格和一组压降、黏度参数
- → [`sweep_open_pressure_stokes`](#user-content-api-zh-tet4_open_sweep) — 传入一套符合条件的固定孔隙网格及驱动参数
- → [`solve_modal_tet4`](#user-content-api-zh-tet4_modal) — 在弹性网格之外，按节点 ID 指定约束、按材料 ID 指定密度
- → [`nodal_forces_from_traction`](#user-content-api-zh-tet4_surface_traction) — 在参考实体上按稳定节点 ID 选取外表面三角形
- → [`solve_static_tet4_load_cases`](#user-content-api-zh-tet4_static_load_cases) — 使用同一实体，保持几何、弹性材料和约束方向不变
- → [`compare_tet4_resistance`](#user-content-api-zh-tet4_dc_attribution) — 传入未变形参考网格，并明确指定参考和改变后的电导率表
- → [`solve_hyperelastic_tet4`](#user-content-api-zh-tet4_hyperelastic) — 用稳定ID和各向同性材料；传入载荷、支撑及可选Jm标签。

</details>

[源码][api-zh-s54] · [公共导出][api-zh-export-14] · [文档][api-zh-doc-15]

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

- → [`simulate_fiber_sphere_adhesion`](#user-content-api-zh-fiber_sphere_adhesion) — 为指定交点或预设断裂位置传入各自的材料律。

</details>

[源码][api-zh-s70] · [公共导出][api-zh-export-16] · [文档][api-zh-doc-17]

</details>

</details>

<details>
<summary><strong>物理模拟</strong> · 36 个接口</summary>

<a name="api-zh-simulate"></a>

<details>
<summary><code>simulate</code> — 选择明确的模拟路径</summary>

分派受支持的后端、加载方式与材料控制组合。

- **命名空间:** `fibernet.simulate`
- **输入:** StructureGraph、明确的 backend/mode 及对应控制参数。
- **输出:** 按路径返回 SimResult 或 ViscoelasticResult。

> stretch_ratio=1.01 表示 1% 伸长；省略时仍为 2.0。spring/taichi 默认采用 geometry_policy='reject_internal_points'；显式选择 'endpoint_chord' 会在力学计算中忽略边内部点，并不提供曲纤维力学。各后端不能任意互换。

<details>
<summary>文档中的数据传递 · 4</summary>

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`TaichiEngine`](#user-content-api-zh-taichi) — spring/taichi 路径
- → [`BeamFrameFEM`](#user-content-api-zh-fem) — fem 路径
- → [`SimResult`](#user-content-api-zh-sim_result) — 受支持的力学结果

</details>

[源码][api-zh-s17] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-3]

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

- ← [`PreparedNodalControls`](#user-content-api-zh-prepared_controls)
- ← [`simulate`](#user-content-api-zh-simulate)
- → [`SimResult`](#user-content-api-zh-sim_result) — 弹簧结果

</details>

[源码][api-zh-s18] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-18]

</details>

<a name="api-zh-fem"></a>

<details>
<summary><code>BeamFrameFEM</code> — 梁框架力学</summary>

提供梁框架原始求解与明确的二维黏弹性历史路径。

- **命名空间:** `fibernet.sim.fem.BeamFrameFEM`
- **输入:** E/nu 或历史材料、几何、自由度约束与载荷。
- **输出:** 原始框架结果、SimResult 转换结果或 ViscoelasticResult。

> 三维拉伸只支持线性。拉伸可用稳定节点 ID 指定夹具；底层求解用行索引。含内部点的边会被拒绝；需用中间图节点将曲线纤维表示为分段直杆。

<details>
<summary>文档中的数据传递 · 6</summary>

- ← [`PreparedNodalControls`](#user-content-api-zh-prepared_controls)
- ← [`simulate`](#user-content-api-zh-simulate)
- → [`SimResult`](#user-content-api-zh-sim_result) — 通过 to_sim_result(...) 转换
- ← [`LinearViscoelasticMaterial`](#user-content-api-zh-visco_material)
- ← [`StructureGraph.with_edge_materials`](#user-content-api-zh-edge_materials)
- ← [`Fixed-charge loads`](#user-content-api-zh-fixed_charge_loads)

</details>

[源码][api-zh-s19] · [公共导出][api-zh-export-19] · [文档][api-zh-doc-20]

</details>

<a name="api-zh-geometrically_exact_frame"></a>

<details>
<summary><code>solve_geometrically_exact_frame_3d</code> — 大转动焊接梁框架</summary>

大转动静力平衡，可选光滑曲梁。

- **命名空间:** `fibernet.sim.geometrically_exact.solve_geometrically_exact_frame_3d`
- **输入:** 三维图、SI 载荷、按 ID 约束、各向同性材料。
- **输出:** 位移、反力、能量、边弧长、相对节点转动及绝对梁站方向矩阵。

> 可选 Exudyn。全焊接圆形弹性梁，不含稳定性或接触求解。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`solve_linear_transport`](#user-content-api-zh-transport) — 用弧长、截面积和电导率计算边电导。

</details>

[源码][api-zh-s20] · [公共导出][api-zh-export-21] · [文档][api-zh-doc-22]

</details>

<a name="api-zh-periodic_frame"></a>

<details>
<summary><code>homogenize_periodic_frame</code> — 周期焊接梁均匀化</summary>

小应变弹性及可选均匀温升响应。

- **命名空间:** `fibernet.sim.homogenization.homogenize_periodic_frame`
- **输入:** 三维图、晶胞、周期平移、弹性材料及可选轴向热膨胀。
- **输出:** 等效刚度、运动学秩、能量一致性及适用时的规范化微观场。

> 线性焊接梁；RVE 统计收敛需另验。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`solve_static_tet4`](#user-content-api-zh-tet4_static) — 数值可分辨、正定的三维刚度经 Material 按工程 Voigt 顺序传参；另行划分网格。

</details>

[源码][api-zh-s21] · [公共导出][api-zh-export-23] · [文档][api-zh-doc-24]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`analyze_tensile_recruitment`](#user-content-api-zh-recruitment) — 提取对齐的应变、边与夹持数组
- → [`PlanarPhysicalDataset`](#user-content-api-zh-physical_dataset) — 所配置的物理标签
- ← [`CurveInverseDesigner`](#user-content-api-zh-curve_inverse)

</details>

[源码][api-zh-s22] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-25]

</details>

<a name="api-zh-transport"></a>

<details>
<summary><code>solve_linear_transport</code> — 电传输</summary>

用显式边电导与电压边界求解电阻网络。

- **命名空间:** `fibernet.solve_linear_transport`
- **输入:** 图、按边 ID 给出的 conductance_S、节点电压、length_unit。
- **输出:** 含 ID 对齐电压、电流和功率的 LinearTransportResult。

> 输入是 S 单位的边电导，不从 S/m 电导率推断；浮置分量会被拒绝。

<details>
<summary>文档中的数据传递 · 6</summary>

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`run_joule_heating`](#user-content-api-zh-joule) — 以电结果构造热源
- ← [`prepare_deformed_transport_3d`](#user-content-api-zh-deformed_transport_3d)
- → [`write_vtu_bundle`](#user-content-api-zh-vtu_line_fields) — 在同一张图上按稳定 ID 对应电势和有符号电流，提供完整的节点及单元映射。
- ← [`FractureSolver.run`](#user-content-api-zh-beam_fracture)
- ← [`solve_geometrically_exact_frame_3d`](#user-content-api-zh-geometrically_exact_frame)

</details>

[源码][api-zh-s23] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-26]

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

- ← [`solve_linear_transport`](#user-content-api-zh-transport)

</details>

[源码][api-zh-s24] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-26]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`LAMMPSTask`](#user-content-api-zh-lammps_task) — PreparedRun

</details>

[源码][api-zh-s25] · [公共导出][api-zh-export-27] · [文档][api-zh-doc-28]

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

- ← [`prepare_harmonic_beads`](#user-content-api-zh-lammps_prepare)

</details>

[源码][api-zh-s26] · [公共导出][api-zh-export-27] · [文档][api-zh-doc-28]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- ← [`SimResult`](#user-content-api-zh-sim_result)
- → [`solve_linear_transport`](#user-content-api-zh-transport) — 传入变形图和更新的边电导（S），另行指定电极电压

</details>

[源码][api-zh-s53] · [公共导出][api-zh-export-29] · [文档][api-zh-doc-30]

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

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- → [`solve_static_tet4`](#user-content-api-zh-tet4_static) — 在同一网格上将节点力（N）传入 forces_by_id，另行指定约束
- → [`PoreWallMotion.solve_static_and_deform`](#user-content-api-zh-tet4_static_pore) — 使用同一实体参考网格，将转换后的节点力（N）传入 forces_by_id
- → [`solve_static_tet4_load_cases`](#user-content-api-zh-tet4_static_load_cases) — 把每组参考面牵引转换成节点力映射，再按工况顺序放入 force_cases 列表或元组

</details>

[源码][api-zh-s55] · [公共导出][api-zh-export-31] · [文档][api-zh-doc-32]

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
<summary>文档中的数据传递 · 8</summary>

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- → [`solve_terminal_dc_tet4`](#user-content-api-zh-tet4_terminal_dc) — 按参考节点 ID 对齐位移并将米换为网格单位；检查单元取向，保留电极组 ID，令净电流总和为零。
- → [`solve_dc_tet4`](#user-content-api-zh-tet4_dc) — 按参考节点 ID 对齐位移，将米换为网格单位，检查单元取向后再求解变形实体直流
- ← [`nodal_forces_from_traction`](#user-content-api-zh-tet4_surface_traction)
- → [`compare_tet4_resistance`](#user-content-api-zh-tet4_dc_attribution) — 传入同一参考实体的 displacement_m 和对应 node_ids，另行指定固定电极电压
- → [`tet4_geometric_resistance_sensitivity`](#user-content-api-zh-tet4_dc_initial_geometry) — 使用同一参考网格及节点 ID，将静力位移（m）作为求导方向。
- ← [`homogenize_periodic_frame`](#user-content-api-zh-periodic_frame)
- ← [`prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall)

</details>

[源码][api-zh-s56] · [公共导出][api-zh-export-33] · [文档][api-zh-doc-34]

</details>

<a name="api-zh-tet4_static_load_cases"></a>

<details>
<summary><code>solve_static_tet4_load_cases</code> — 同一实体的多组载荷</summary>

在同一个弹性系统上依次求解一到八组力载荷。

- **命名空间:** `fibernet.sim.tet4.solve_static_tet4_load_cases`
- **输入:** 同一网格与固定支撑；载荷工况或共用约束掩膜的对应规定位移工况。
- **输出:** 按工况顺序返回 Tet4StaticResult，可逐组返回单元应变和应力。

> 带状规定位移批处理；纯力上限不变。保留逐工况物理残差检查。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- ← [`nodal_forces_from_traction`](#user-content-api-zh-tet4_surface_traction)

</details>

[源码][api-zh-s57] · [公共导出][api-zh-export-33] · [文档][api-zh-doc-34]

</details>

<a name="api-zh-tet4_dc"></a>

<details>
<summary><code>solve_dc_tet4</code> — 三维实体直流导电</summary>

在外表面绝缘的实体网格上求解固定电压直流导电。

- **命名空间:** `fibernet.sim.tet4_dc.solve_dc_tet4`
- **输入:** Tet4Bundle、按材料 ID 指定电导率（S/m）、按节点 ID 指定电极电压（V）。
- **输出:** Tet4DCResult，含恢复得到的电流和功率。

> 不同于 S 单位的边电导；弹性材料参数不会自动转换为电导率。

<details>
<summary>文档中的数据传递 · 4</summary>

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- ← [`solve_terminal_dc_tet4`](#user-content-api-zh-tet4_terminal_dc)
- ← [`solve_static_tet4`](#user-content-api-zh-tet4_static)
- ← [`solve_modal_tet4`](#user-content-api-zh-tet4_modal)

</details>

[源码][api-zh-s58] · [公共导出][api-zh-export-35] · [文档][api-zh-doc-36]

</details>

<a name="api-zh-tet4_terminal_dc"></a>

<details>
<summary><code>solve_terminal_dc_tet4</code> — 三维实体恒流测压</summary>

由净电流求单个连通实体的端口电压；固定网格、电导率和电极的 1–8 组工况用 solve_terminal_dc_tet4_cases。

- **命名空间:** `fibernet.sim.tet4_dc.solve_terminal_dc_tet4`
- **输入:** Tet4Bundle；材料电导率（S/m）；2–8 个互不重叠的等势节点组；总和为零的净电流（A），流入实体为正。
- **输出:** Tet4TerminalDCResult：按输入顺序返回端口电压（V）、最大电流残差与总焦耳功率。

> 净电流为零的端口浮置，末组为电压参考。默认 CG；带状求解需显式选择且受容量限制。不返回空间场。

<details>
<summary>文档中的数据传递 · 3</summary>

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- ← [`solve_static_tet4`](#user-content-api-zh-tet4_static)
- → [`solve_dc_tet4`](#user-content-api-zh-tet4_dc) — 保留网格和电导率；将端电压施加到对应电极的每个节点，包括感测电极。

</details>

[源码][api-zh-s59] · [公共导出][api-zh-export-35] · [文档][api-zh-doc-37]

</details>

<a name="api-zh-tet4_pore_wall"></a>

<details>
<summary><code>prepare_conforming_pore_wall</code> — 共形实体–孔隙界面</summary>

匹配闭合的实体–孔隙界面，准备可复用的孔隙网格运动。

- **命名空间:** `fibernet.sim.tet4_pore_interface.prepare_conforming_pore_wall`
- **输入:** 参考实体、孔隙的 Tet4Bundle，网格长度单位一致且界面几何吻合。
- **输出:** 共形壁面；由SI实体位移变形孔隙，或将P2/P1 Stokes离散弱壁载荷传给实体稳定ID。

> 外边界固定及当前孔隙几何合格；传递弱反力，不是点态Cauchy牵引或耦合时间求解器。

<details>
<summary>文档中的数据传递 · 5</summary>

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- → [`PoreWallMotion.solve_static_and_deform`](#user-content-api-zh-tet4_static_pore) — 在已准备的 PoreWallMotion 上用同一参考实体求解
- ← [`solve_open_pressure_stokes`](#user-content-api-zh-tet4_open_single)
- → [`solve_static_tet4`](#user-content-api-zh-tet4_static) — 使用返回的离散流体载荷（N）及参考实体支撑条件。
- ← [`solve_hyperelastic_tet4`](#user-content-api-zh-tet4_hyperelastic)

</details>

[源码][api-zh-s60] · [公共导出][api-zh-export-38] · [文档][api-zh-doc-39]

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

- ← [`prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall)
- → [`solve_matched_open_pressure_stokes`](#user-content-api-zh-tet4_open_matched) — 传入返回的变形孔隙与原参考孔隙，另行指定压降和黏度
- ← [`nodal_forces_from_traction`](#user-content-api-zh-tet4_surface_traction)

</details>

[源码][api-zh-s61] · [公共导出][api-zh-export-38] · [文档][api-zh-doc-39]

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

- ← [`PoreWallMotion.solve_static_and_deform`](#user-content-api-zh-tet4_static_pore)

</details>

[源码][api-zh-s62] · [公共导出][api-zh-export-40] · [文档][api-zh-doc-39]

</details>

<a name="api-zh-tet4_periodic_stokes"></a>

<details>
<summary><code>solve_x_periodic_stokes</code> — X 向周期 Stokes 流动</summary>

求解连通孔隙中的 X 向周期稳态 Stokes 流动，侧壁无滑移。

- **命名空间:** `fibernet.sim.tet4_pore.solve_x_periodic_stokes`
- **输入:** 两端三角网格须能平移匹配；传入孔隙 Tet4Bundle、驱动 −dp/dx（Pa/m）和黏度（Pa·s）。
- **输出:** PeriodicStokesResult，含轴向与端面流量（m³/s，统一按 +X 计符号）、耗散功率（W）及守恒诊断。

> 需可选 pore-flow 依赖。以体力施加 −dp/dx，不是开口端面压力。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)

</details>

[源码][api-zh-s63] · [公共导出][api-zh-export-41] · [文档][api-zh-doc-42]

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
<summary>文档中的数据传递 · 2</summary>

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- → [`prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall) — 将当前共形孔隙P2/P1解及黏度传入weak_open_stokes_wall_forces。

</details>

[源码][api-zh-s64] · [公共导出][api-zh-export-40] · [文档][api-zh-doc-39]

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

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)

</details>

[源码][api-zh-s65] · [公共导出][api-zh-export-40] · [文档][api-zh-doc-39]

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

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- → [`solve_dc_tet4`](#user-content-api-zh-tet4_dc) — 选定振型幅值，按稳定节点 ID 对齐位移，把米换为网格单位并检查单元取向；保持电极 ID 和电导率不变。
- → [`tet4_geometric_resistance_sensitivity`](#user-content-api-zh-tet4_dc_initial_geometry) — 给振型方向指定以米为单位的实际幅值；对齐节点行，保持电导率和电极不变。

</details>

[源码][api-zh-s66] · [公共导出][api-zh-export-43] · [文档][api-zh-doc-44]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`solve_linear_transport`](#user-content-api-zh-transport) — 按原始边 ID 排序对齐有效边掩码，将断边电导置零，保持参考几何和电极不变

</details>

[源码][api-zh-s67] · [公共导出][api-zh-export-45] · [文档][api-zh-doc-46]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- ← [`split_straight_spans`](#user-content-api-zh-fiber_strand_split)
- ← [`BilinearPointJunction`](#user-content-api-zh-fiber_cohesive_junction)

</details>

[源码][api-zh-s68] · [公共导出][api-zh-export-16] · [文档][api-zh-doc-17]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`simulate_fiber_sphere_adhesion`](#user-content-api-zh-fiber_sphere_adhesion) — 转移边属性并重算节点质量后，传入拆分后的图与接缝节点。

</details>

[源码][api-zh-s69] · [公共导出][api-zh-export-47] · [文档][api-zh-doc-17]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`InterlayerFiberContact.evaluate`](#user-content-api-zh-fiber_interlayer_eval) — 用已准备的接触评估器调用 evaluate。

</details>

[源码][api-zh-s71] · [公共导出][api-zh-export-48] · [文档][api-zh-doc-49]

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

- ← [`InterlayerFiberContact`](#user-content-api-zh-fiber_interlayer_init)

</details>

[源码][api-zh-s72] · [公共导出][api-zh-export-48] · [文档][api-zh-doc-49]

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

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- ← [`solve_static_tet4`](#user-content-api-zh-tet4_static)

</details>

[源码][api-zh-s75] · [公共导出][api-zh-export-50] · [文档][api-zh-doc-36]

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

- ← [`solve_static_tet4`](#user-content-api-zh-tet4_static)
- ← [`solve_modal_tet4`](#user-content-api-zh-tet4_modal)

</details>

[源码][api-zh-s76] · [公共导出][api-zh-export-50] · [文档][api-zh-doc-36]

</details>

<a name="api-zh-fixed_charge_loads"></a>

<details>
<summary><code>Fixed-charge loads</code> — 固定电荷静电载荷</summary>

计算三维固定电荷的静电载荷。

- **命名空间:** `fibernet.sim.electrostatics.evaluate_electrostatic_loads`
- **输入:** 直边 StructureGraph、边总电荷、母纤维 ID 和集电板边界。
- **输出:** 按稳定 ID 对齐的节点力、集电板反力及相互作用能。

> 仅固定电荷快照，不求解电荷迁移、接触或沉积。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`BeamFrameFEM`](#user-content-api-zh-fem) — 按节点 ID 准备节点力，再调用三维梁求解

</details>

[源码][api-zh-s77] · [公共导出][api-zh-export-51] · [文档][api-zh-doc-52]

</details>

<a name="api-zh-periodic_voxel_permeability"></a>

<details>
<summary><code>solve_periodic_voxel_permeability</code> — 三轴周期体素流</summary>

求固定周期孔隙的整胞渗透率张量。

- **命名空间:** `fibernet.sim.voxel_pore.solve_periodic_voxel_permeability`
- **输入:** 流体布尔体素、正交晶胞长度及明确单位。
- **输出:** 渗透率张量（平方米）、分量诊断及可选交错网格面迁移率（平方米）。

> 阶梯壁面；须另验几何分辨率；无流固反馈。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`rasterize_periodic_fiber_pore`](#user-content-api-zh-periodic_fiber_pore_raster)

</details>

[源码][api-zh-s79] · [公共导出][api-zh-export-53] · [文档][api-zh-doc-54]

</details>

<a name="api-zh-periodic_fiber_pore_raster"></a>

<details>
<summary><code>rasterize_periodic_fiber_pore</code> — 周期纤维孔隙掩膜</summary>

对明确周期像的直线圆截面纤维胶囊取补集并栅格化。

- **命名空间:** `fibernet.sim.voxel_pore.rasterize_periodic_fiber_pore`
- **输入:** 三维图、正交周期、明确周期像、单位及分辨率。
- **输出:** 不可变流体布尔掩膜。

> 中心采样，不是贴体孔壁或精确孔体积。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`solve_periodic_voxel_permeability`](#user-content-api-zh-periodic_voxel_permeability) — 传入流体掩膜及相同周期和单位。

</details>

[源码][api-zh-s80] · [公共导出][api-zh-export-53] · [文档][api-zh-doc-54]

</details>

<a name="api-zh-periodic_ge_frame_response"></a>

<details>
<summary><code>solve_periodic_frame_response</code> — 周期梁有限变形响应</summary>

给定有限变形梯度，求周期焊接弹性梁的平衡。

- **命名空间:** `fibernet.sim.homogenization.solve_periodic_frame_response`
- **输入:** 三维图、右手晶胞、明确周期像、F、单位、弹性材料及载荷步。
- **输出:** 第一Piola应力（Pa）、能量（J）、提升原生位姿及可选已分辨9×9有限F切线（Pa）。

> 可选Exudyn及切线CPU JAX；近单位直参考焊接绕行秩≥2的连通分量；负或未分辨微模态拒绝切线。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`solve_periodic_linear_transport`](#user-content-api-zh-periodic_linear_transport) — 传入变形晶胞及独立根据弧长计算的边电导。

</details>

[源码][api-zh-s81] · [公共导出][api-zh-export-23] · [文档][api-zh-doc-55]

</details>

<a name="api-zh-tet4_hyperelastic"></a>

<details>
<summary><code>solve_hyperelastic_tet4</code> — 可压缩超弹性四面体</summary>

比例节点加载的Neo-Hookean或Gent有限应变静态响应。

- **命名空间:** `fibernet.sim.tet4_hyperelastic.solve_hyperelastic_tet4`
- **输入:** Tet4Bundle、稳定ID支撑、SI节点力/位移、各向同性材料及可选材料ID Gent Jm。
- **输出:** 节点位移、反力、能量、单元Jacobian及第一Piola应力、接受/拒绝步诊断。

> 可选NGSolve，有界可压缩P1模型；不适用于近不可压、接触或分支稳定性判断。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`Tet4Bundle`](#user-content-api-zh-tet4_bundle)
- → [`prepare_conforming_pore_wall`](#user-content-api-zh-tet4_pore_wall) — 调用方可传入匹配实体稳定ID的SI位移，在孔隙几何包络内更新形状。

</details>

[源码][api-zh-s82] · [公共导出][api-zh-export-56] · [文档][api-zh-doc-57]

</details>

<a name="api-zh-periodic_linear_transport"></a>

<details>
<summary><code>solve_periodic_linear_transport</code> — 周期电传输</summary>

求解周期晶格电压差下的电阻网络电流。

- **命名空间:** `fibernet.sim.linear_transport.solve_periodic_linear_transport`
- **输入:** 三维图、晶胞、整数边周期像、S 单位边电导、长度单位。
- **输出:** 晶格电导（S）、空间电导率（S/m）、绕行秩与边电流响应。

> 有界稠密计算；拒绝未分辨方向。几何及材料电导由调用者管理。

<details>
<summary>文档中的数据传递 · 2</summary>

- ← [`StructureGraph`](#user-content-api-zh-graph)
- ← [`solve_periodic_frame_response`](#user-content-api-zh-periodic_ge_frame_response)

</details>

[源码][api-zh-s83] · [公共导出][api-zh-export-58] · [文档][api-zh-doc-59]

</details>

</details>

<details>
<summary><strong>结构分析</strong> · 6 个接口</summary>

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`FiberNetDataset`](#user-content-api-zh-dataset) — 将特征值与 feature_contract 元数据封装为 DatasetSample 记录

</details>

[源码][api-zh-s27] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-60]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)

</details>

[源码][api-zh-s28] · [公共导出][api-zh-export-61] · [文档][api-zh-doc-62]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)

</details>

[源码][api-zh-s29] · [公共导出][api-zh-export-61] · [文档][api-zh-doc-63]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)

</details>

[源码][api-zh-s30] · [公共导出][api-zh-export-61] · [文档][api-zh-doc-64]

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

- ← [`ReducedBeamSolver`](#user-content-api-zh-reduced)

</details>

[源码][api-zh-s31] · [公共导出][api-zh-export-61] · [文档][api-zh-doc-65]

</details>

<a name="api-zh-frame_pair_compliance"></a>

<details>
<summary><code>analyze_frame_pair_compliance</code> — 双杆移除分析</summary>

筛查固定三维焊接梁网络的双杆移除交互。

- **命名空间:** `fibernet.analysis.frame_criticality.analyze_frame_pair_compliance`
- **输入:** 三维结构图、明确单位、夹持ID、SI力与力矩。
- **输出:** SI功矩阵、已数值分辨的最高柔顺组合及未解诊断。

> 线性固定几何；不是裂纹传播或区间认证。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`StructureGraph`](#user-content-api-zh-graph)

</details>

[源码][api-zh-s78] · [公共导出][api-zh-export-66] · [文档][api-zh-doc-67]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`GraphBatch`](#user-content-api-zh-graph_batch_type) — 返回 GraphBatch

</details>

[源码][api-zh-s32] · [公共导出][api-zh-export-12] · [文档][api-zh-doc-13]

</details>

<a name="api-zh-dataset"></a>

<details>
<summary><code>FiberNetDataset</code> — 特征与标签数据集</summary>

用配套读写接口保存样本、特征选择、目标和来源信息。

- **命名空间:** `fibernet.ml.FiberNetDataset`
- **输入:** DatasetSample 记录、feature_names 与 target_names。
- **输出:** 所选矩阵、数据划分和保存的数据集文件。

> 显式可用性检查使用 feature_matrix_checked()；普通矩阵仍沿用原有行为。

<details>
<summary>文档中的数据传递 · 1</summary>

- ← [`GraphFeatureExtractor`](#user-content-api-zh-features94)

</details>

[源码][api-zh-s33] · [公共导出][api-zh-export-12] · [文档][api-zh-doc-60]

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

- → [`PhysicalRegressor`](#user-content-api-zh-regressor) — arrays()：X 与 Y
- ← [`ReducedBeamSolver`](#user-content-api-zh-reduced)

</details>

[源码][api-zh-s34] · [公共导出][api-zh-export-12] · [文档][api-zh-doc-68]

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

- → [`PhysicalRegressor`](#user-content-api-zh-regressor) — 将 14 维向量逐行组成 X，并提供对应的 Y 标签

</details>

[源码][api-zh-s35] · [公共导出][api-zh-export-12] · [文档][api-zh-doc-69]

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

- ← [`PlanarPhysicalDataset`](#user-content-api-zh-physical_dataset)
- ← [`light_features`](#user-content-api-zh-light_features)

</details>

[源码][api-zh-s36] · [公共导出][api-zh-export-12] · [文档][api-zh-doc-69]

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

- → [`ReducedBeamSolver`](#user-content-api-zh-reduced) — 默认候选评估器

</details>

[源码][api-zh-s37] · [公共导出][api-zh-export-12] · [文档][api-zh-doc-25]

</details>

<a name="api-zh-rl_train"></a>

<details>
<summary><code>rl.train_rl</code> — 策略训练</summary>

通过可选 SB3 包装器，在调用方管理的兼容环境中训练策略。

- **命名空间:** `fibernet.rl.train_rl`
- **输入:** 环境、算法、步数预算与可选独立 eval_env。
- **输出:** 训练后的策略模型与训练元数据。

> 物理评估器由调用方提供；此接口与 fibernet.train_rl 不同。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/rl/algorithms.py#L243) · [公共导出][api-zh-export-70] · [文档][api-zh-doc-71]

</details>

<a name="api-zh-legacy_rl"></a>

<details>
<summary><code>train_rl (legacy)</code> — 历史随机采样包装器</summary>

保留旧的随机采样入口名称，不训练策略。

- **命名空间:** `fibernet.train_rl`
- **输入:** 历史 env_config 与回合数。
- **输出:** 当前内置 E*/ν* 路径在模拟前抛出 NotImplementedError。

> 当前不可用：安装可选依赖也不能启用这条内置路径。

[源码](https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/easy.py#L1109) · [公共导出][api-zh-export-1] · [文档][api-zh-doc-71]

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

> 输入坐标的基元尺度为 10；满足路径约束不等于通过可打印性验证。

<details>
<summary>文档中的数据传递 · 2</summary>

- → [`compile_planar`](#user-content-api-zh-compile_planar) — 配置或工厂
- → [`compile_surface`](#user-content-api-zh-compile_surface) — 配置或工厂

</details>

[源码][api-zh-s40] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-72]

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

- ← [`PlanarManufacturingConfig`](#user-content-api-zh-manufacturing_config)

</details>

[源码][api-zh-s41] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-72]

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

- ← [`PlanarManufacturingConfig`](#user-content-api-zh-manufacturing_config)

</details>

[源码][api-zh-s42] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-72]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`export_mapped_route`](#user-content-api-zh-export_route) — network 与绑定快照
- → [`GraphBatch`](#user-content-api-zh-graph_batch_type) — 返回来源快照

</details>

[源码][api-zh-s43] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-73]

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

- ← [`manufacturing_from_graph`](#user-content-api-zh-route_from_graph)

</details>

[源码][api-zh-s44] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-73]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`export_mapped_trails`](#user-content-api-zh-export_trails) — trails 与绑定快照
- → [`GraphBatch`](#user-content-api-zh-graph_batch_type) — 返回来源快照

</details>

[源码][api-zh-s45] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-74]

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

- ← [`manufacturing_trails_from_graph`](#user-content-api-zh-trails_from_graph)

</details>

[源码][api-zh-s46] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-74]

</details>

</details>

<details>
<summary><strong>读写与可视化</strong> · 7 个接口</summary>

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- → [`StructureGraph.load_json`](#user-content-api-zh-load_graph) — 配套原生 JSON 文件

</details>

[源码][api-zh-s47] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-75]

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

- ← [`StructureGraph.save_json`](#user-content-api-zh-save_graph)
- → [`StructureGraph`](#user-content-api-zh-graph) — 重建的结构图

</details>

[源码][api-zh-s48] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-8]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)

</details>

[源码][api-zh-s49] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-3]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)

</details>

[源码][api-zh-s50] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-2]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)

</details>

[源码][api-zh-s51] · [公共导出][api-zh-export-1] · [文档][api-zh-doc-76]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)
- ← [`solve_linear_transport`](#user-content-api-zh-transport)

</details>

[源码][api-zh-s73] · [公共导出][api-zh-export-77] · [文档][api-zh-doc-78]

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

- ← [`StructureGraph`](#user-content-api-zh-graph)

</details>

[源码][api-zh-s74] · [公共导出][api-zh-export-77] · [文档][api-zh-doc-78]

</details>

</details>

关系链接指向本语言条目；若目标折叠，请展开对应分组。数据衔接由调用方完成。

[api-zh-export-1]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/__init__.py
[api-zh-doc-2]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/README.md
[api-zh-doc-3]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/API_LAYERS.md
[api-zh-doc-4]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/pattern.py
[api-zh-doc-5]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/tiling.py
[api-zh-export-6]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/gen/custom_cells.py
[api-zh-doc-7]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/METHODS_CUSTOM_CELL_UNIFIED.md
[api-zh-doc-8]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/STABLE_NODAL_CONTROLS.md
[api-zh-doc-9]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/DYNAMIC_AXIAL_VISCOELASTICITY.md
[api-zh-export-10]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/units.py
[api-zh-export-11]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/__init__.py
[api-zh-export-12]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/ml/__init__.py
[api-zh-doc-13]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/GRAPH_TRAINING_CONTRACT.md
[api-zh-export-14]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/io/tet4_meshio.py
[api-zh-doc-15]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/TET4_VTU_BUNDLE.md
[api-zh-export-16]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/fiber_adhesion.py
[api-zh-doc-17]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/FIBER_ADHESION.md
[api-zh-doc-18]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/TAICHI_API_DISPATCH.md
[api-zh-export-19]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/fem.py
[api-zh-doc-20]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/METHODS_BEAM_FEM_CONTRACT.md
[api-zh-export-21]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/geometrically_exact.py
[api-zh-doc-22]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/GEOMETRICALLY_EXACT_FRAME.md
[api-zh-export-23]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/homogenization.py
[api-zh-doc-24]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/PERIODIC_FRAME_HOMOGENIZATION.md
[api-zh-doc-25]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/METHODS_CURVE_INVERSE_UNIFIED.md
[api-zh-doc-26]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/ONE_WAY_JOULE_HEATING.md
[api-zh-export-27]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/integrations/lammps_backend.py
[api-zh-doc-28]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/integrations/LAMMPS_HARMONIC_CLI.md
[api-zh-export-29]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/deformed_transport.py
[api-zh-doc-30]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/DEFORMED_TRANSPORT_PREPARATION.md
[api-zh-export-31]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_loads.py
[api-zh-doc-32]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/TET4_TRACTION.md
[api-zh-export-33]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4.py
[api-zh-doc-34]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/TET4_STATIC.md
[api-zh-export-35]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_dc.py
[api-zh-doc-36]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/TET4_DC_JOULE.md
[api-zh-doc-37]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/TET4_DC_JOULE.md#calculate-four-terminal-voltage-directly-from-the-drive-current
[api-zh-export-38]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_pore_interface.py
[api-zh-doc-39]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/TET4_OPEN_STOKES.md
[api-zh-export-40]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_open_stokes.py
[api-zh-export-41]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_pore.py
[api-zh-doc-42]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/tet4_periodic_pore.rst
[api-zh-export-43]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_modal.py
[api-zh-doc-44]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/TET4_MODAL.md
[api-zh-export-45]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/fracture/__init__.py
[api-zh-doc-46]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/FRACTURE_METHODS.md
[api-zh-export-47]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/fiber_strand.py
[api-zh-export-48]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/interlayer_fiber_contact.py
[api-zh-doc-49]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/INTERLAYER_CONTACT.md
[api-zh-export-50]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_resistance_attribution.py
[api-zh-export-51]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/electrostatics.py
[api-zh-doc-52]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/architecture/fixed-charge-electrostatic-loads.md
[api-zh-export-53]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/voxel_pore.py
[api-zh-doc-54]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/VOXEL_PORE_PERMEABILITY.md
[api-zh-doc-55]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/PERIODIC_FRAME_RESPONSE.md
[api-zh-export-56]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/tet4_hyperelastic.py
[api-zh-doc-57]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/TET4_HYPERELASTIC.md
[api-zh-export-58]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/sim/linear_transport.py
[api-zh-doc-59]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/PERIODIC_LINEAR_TRANSPORT.md
[api-zh-doc-60]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/FEATURE_AVAILABILITY.md
[api-zh-export-61]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/analysis/__init__.py
[api-zh-doc-62]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/examples/snapshot_features_workflow.py
[api-zh-doc-63]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/architecture/topology-metrics.md
[api-zh-doc-64]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/architecture/geometry-paths.md
[api-zh-doc-65]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/examples/tensile_recruitment_quickstart.py
[api-zh-export-66]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/analysis/frame_criticality.py
[api-zh-doc-67]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/FRAME_PAIR_COMPLIANCE.md
[api-zh-doc-68]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/examples/physical_dataset_workflow.py
[api-zh-doc-69]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/examples/physical_learning_workflow.py
[api-zh-export-70]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/rl/__init__.py
[api-zh-doc-71]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/RL_COMPATIBILITY.md
[api-zh-doc-72]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/METHODS_MANUFACTURING_UNIFIED.md
[api-zh-doc-73]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/MANUFACTURING_GRAPH_MAPPING.md
[api-zh-doc-74]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/MULTISTROKE_MANUFACTURING.md
[api-zh-doc-75]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/core/structure_graph.py
[api-zh-doc-76]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/architecture/result-identity-contract.md
[api-zh-export-77]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/fibernet/io/meshio_adapter.py
[api-zh-doc-78]: https://github.com/GellmanSparrowS/fibernet/blob/bb1c144bafeb4127b7cb0c42cb68e6a696375d59/docs/integrations/MESHIO_USAGE.md

<!-- api-navigation:zh:end -->
<!-- locale:zh:end -->
