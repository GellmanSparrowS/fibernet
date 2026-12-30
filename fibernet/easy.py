"""
FiberNet Easy API — 一行代码完成常见任务

让高中生也能轻松使用 FiberNet：
- show(graph) → 可视化并保存
- simulate(graph, mode) → FEM 模拟
- batch_simulate(configs) → 批量模拟输出 CSV
- train_model(csv_path) → ML 训练
- train_policy(env) → Gymnasium/SB3 策略训练，环境由调用方提供
- train_rl(env_config) → 随机策略 rollout 基线，不进行学习；当前 E*/ν* 环境不可用

Examples
--------
>>> from fibernet import pattern_2d, show, simulate, batch_simulate
>>> g = pattern_2d(unit="honeycomb", box=(10,10), grid=(4,4))
>>> show(g)  # 一行出图
>>> result = simulate(g, mode="stretch", strain=2.0)  # 一行模拟
>>> batch_simulate([{"unit": "honeycomb"}, {"unit": "square"}], "results.csv", strain=1.01, grip_policy="extreme_faces")  # 一行批量
"""

from __future__ import annotations

import json
from fibernet._json import unique_object_pairs as _unique_json_object_pairs
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from typing import TYPE_CHECKING as _TYPE_CHECKING
from inspect import signature as _signature
from collections.abc import Mapping as _Mapping

if _TYPE_CHECKING:
    from matplotlib.figure import Figure

import numpy as np

from fibernet.core.structure_graph import StructureGraph
import fibernet.sim as _sim
from fibernet.gen.pattern import pattern_2d, pattern_3d
_BATCH_PATTERN_SIGNATURE = _signature(pattern_2d)
from fibernet.sim._viscoelastic_fem import ViscoelasticResult as _ViscoelasticResult
from fibernet.sim._taichi_geometry import (
    preflight_taichi_geometry as _preflight_taichi_geometry,
    validate_geometry_policy as _validate_geometry_policy,
)


# Keep provider-independent utilities usable without probing a native engine.
# Explicit alias access still returns the original implementation object.
_LAZY_EXPORTS = {
    "train_policy": "fibernet.rl.algorithms",
    "TaichiEngine": "fibernet.sim.accelerated",
    "SimResult": "fibernet.sim.accelerated",
    "render_graph": "fibernet.viz.render",
    "render_deformation": "fibernet.viz.render",
}
for _name in _LAZY_EXPORTS:
    globals().pop(_name, None)
del _name


def _taichi_engine_class():
    # Preserve caller/test overrides of the historical module-level alias.
    if "TaichiEngine" in globals():
        return globals()["TaichiEngine"]
    return __getattr__("TaichiEngine")


def show(
    graph: StructureGraph,
    *,
    theme: str = "dark",
    save_path: Optional[str] = None,
    title: str = "",
    **kwargs,
) -> "Figure":
    """Render a StructureGraph with its declared 2-D or 3-D dimension.

    Parameters
    ----------
    graph : StructureGraph
        要可视化的结构。
    theme : str
        主题: "dark" (紫黑), "light" (白底), "blueprint", "publication"。
    save_path : str, optional
        Optional image path; missing parent directories are created by the renderer.
    title : str
        Plot title.
    **kwargs
        Forwarded unchanged to render_graph for dimension=2 or render_graph_3d
        for dimension=3. Renderer-specific options are not interchangeable:
        e.g. color_by is 2-D-only; elevation/azimuth are 3-D-only. Unsupported
        options raise TypeError rather than being silently ignored. For an
        explicit XY projection of a 3-D graph, call render_graph directly.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, available for notebook display or further customization.

    Examples
    --------
    >>> from fibernet import pattern_2d, show
    >>> g = pattern_2d(unit="honeycomb", box=(10,10), grid=(4,4))
    >>> show(g)
    >>> show(g, theme="light", save_path="honeycomb.png")
    """
    from inspect import signature
    from fibernet.viz.render import render_graph, render_graph_3d

    renderer = render_graph_3d if graph.dimension == 3 else render_graph
    kwargs.setdefault("dpi", 150)
    try:
        signature(renderer).bind(graph, theme=theme, title=title, save_path=save_path, **kwargs)
    except TypeError as exc:
        raise TypeError(
            f"show() uses {renderer.__name__} for a {graph.dimension}D graph: {exc}. "
            "Use render_graph(graph, ...) for an explicit 2-D XY projection."
        ) from exc
    fig = renderer(graph, theme=theme, title=title, save_path=save_path, **kwargs)
    if save_path:
        print(f"Saved to {save_path}")
    return fig


def simulate(
    graph: StructureGraph,
    mode: str = "stretch",
    strain: Optional[float] = None,
    backend: str = "spring",
    save_path: Optional[str] = None,
    *,
    stretch_ratio: Optional[float] = None,
    **kwargs,
) -> Union[_sim.SimResult, _ViscoelasticResult]:
    """Run spring dynamics, beam-frame stretch or a viscoelastic frame history.

    Parameters
    ----------
    graph : StructureGraph
        要模拟的结构。
    mode : str
        "stretch" or "dynamics" for spring/taichi; "stretch" or "history"
        for FEM; "dynamics" only for LAMMPS.
    strain : float or None
        Target stretch ratio, not engineering strain (1.01 = 1% extension).
        None (including omission) uses 2.0 for spring stretch. FEM stretch
        instead requires an explicit supported linear loading ratio.
        Non-stretch modes
        accept only None; explicit numeric strain is rejected, even 2.0.
    backend : str
        "spring" (default), "taichi" (an alias for the same spring engine),
        "fem", or explicit "lammps" dynamics. LAMMPS requires preparation
        options plus runtime, workdir and limits; record_state is opt-in.
        Its geometry-facing arrays retain graph units; native state is SI.
        LAMMPS accepts cg_request=CGRequest(...) for 3-D harmonic-bond/cosine-angle
        networks; projectile_node_id=None and projectile_pairs={} select pure fibers.
        Runtime, workdir and limits remain explicit. See docs/integrations/LAMMPS_CG_FIBER_ONLY.md.
        FEM "history" accepts material, times, constraints, length_unit, and
        optional loads and initial_state. It uses explicit SI controls for 2-D
        axial and bending response, not strain or graph moduli. See
        docs/VISCOELASTIC_NETWORK.md. FEM stretch accepts E, nu, pct, nonlinear.
        Its dim defaults to graph.dimension; an explicit dim=2 or dim=3
        overrides this selection. FEM stretch uses the supported linear
        model only and rejects automatic or explicit legacy nonlinear
        switching. Use the explicit geometrically exact frame interface
        for supported finite 3-D welded-frame problems.
    save_path : str, optional
        JSON export path. SimResult saves a summary by default, not a full-state
        checkpoint. For detailed arrays call result.save(path, detailed=True);
        restart is result-specific. Mapped FEM history has no file export.
    stretch_ratio : float or None, keyword-only
        Explicit target ratio lambda (1.01 = 1% extension), only for stretch.
        Must be finite and positive; booleans are rejected. Prefer this name
        for new code. Do not combine a non-None value with legacy strain.
        None means unset; spring stretch retains the legacy default 2.0.
        FEM stretch requires an explicit ratio in the supported linear range.
        This names the loading ratio, not the model's range of validity.
    **kwargs
        For spring/taichi, arch="cpu" or "gpu" and a positive integer
        num_threads (default 4) configure the engine; remaining keywords go
        to the selected method. The active runtime's ownership and thread
        settings still apply. GPU requests never silently fall back to CPU.
        geometry_policy defaults to "reject_internal_points": any nonempty
        edge-owned internal_points reject before engine construction. Explicit
        "endpoint_chord" ignores those points mechanically without changing
        the graph. Actual graph nodes remain accepted; neither policy provides
        curved-fiber mechanics. Other backends do not accept this option.

    Returns
    -------
    SimResult or ViscoelasticResult
        The engine's result, with its node/edge identity and state metadata.
        Native dynamics velocities are available only when record_state=True,
        in dynamics_state["final"]["velocities"]. For the spring backend,
        edge_forces are signed per-edge axial forces and energy is axial
        potential energy. Neither is
        a nodal force array or a replacement for velocity/total energy.

    Notes
    -----
    The spring engine does not infer coefficients, masses or units from edge
    Material. Use explicit spring_k, nodal_masses_by_id and state_units for
    physical dynamics; spring_k is force-like (EA), not force/length (EA/L).
    See docs/TAICHI_API_DISPATCH.md for supported calls and legacy limitations.

    Examples
    --------
    >>> from fibernet import pattern_2d, simulate
    >>> g = pattern_2d(unit="honeycomb", box=(10,10), grid=(4,4))
    >>> r = simulate(g, mode="stretch", strain=2.0)  # 质点弹簧拉伸2倍
    >>> r = simulate(g, mode="stretch", strain=2.0, backend="spring")  # 质点弹簧拉 2 倍
    """
    from inspect import signature

    # Resolve the explicit spelling before provider construction. The historical
    # strain argument and its positional order remain compatible.
    if stretch_ratio is not None:
        if strain is not None:
            raise ValueError("use only stretch_ratio or legacy strain, not both")
        if mode != "stretch":
            raise ValueError("stretch_ratio is only supported for mode='stretch'; omit it for other modes")
        valid_ratio = False
        if (not isinstance(stretch_ratio, (bool, np.bool_)) and
                isinstance(stretch_ratio, (int, float, np.integer, np.floating))):
            try:
                valid_ratio = bool(np.isfinite(stretch_ratio) and stretch_ratio > 0)
            except (TypeError, ValueError, OverflowError):
                pass
        if not valid_ratio:
            raise ValueError("stretch_ratio must be a finite positive real ratio (1.01 = 1% extension)")
        strain = stretch_ratio
    strain_supplied = strain is not None
    if not isinstance(mode, str):
        raise ValueError("mode must be a string")
    if mode != "stretch" and strain_supplied:
        raise ValueError("strain is only supported for mode='stretch'; omit it for other modes")
    if not strain_supplied:
        strain = 2.0
    if mode == "stretch" and (isinstance(strain, (bool, np.bool_)) or
            not isinstance(strain, (int, float, np.integer, np.floating)) or
            not np.isfinite(strain) or strain <= 0):
        raise ValueError("strain must be a finite positive stretch ratio (1.01 = 1% extension)")
    if not isinstance(backend, str) or backend not in ("spring", "taichi", "fem", "lammps"):
        raise ValueError("backend must be 'spring', 'taichi', 'fem', or 'lammps'")
    if backend == "lammps":
        from fibernet.sim._lammps_result import simulate_lammps
        result = simulate_lammps(graph, mode, strain, **kwargs)
    elif backend in ("spring", "taichi"):
        if not isinstance(mode, str) or mode not in ("stretch", "dynamics"):
            raise ValueError(f"Unknown spring mode '{mode}'. Use: stretch, dynamics")
        if kwargs.get('material') is not None and mode != 'dynamics':
            raise ValueError('dynamic material requires mode=dynamics and no strain shortcut')
        arch = kwargs.pop("arch", "cpu")
        num_threads = kwargs.pop("num_threads", 4)
        if not isinstance(arch, str) or arch not in ("cpu", "gpu"):
            raise ValueError("arch must be 'cpu' or 'gpu'")
        if (isinstance(num_threads, (bool, np.bool_)) or
                not isinstance(num_threads, (int, np.integer)) or num_threads <= 0):
            raise ValueError("num_threads must be a positive integer")
        engine_class = _taichi_engine_class()
        method = engine_class.stretch_test if mode == "stretch" else engine_class.dynamics
        kwargs.setdefault("geometry_policy", "reject_internal_points")
        method_kwargs = dict(kwargs)
        if mode == "stretch":
            if "target_stretch" in method_kwargs:
                raise TypeError("use stretch_ratio (or legacy strain), not target_stretch, with simulate")
            method_kwargs["target_stretch"] = strain
        signature(method).bind(None, graph, **method_kwargs)
        _preflight_taichi_geometry(graph, geometry_policy=kwargs["geometry_policy"])
        engine = engine_class(arch=arch, num_threads=int(num_threads))
        if mode == "stretch":
            result = engine.stretch_test(graph, target_stretch=strain, **kwargs)
        else:
            result = engine.dynamics(graph, **kwargs)
    elif backend == "fem":
        if mode not in ("stretch", "history"):
            raise ValueError("The FEM backend supports mode='stretch' or 'history'")
        from fibernet.ml.beam_frame_fem import BeamFrameFEM
        if mode == "history":
            if save_path and isinstance(kwargs.get("material"), dict):
                raise ValueError("mapped history persistence is unsupported; use in-memory continuation")
            signature(BeamFrameFEM.history).bind(None, graph, **kwargs)
            result = BeamFrameFEM().history(graph, **kwargs)
        elif mode == "stretch":
            if not strain_supplied:
                raise ValueError("FEM stretch requires an explicit supported linear stretch_ratio; "
                                 "the spring default is not a FEM loading recommendation")
            dim = kwargs.setdefault("dim", graph.dimension)
            if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)) or dim not in (2, 3):
                raise ValueError("The FEM dimension must be 2 or 3")
            if kwargs.get("material_mode") == "graph" and ("E" in kwargs or "nu" in kwargs):
                raise ValueError("graph material mode cannot be combined with explicit E or nu")
            E = kwargs.pop("E", 1e9)
            nu = kwargs.pop("nu", 0.3)
            signature(BeamFrameFEM.stretch_test).bind(None, graph, target_stretch=strain, **kwargs)
            fem = BeamFrameFEM(E=E, nu=nu)
            raw = fem.stretch_test(graph, target_stretch=strain, **kwargs)
            result = fem.to_sim_result(raw, graph)

    if save_path:
        result.save(save_path)
        print(f"Saved to {save_path}")
    return result


def _batch_report_inputs(configs, output, report_path, mode, strain):
    """Detach JSON-safe inputs and reject destination aliases before any work."""
    import os
    import stat

    destination = Path(report_path)
    csv_path = Path(output)
    if (destination.resolve() == csv_path.resolve() or
            (destination.exists() and csv_path.exists() and
             os.path.samefile(destination, csv_path))):
        raise ValueError("report_path must differ from the CSV output path")
    if not destination.parent.is_dir():
        raise ValueError("report_path parent directory must already exist")
    if destination.is_symlink() or (destination.exists() and
            not stat.S_ISREG(destination.stat().st_mode)):
        raise ValueError("report_path must be a regular file, not a symlink or special file")

    def validate(value):
        if value is None or type(value) in (str, bool, int, float):
            return
        if type(value) in (list, tuple):
            for item in value:
                validate(item)
            return
        if type(value) is dict and all(type(key) is str for key in value):
            for item in value.values():
                validate(item)
            return
        raise ValueError("report inputs must contain only JSON-safe values with string keys")

    try:
        validate(configs)
        validate(mode)
        validate(strain)
        if not isinstance(configs, (list, tuple)) or not all(type(c) is dict for c in configs):
            raise ValueError("report configs must be a sequence of dictionaries")
        detached = json.loads(json.dumps(configs, allow_nan=False))
        json.dumps({'mode': mode, 'strain': strain}, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("report inputs must be finite, acyclic JSON-safe values") from exc
    return destination, detached


def _write_batch_report(destination, report):
    """Atomic single-file private JSON; not a CSV/report transaction."""
    import os
    import tempfile

    payload = json.dumps(report, indent=2, allow_nan=False)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                dir=destination.parent, prefix=".batch-report-", suffix=".tmp",
                delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _batch_config_inputs(configs):
    """Snapshot sized inputs and check their access contract before case work."""
    try:
        len(configs)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("configs must be a sized iterable of dictionaries") from exc
    try:
        detached = list(configs)
    except TypeError as exc:
        raise ValueError("configs must be a sized iterable of dictionaries") from exc
    for index, config in enumerate(detached):
        if not callable(getattr(config, "get", None)):
            raise ValueError(f"configs[{index}] must provide a callable .get method")
    return detached



def _batch_generation_inputs(config, index):
    """Reject non-executable requests; resolve one unambiguous generator call."""
    prefix = f"configs[{index}]"
    # A get-only object cannot disclose unknown/ignored fields.
    if not isinstance(config, _Mapping):
        raise ValueError(f"{prefix} must be a mapping with enumerable keys")
    allowed = {"unit", "box", "grid", "seed", "radius", "kwargs"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"{prefix} unsupported keys {sorted(unknown, key=repr)!r}; "
                         "use kwargs for pattern_2d or simulate for FEM controls")
    nested = config.get("kwargs", {})
    if not isinstance(nested, _Mapping):
        raise ValueError(f"{prefix}.kwargs must be a mapping of pattern_2d arguments")
    unknown = set(nested) - set(_BATCH_PATTERN_SIGNATURE.parameters)
    if unknown:
        raise ValueError(f"{prefix}.kwargs unsupported keys {sorted(unknown, key=repr)!r}; "
                         "use simulate for FEM controls")
    conflict = set(nested) & ({"unit", "box", "grid", "seed"} | set(config))
    if conflict:
        raise ValueError(f"{prefix} conflicting generation keys {sorted(conflict)!r}; "
                         "specify each key only once (unit, box, grid, seed at top level)")
    generation = dict(unit=config.get("unit", "honeycomb"),
                      box=config.get("box", (10, 10)),
                      grid=config.get("grid", (4, 4)), seed=config.get("seed", 42))
    if "radius" in config:
        generation["radius"] = config["radius"]
    generation.update(nested)
    unit_kwargs = generation.get("unit_kwargs")
    if unit_kwargs is not None:
        if not isinstance(unit_kwargs, _Mapping):
            raise ValueError(f"{prefix}.kwargs.unit_kwargs must be a mapping")
        conflicts = set(unit_kwargs) & set(_BATCH_PATTERN_SIGNATURE.parameters)
        if conflicts:
            raise ValueError(f"{prefix}.kwargs.unit_kwargs overlapping keys {sorted(conflicts)!r}; "
                             "use direct generation parameters instead")
    # The custom-points path never calls a unit factory. Conversely, the
    # built-in path does not consume custom-polyline flags.
    if generation["unit"] is None and unit_kwargs:
        raise ValueError(f"{prefix}.kwargs.unit_kwargs cannot be used with custom points")
    if generation["unit"] is not None:
        if generation.get("closed", True) is not True or generation.get("fit_to_box", False):
            raise ValueError(f"{prefix}.kwargs closed and fit_to_box are custom-points options")
        if unit_kwargs:
            from fibernet.gen.pattern import _UNIT_FACTORIES, _unit_reentrant
            unit = generation["unit"]
            factory = _UNIT_FACTORIES.get(unit.lower()) if isinstance(unit, str) else None
            if factory is None:
                raise ValueError(f"{prefix}.unit {unit!r} has no registered factory")
            # A variadic **kwargs is not evidence that a given option is used.
            parameters = _signature(factory).parameters
            valid = {name for name, par in parameters.items()
                     if par.kind in (par.POSITIONAL_OR_KEYWORD, par.KEYWORD_ONLY)}
            unknown_unit = set(unit_kwargs) - valid
            if unknown_unit:
                raise ValueError(f"{prefix}.kwargs.unit_kwargs unsupported factory keys "
                                 f"{sorted(unknown_unit, key=repr)!r}")
            if factory is _unit_reentrant and "angle" in unit_kwargs:
                angle = unit_kwargs["angle"]
                if (isinstance(angle, (bool, np.bool_))
                        or not isinstance(angle, (int, float, np.integer, np.floating))
                        or not np.isfinite(angle) or angle > 40):
                    raise ValueError(f"{prefix}.kwargs.unit_kwargs.angle must be finite and <= 40; "
                                     "the reentrant factory caps larger angles")
    points_per_side = generation.get("n_pts_per_side", 0)
    if (isinstance(points_per_side, (bool, np.bool_)) or
            not isinstance(points_per_side, (int, np.integer)) or points_per_side < 0):
        raise ValueError(f"{prefix}.kwargs.n_pts_per_side must be a nonnegative integer")
    displacement = generation.get("point_displacements")
    has_displacements = displacement is not None and len(displacement) > 0
    if points_per_side and displacement is not None and not has_displacements:
        raise ValueError(f"{prefix}.kwargs.point_displacements may not be empty when n_pts_per_side > 0")
    perturbation = generation.get("perturbation", 0.0)
    if (isinstance(perturbation, (bool, np.bool_)) or
            not isinstance(perturbation, (int, float, np.integer, np.floating)) or
            not np.isfinite(perturbation) or perturbation < 0):
        raise ValueError(f"{prefix}.kwargs.perturbation must be finite and nonnegative")
    if not points_per_side and (has_displacements or perturbation):
        raise ValueError(f"{prefix}.kwargs point_displacements/perturbation require n_pts_per_side > 0")
    if has_displacements and perturbation:
        raise ValueError(f"{prefix}.kwargs specify either point_displacements or perturbation, not both")
    if generation.get("material") is not None:
        raise ValueError(f"{prefix}.kwargs.material is not executed by uniform FEM; "
                         "use simulate with material_mode='graph' instead")
    bound = _BATCH_PATTERN_SIGNATURE.bind(**generation)
    bound.apply_defaults()
    radius = bound.arguments["radius"]
    if (isinstance(radius, (bool, np.bool_)) or
            not isinstance(radius, (int, float, np.integer, np.floating)) or
            not np.isfinite(radius) or radius <= 0):
        raise ValueError(f"{prefix} radius must be finite and positive")
    return generation, dict(bound.arguments)

def _batch_stretch_inputs(mode, strain):
    """Batch CSV is a stretch-only interface; use simulate for other modes."""
    if not isinstance(mode, str) or mode != "stretch":
        raise ValueError("batch_simulate requires mode='stretch'; use simulate for other modes")
    if strain is None:
        raise ValueError("batch_simulate requires an explicit linear FEM stretch ratio")
    ratio = strain
    if (isinstance(ratio, (bool, np.bool_)) or
            not isinstance(ratio, (int, float, np.integer, np.floating)) or
            not np.isfinite(ratio) or ratio <= 0):
        raise ValueError("batch_simulate strain must be a finite positive stretch ratio")
    if not 0.7 <= ratio <= 1.3:
        raise ValueError("batch_simulate requires a supported linear FEM stretch ratio in [0.7, 1.3]")
    return ratio

def _batch_execution_record(graph, generation, mode, strain, result):
    """Describe the actual uniform 2-D FEM shortcut, without changing it."""
    protocol = getattr(result, "metadata", {}).get("stretch_protocol", {})
    return {"generation": generation, "generation_contract": "pattern_2d_call_arguments",
            "backend": "fem", "mode": mode,
            "stretch_ratio": strain,
            "material_mode": "uniform", "E": 1e9, "nu": 0.3,
            "grip_selection": protocol.get("grip_selection"),
            "grip_node_ids": protocol.get("grip_node_ids")}


def batch_simulate(
    configs: List[Dict[str, Any]],
    output: str = "results.csv",
    mode: str = "stretch",
    strain: Optional[float] = None,
    *,
    report_path: Optional[str] = None,
    grip_policy: str = "automatic",
) -> str:
    """Run independent FEM stretch cases and write their measured outputs to CSV.

    Parameters
    ----------
    configs : list of dict
        每个 dict 包含: unit, box, grid, seed 等参数。
        Sized iterables are snapshotted once before case work. Entries
        must be mappings with enumerable keys. Top-level unit, box, grid,
        seed, radius and kwargs are supported. Unknown/conflicting fields
        fail the case before generation; kwargs is for generator options
        only, not FEM material or boundary settings. Use simulate directly
        for explicit FEM controls. Unsized iterators are rejected.
    output : str
        CSV 输出路径。
    mode : str
        Only "stretch" is supported.
    strain : float or None
        Explicit ratio in the linear FEM admission range [0.7, 1.3].
        This range does not guarantee small-deformation accuracy.
    grip_policy : {"automatic", "extreme_faces"}
        Automatic rejects split coordinate ties. Explicit extreme_faces clamps
        all nodes at the minimum x and prescribes all nodes at the maximum x.
        These fixtures are not interchangeable; use simulate for arbitrary IDs.

    report_path : str, optional
        Opt-in private JSON diagnostic report. Parent must exist; cannot alias
        output. Configs must be finite JSON-safe dictionaries (tuples become
        arrays). Includes every original input index/config, error type/message
        without traceback, and zero-based successful CSV data-row links.
        Configs and exception messages may contain user data: review before
        sharing. No report is written by default. All-failed writes the report
        then raises without writing a CSV. Report failures propagate; CSV and
        report publication are not a two-file atomic transaction. A CSV write
        or output-stream failure can stop the call before report publication;
        this is not crash-complete recording. success_indices describes cases
        with status success; csv_indices describes rows actually saved (a
        progress-print error can follow row collection).

    Returns
    -------
    str
        CSV 文件路径。

    Examples
    --------
    >>> from fibernet import batch_simulate
    >>> configs = [
    ...     {"unit": "honeycomb", "grid": (4,4)},
    ...     {"unit": "square", "grid": (4,4)},
    ...     {"unit": "reentrant", "grid": (3,3)},
    ... ]
    >>> batch_simulate(configs, "results.csv", strain=1.01, grip_policy="extreme_faces")
    """
    import csv

    report_destination = None
    if report_path is not None:
        report_destination, report_configs = _batch_report_inputs(
            configs, output, report_path, mode, strain)
    configs = _batch_config_inputs(configs)
    if not isinstance(grip_policy, str) or grip_policy not in ("automatic", "extreme_faces"):
        raise ValueError("grip_policy must be automatic or extreme_faces")
    cases = []
    rows = []
    for i, cfg in enumerate(configs):
        unit = "<unresolved>"
        stage = "configuration"
        try:
            ratio = _batch_stretch_inputs(mode, strain)
            generation, effective = _batch_generation_inputs(cfg, i)
            unit = generation["unit"]
            grid = generation["grid"]
            stage = "generation"
            g = pattern_2d(**generation)
            stage = "simulation"
            controls = {}
            if grip_policy == "extreme_faces":
                ids = list(g.nodes)
                x = np.asarray([g.nodes[n].position[0] for n in ids], dtype=float)
                if not len(x) or not np.isfinite(x).all():
                    raise ValueError("extreme_faces requires finite nonzero x span")
                xmin, xmax = x.min(), x.max()
                if xmin == xmax:
                    raise ValueError("extreme_faces requires finite nonzero x span")
                controls["grip_node_ids"] = {
                    "left": [ids[i] for i in np.flatnonzero(x == xmin)],
                    "right": [ids[i] for i in np.flatnonzero(x == xmax)],
                }
            result = simulate(g, mode=mode, strain=ratio, backend="fem", **controls)

            stage = "result"
            execution = (_batch_execution_record(g, effective, mode, ratio, result)
                         if report_destination is not None else None)
            row = {
                "id": i,
                "unit": unit,
                "grid_x": grid[0] if isinstance(grid, (tuple, list)) else grid,
                "grid_y": grid[1] if isinstance(grid, (tuple, list)) else grid,
                "n_nodes": g.num_nodes,
                "n_edges": g.num_edges,
                "max_force": result.max_force,
                "max_displacement": result.max_displacement,
                "energy": result.energy,
                "mode": mode,
                "strain": ratio,
            }
            rows.append(row)
            if report_destination is not None:
                cases.append({'index': i, 'config': report_configs[i],
                              'status': 'success', 'csv_row': len(rows) - 1,
                              'csv_id': i, 'execution': execution})
            stage = "progress"
            print(f"{i+1}/{len(configs)}: {unit} (max_force={row['max_force']:.2e})")

        except Exception as e:
            if report_destination is not None:
                prior = cases.pop() if cases and cases[-1]['index'] == i else {}
                cases.append({'index': i, 'config': report_configs[i],
                              'status': 'failure', 'stage': stage,
                              'error_type': type(e).__name__, 'message': str(e),
                              'csv_row': prior.get('csv_row'), 'csv_id': prior.get('csv_id'),
                              **({'execution': prior['execution']} if 'execution' in prior else {})})
            print(f"{i+1}/{len(configs)}: {unit} failed: {e}")

    if rows:
        with open(output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} results to {output}")
    if report_destination is not None:
        import hashlib
        report = {'schema': 'fibernet.batch_report/1',
                  'mode': mode, 'strain': strain, 'grip_policy': grip_policy,
                  'status': 'completed' if rows else 'all_failed',
                  'success_count': sum(c['status'] == 'success' for c in cases),
                  'failure_count': sum(c['status'] == 'failure' for c in cases),
                  'success_indices': [c['index'] for c in cases if c['status'] == 'success'],
                  'csv_indices': [row['id'] for row in rows],
                  'csv_written': bool(rows),
                  'csv_sha256': hashlib.sha256(Path(output).read_bytes()).hexdigest() if rows else None,
                  'cases': cases}
        try:
            _write_batch_report(report_destination, report)
        except Exception as exc:
            raise RuntimeError("Batch diagnostic report could not be written; "
                               "the CSV may already have been written") from exc
    if not rows:
        raise RuntimeError('All batch simulations failed; no CSV was written')

    return output


def train_model(
    csv_path,
    target: str = "max_force",
    features: Optional[List[str]] = None,
    model_type: str = "rf",
    test_size: float = 0.2,
    save_path: Optional[str] = None,
    *,
    split=None,
    groups=None,
    metadata_keys=None,
) -> Dict[str, Any]:
    """Train a sklearn regressor from a CSV or an explicit FiberNetDataset.

    Native datasets use raw names and require explicit ``split='row'`` or
    ``split='group', groups=[...]``. Optional ``metadata_keys`` snapshots selected
    per-row JSON-native assertions; it does not verify units or provenance.
    Native results add target and row/split provenance in ``training_data``.
    CSV defaults, column rules, metrics and saved envelope remain unchanged.

    Parameters
    ----------
    csv_path : str, path-like, or FiberNetDataset
        CSV path or explicit native Dataset. The historical keyword is retained.
    target : str
        Exact CSV column or raw native target name; no target is inferred.
    features : list of str, optional
        Nonempty unique selected names. CSV selections reject the target and
        every label_ column; only complete Dataset CSVs default to feat_ columns.
        Native selections default to stored feature_names in order and reject
        every declared target name, without applying CSV prefix rules.
    model_type : str
        模型: "rf" (随机森林), "lr" (线性回归), "gb" (梯度提升),
        "xgb" (optional CPU XGBoost scalar regression).
    test_size : float
        Held-out row fraction for CSV/native row mode, or group fraction for
        native group mode. Group sizes determine the realized row fraction.
    save_path : str, optional
        Model artifact path. A complete pickle is staged before replacement;
        ordinary save failures preserve previous bytes or destination absence.
        Existing targets must be regular files without special permission bits.
        Parent directories must exist. No crash/concurrent-writer guarantee.
        For CSV training, the destination must not identify the input CSV entry.
        Ambiguous same-inode paths require readable parent-directory entries and
        exact entry spellings; path and link changes during a call are unsupported.
    split : {"row", "group"}, keyword-only
        Required explicitly for native data; omitted for CSV compatibility.
    groups : list or tuple of str, keyword-only
        Caller-supplied origin labels aligned to native rows, required only for
        group mode. Disjointness is checked; scientific origin is not verified.
    metadata_keys : list of str, optional, keyword-only
        Existing per-row native metadata keys to snapshot as finite JSON-native
        assertions. None/[] retains no metadata. Opaque unselected data is ignored.

    Returns
    -------
    dict
        包含 R2, RMSE 等指标。

    Examples
    --------
    >>> from fibernet import train_model
    >>> metrics = train_model("results.csv", target="max_force",
    ...                       features=["grid_x", "grid_y", "strain"])
    >>> print(f"R^2 = {metrics['r2']:.3f}")
    """
    from fibernet.ml.dataset import FiberNetDataset

    if isinstance(csv_path, FiberNetDataset):
        return _train_native_dataset(
            csv_path, target=target, features=features, model_type=model_type,
            test_size=test_size, save_path=save_path, split=split, groups=groups,
            metadata_keys=metadata_keys,
        )
    if split is not None or groups is not None or metadata_keys is not None:
        raise ValueError("split, groups and metadata_keys are native FiberNetDataset options")
    import os
    if not isinstance(csv_path, (str, bytes, os.PathLike)):
        raise ValueError("csv_path must be a CSV path or an explicit FiberNetDataset")
    if save_path and _model_save_overwrites_csv(csv_path, save_path):
        raise ValueError("save_path must not overwrite the input CSV; "
                         "choose a different model destination")

    try:
        import pandas as pd
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score, mean_squared_error
    except ImportError:
        raise ImportError("需要安装 pandas 和 scikit-learn: pip install pandas scikit-learn")

    from fibernet.utils._data_validation import validate_csv_header
    header = validate_csv_header(csv_path)

    if not isinstance(target, str) or not target.strip():
        raise ValueError("target must be a nonempty column name")
    if target not in header:
        labels = [name for name in header if name.startswith("label_")]
        raise ValueError(
            f"Missing target column {target!r}; pass target='existing_column' explicitly. "
            f"Available label_ columns: {labels}. No target is inferred."
        )

    if features is None:
        structural = {"sample_id", "unit", "grid_x", "grid_y"}
        feature_columns = [name for name in header
                           if name.startswith("feat_") and name[5:].strip()]
        label_columns = [name for name in header
                         if name.startswith("label_") and name[6:].strip()]
        recognized = (
            structural.issubset(header) and feature_columns and label_columns
            and set(header) == structural | set(feature_columns) | set(label_columns)
            and target in label_columns
        )
        if not recognized:
            raise ValueError(
                "Automatic feature selection requires a Dataset CSV with sample_id, "
                "unit, grid_x, grid_y, feat_ and label_ columns, and a label_ target. "
                "For other CSVs, pass features=['input_column', ...] explicitly."
            )
        features = feature_columns
    if not isinstance(features, list):
        raise ValueError("features must be a nonempty list of column names")
    if not features or any(not isinstance(name, str) or not name.strip() for name in features):
        raise ValueError("features must contain nonempty string column names")
    if len(set(features)) != len(features):
        raise ValueError("features contains duplicate column names")
    forbidden = [name for name in features if name == target or name.startswith("label_")]
    if forbidden:
        raise ValueError(f"features must not contain the target or any reserved label_ column: {forbidden}")
    missing = [name for name in features if name not in header]
    if missing:
        raise ValueError(f"features contains missing columns: {missing}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    invalid = []
    for name in features + [target]:
        column = df[name]
        if (not pd.api.types.is_numeric_dtype(column.dtype)
                or pd.api.types.is_complex_dtype(column.dtype)
                or not np.isfinite(column.to_numpy()).all()):
            invalid.append(name)
    if invalid:
        raise ValueError(
            f"Selected columns must contain only numeric, real-valued, finite values "
            f"(no missing values): {invalid}"
        )

    X = df[features].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    from fibernet.utils._data_validation import require_r2_observations
    require_r2_observations(y_test, "holdout R²")

    if model_type == "rf":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    elif model_type == "lr":
        model = LinearRegression()
    elif model_type == "gb":
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    elif model_type == "xgb":
        model = _new_xgb_regressor()
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Use: rf, lr, gb, xgb")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    if model_type == "xgb":
        y_pred = _xgb_point_predictions(y_pred, len(X_test))

    r2 = float(r2_score(y_test, y_pred, force_finite=False))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    if not np.isfinite([r2, rmse]).all():
        raise ValueError("holdout metrics are not finite")

    metrics = {"r2": r2, "rmse": rmse, "n_samples": len(df), "features": features}
    print(f"OK: R^2={r2:.3f}, RMSE={rmse:.2e}, samples={len(df)}")

    if save_path:
        _save_model_artifact(save_path, {"model": model, "features": features,
                                      "metrics": metrics, "artifact_version": 1,
                                      "target": target})
        print(f"OK: Model saved to {save_path}")

    return metrics


def _train_native_dataset(dataset, *, target, features, model_type, test_size,
                          save_path, split, groups, metadata_keys):
    """Native convenience boundary; source assertions are not physical checks."""
    from collections.abc import Mapping
    from numbers import Real
    from fibernet.ml.dataset import FiberNetDataset

    def names(value, context, *, allow_empty=False):
        if (not isinstance(value, list) or (not value and not allow_empty)
                or any(not isinstance(name, str) or not name.strip() for name in value)
                or len(set(value)) != len(value)):
            raise ValueError(f"{context} must be a {'possibly empty' if allow_empty else 'nonempty'} "
                             "list of unique nonempty string names")
        return list(value)

    declared_features = names(dataset.feature_names, "Dataset feature_names")
    declared_targets = names(dataset.target_names, "Dataset target_names")
    if not isinstance(target, str) or not target.strip() or target not in declared_targets:
        raise ValueError(f"Missing or invalid native target {target!r}; available raw targets: "
                         f"{declared_targets}. Pass target explicitly; no target is inferred.")
    selected = declared_features if features is None else names(features, "features")
    missing = [name for name in selected if name not in declared_features]
    if missing:
        raise ValueError(f"features contains missing native names: {missing}; use raw Dataset names")
    forbidden = [name for name in selected if name in declared_targets]
    if forbidden:
        raise ValueError(f"features must not contain any declared target name: {forbidden}")
    if not isinstance(model_type, str) or model_type not in ("rf", "lr", "gb", "xgb"):
        raise ValueError(f"Unknown model_type {model_type!r}. Use: rf, lr, gb, xgb")
    if not isinstance(split, str) or split not in ("row", "group"):
        raise ValueError("Native training requires explicit split='row' or split='group', groups=[...]")
    if isinstance(test_size, (bool, np.bool_)) or not isinstance(test_size, Real):
        raise ValueError("Native test_size must be a finite fraction strictly between 0 and 1")
    try:
        test_size = float(test_size)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Native test_size must be a finite fraction strictly between 0 and 1") from exc
    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("Native test_size must be a finite fraction strictly between 0 and 1")
    if split == "row" and groups is not None:
        raise ValueError("groups must be omitted for split='row'")
    if split == "group":
        if (not isinstance(groups, (list, tuple)) or len(groups) != dataset.n_samples
                or any(not isinstance(group, str) or not group.strip() for group in groups)):
            raise ValueError("groups must be a list/tuple of nonempty string labels, one per Dataset row")
        groups = list(groups)
        if len(set(groups)) < 2:
            raise ValueError("Group splitting requires at least two distinct caller-supplied groups")

    keys = [] if metadata_keys is None else names(metadata_keys, "metadata_keys", allow_empty=True)

    def snapshot_json(value, context, active):
        # Exact JSON-native types avoid lossy coercion (e.g. tuple to list or
        # non-string dictionary keys) and do not serialize arbitrary objects.
        if value is None or type(value) in (bool, str, int):
            return value
        if type(value) is float:
            if np.isfinite(value):
                return value
            raise ValueError(f"{context}: selected metadata must contain finite floats")
        if type(value) not in (list, dict):
            raise ValueError(f"{context}: selected metadata must contain only JSON-native values")
        identity = id(value)
        if identity in active:
            raise ValueError(f"{context}: selected metadata must not contain cycles")
        active.add(identity)
        try:
            if type(value) is list:
                return [snapshot_json(item, f"{context}[{index}]", active)
                        for index, item in enumerate(value)]
            if any(type(key) is not str for key in value):
                raise ValueError(f"{context}: selected metadata dictionary keys must be strings")
            return {key: snapshot_json(item, f"{context}[{key!r}]", active)
                    for key, item in value.items()}
        finally:
            active.remove(identity)

    rows = []
    for index, sample in enumerate(dataset.samples):
        sample_id = getattr(sample, "sample_id", None)
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"Dataset row {index}: sample_id must be a nonempty string")
        row = {"row_index": index, "sample_id": sample_id}
        if keys:
            context = f"sample {sample_id!r} (row {index})"
            metadata = getattr(sample, "metadata", None)
            if not isinstance(metadata, Mapping):
                raise ValueError(f"{context}: selected metadata must be a mapping")
            missing_keys = [key for key in keys if key not in metadata]
            if missing_keys:
                raise ValueError(f"{context}: missing selected metadata keys: {missing_keys}")
            try:
                row["metadata"] = {key: snapshot_json(metadata[key], f"{context}, metadata {key!r}", set())
                                   for key in keys}
            except RecursionError as exc:
                raise ValueError(f"{context}: selected metadata nesting is too deep") from exc
        rows.append(row)

    # A temporary view validates only the requested target, without mutating
    # the caller or accidentally validating unrelated unavailable labels.
    view = FiberNetDataset(dataset.samples, feature_names=selected, target_names=[target])
    X, y = view.features, view.labels(target)
    if dataset.n_samples < 3:
        raise ValueError("Native training requires at least one train row and two test rows for R2")

    try:
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import train_test_split, GroupShuffleSplit
        from sklearn.metrics import r2_score, mean_squared_error
    except ImportError as exc:
        raise ImportError("Native training requires scikit-learn: pip install scikit-learn") from exc

    indices = np.arange(dataset.n_samples)
    try:
        if split == "row":
            train, test = train_test_split(indices, test_size=test_size, random_state=42)
        else:
            train, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
                               .split(indices, groups=groups))
    except ValueError as exc:
        raise ValueError(f"Native {split} split cannot create a usable holdout: {exc}") from exc
    if len(train) < 1 or len(test) < 2:
        raise ValueError("Native split requires at least one train row and two test rows for R2")
    from fibernet.utils._data_validation import require_r2_observations
    require_r2_observations(y[test], "native holdout R²")
    split_record = {"method": split, "random_state": 42,
                    "train_rows": train.tolist(), "test_rows": test.tolist()}
    if split == "group":
        train_groups = {groups[index] for index in train}
        test_groups = {groups[index] for index in test}
        if train_groups & test_groups:
            raise ValueError("Native group split must not overlap caller-supplied groups")
        split_record["groups"] = groups
    training_data = {"source_kind": "FiberNetDataset", "rows": rows,
                     "metadata_keys": keys, "split": split_record}
    # Check representability before fitting/saving; this is not schema or unit validation.
    json.dumps(training_data, allow_nan=False)

    if model_type == "rf":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    elif model_type == "lr":
        model = LinearRegression()
    elif model_type == "xgb":
        model = _new_xgb_regressor()
    else:
        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X[train], y[train])
    predictions = model.predict(X[test])
    if model_type == "xgb":
        predictions = _xgb_point_predictions(predictions, len(test))
    r2 = float(r2_score(y[test], predictions, force_finite=False))
    rmse = float(np.sqrt(mean_squared_error(y[test], predictions)))
    if not np.isfinite([r2, rmse]).all():
        raise ValueError("native holdout metrics are not finite")
    metrics = {"r2": r2, "rmse": rmse, "n_samples": dataset.n_samples,
               "features": selected, "target": target, "training_data": training_data}
    print(f"OK: R^2={r2:.3f}, RMSE={rmse:.2e}, samples={dataset.n_samples}")
    if save_path:
        _save_model_artifact(save_path, {"model": model, "features": selected,
                                      "metrics": metrics, "artifact_version": 1,
                                      "target": target})
        print(f"OK: Model saved to {save_path}")
    return metrics


def _new_xgb_regressor():
    """Import the optional scalar CPU backend only when explicitly selected."""
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "model_type='xgb' requires optional XGBoost; install a compatible "
            "xgboost or xgboost-cpu package in your environment"
        ) from exc
    return XGBRegressor(
        objective="reg:squarederror", tree_method="hist", device="cpu",
        n_estimators=32, max_depth=3, learning_rate=0.1,
        n_jobs=1, random_state=42, verbosity=0,
    )


def _xgb_point_predictions(raw, n_rows):
    """Reject missing/distribution outputs before scalar point scoring."""
    if np.ma.isMaskedArray(raw):
        raise ValueError("XGBoost predictions must not be a MaskedArray")
    values = np.asarray(raw)
    if values.shape != (n_rows,) or values.dtype.kind not in "iuf":
        raise ValueError("XGBoost predictions must be a real scalar vector of shape (n_rows,)")
    if not np.isfinite(values).all():
        raise ValueError("XGBoost predictions must be finite")
    return values


def _model_save_overwrites_csv(csv_path, save_path):
    """Distinguish lookup aliases from separately replaceable hardlink entries."""
    import os

    source = Path(os.fsdecode(csv_path)).resolve()
    destination = Path(os.fsdecode(save_path)).resolve()
    # Compare exact spellings: WindowsPath equality folds case even on a
    # case-sensitive directory that can contain distinct case-only hardlinks.
    if str(source) == str(destination):
        return True
    try:
        same_file = source.samefile(destination)
    except FileNotFoundError:
        return False
    if not same_file or not source.parent.samefile(destination.parent):
        return False
    names = {source.name, destination.name}
    if len(names) == 1:
        return True  # The same entry through differently spelled parent paths.
    # Do not guess filesystem case/Unicode rules. Only two actual, exact entry
    # names establish separate hardlinks. Ambiguity or scan errors fail closed.
    with os.scandir(source.parent) as entries:
        for entry in entries:
            names.discard(entry.name)
            if not names:
                return False
    return True


def _save_model_artifact(path, artifact):
    """Publish one fully closed pickle; preserve old bytes on ordinary failure.

    Only ordinary rwx bits survive replacement, not inode/owner/ACL metadata.
    No parent creation, crash durability, or concurrent-writer guarantees.
    """
    import logging
    import os
    import pickle
    import stat
    import tempfile
    import warnings

    out = Path(os.fsdecode(path))
    try:
        info = out.lstat()
    except FileNotFoundError:
        mode = 0o600
    else:
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Model destination must be a regular file, not a "
                             f"symlink or nonregular target: {out}")
        mode = stat.S_IMODE(info.st_mode)
        if mode & 0o7000:
            raise ValueError(f"Model destination has unsupported special mode bits: {out}")

    fd, temporary = tempfile.mkstemp(prefix=f".{out.name}.save-", dir=out.parent)
    try:
        handle = os.fdopen(fd, "wb")
        fd = None  # The handle now owns this descriptor, including on close failure.
        with handle:
            pickle.dump(artifact, handle)
        # Never chmod the original target or unrelated files.
        os.chmod(temporary, mode)
        os.replace(temporary, out)
    finally:
        cleanup_errors = []
        if fd is not None:  # fdopen itself failed before assuming ownership.
            try:
                os.close(fd)
            except Exception as exc:
                cleanup_errors.append(exc)
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass  # Successful replacement already consumed the stage.
        except Exception as exc:
            cleanup_errors.append(exc)
        if cleanup_errors:
            message = (f"Model artifact cleanup failed; private temporary data may "
                       f"remain at {temporary}: {cleanup_errors!r}. "
                       "The save outcome is unchanged.")
            try:
                warnings.warn(message, RuntimeWarning, stacklevel=3)
            except Exception:
                # Warnings-as-errors or a broken handler cannot mask the outcome.
                try:
                    logging.getLogger(__name__).warning(message)
                except Exception:
                    pass


def predict_named(artifact, data, *, extra_columns="error"):
    """Predict from named rows using an already-loaded, trusted artifact dict.

    Accept a DataFrame, a mapping, or a nonempty list/tuple of mappings. Stored
    feature order is authoritative; extra columns reject unless explicitly
    ignored. Selected values must be finite real numbers (including booleans).
    No deserialization, imputation, text coercion, or unit/schema checks occur.
    Return JSON-ready predictions, target, features and named-column validation.
    Legacy unversioned artifacts may use feature_names and omit target; envelope
    version 1 requires features and target. If both name keys exist they must agree.
    """
    from collections.abc import Mapping
    from numbers import Real

    if not isinstance(artifact, dict):
        raise ValueError("artifact must be an already-loaded trusted dictionary")
    if not isinstance(extra_columns, str) or extra_columns not in ("error", "ignore"):
        raise ValueError("extra_columns must be 'error' or 'ignore'")

    def names_valid(names):
        return (all(isinstance(name, str) and name.strip() for name in names)
                and len(set(names)) == len(names))

    from fibernet.utils._data_validation import validate_feature_names
    features = artifact.get("features")
    alias = artifact.get("feature_names")
    if features is None and "artifact_version" not in artifact:
        features = alias
    if not isinstance(features, list) or not features or not names_valid(features):
        raise ValueError("artifact features must be a nonempty unique list of nonempty string names")
    if "feature_names" in artifact and validate_feature_names(alias) != tuple(features):
        raise ValueError("artifact features and feature_names conflict")
    features = list(features)
    if "artifact_version" in artifact:
        version = artifact["artifact_version"]
        if type(version) is not int or version != 1:
            raise ValueError("Unsupported artifact_version; expected integer 1")
        if "target" not in artifact or artifact["target"] is None:
            raise ValueError("artifact version 1 requires a target name")
    target = artifact.get("target")
    if target is not None and (not isinstance(target, str) or not target.strip()
                               or target in features):
        raise ValueError("artifact target must be a nonempty name distinct from features")
    model = artifact.get("model")
    if not callable(getattr(model, "predict", None)):
        raise ValueError("artifact model must have callable predict")

    declared = getattr(model, "_fibernet_feature_names", None)
    if declared is not None and validate_feature_names(declared) != tuple(features):
        raise ValueError("artifact features conflict with fitted predictor column order")
    native_names = getattr(model, "feature_names_in_", None)
    if native_names is not None and validate_feature_names(list(native_names)) != tuple(features):
        raise ValueError("artifact features conflict with fitted estimator column names")
    count = getattr(model, "n_features_in_", None)
    if isinstance(count, (int, np.integer)) and len(features) != count:
        raise ValueError("artifact features length does not match fitted predictor")

    if isinstance(data, Mapping):
        records = [data]
    elif isinstance(data, (list, tuple)):
        records = data
    else:
        # pandas is optional for named records and is never imported at module load.
        try:
            import pandas as pd
        except ImportError:
            pd = None
        if pd is None or not isinstance(data, pd.DataFrame):
            raise ValueError("data must be a DataFrame or named mapping records; arrays are unsupported")
        columns = list(data.columns)
        if not names_valid(columns):
            raise ValueError("input column names must be unique nonempty strings")
        records = data.to_dict(orient="records")
    if not records:
        raise ValueError("data must contain at least one row")

    def finite_real(value):
        if np.ma.is_masked(value) or not isinstance(value, (Real, np.bool_)):
            raise ValueError("Selected values and predictions must be finite real numbers")
        try:
            converted = float(value)
        except (OverflowError, ValueError, TypeError) as exc:
            raise ValueError("Numeric values must be representable as finite real numbers") from exc
        if not np.isfinite(converted):
            raise ValueError("Selected values and predictions must be finite real numbers")
        return converted

    rows = []
    selected = set(features)
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("Every input row must be a named mapping")
        names = list(record.keys())
        if not names_valid(names):
            raise ValueError("input column names must be unique nonempty strings")
        missing = selected - set(names)
        if missing:
            raise ValueError(f"Missing feature columns: {sorted(missing)}")
        extras = set(names) - selected
        if extras and extra_columns == "error":
            raise ValueError(f"Unexpected extra columns: {sorted(extras)}")
        rows.append([finite_real(record[name]) for name in features])
    matrix = np.asarray(rows, dtype=float)
    raw_output = model.predict(matrix)
    # np.asarray discards MaskedArray masks, which could expose missing values
    # as apparently valid predictions. Reject active masks before conversion.
    if np.ma.is_masked(raw_output):
        raise ValueError("model.predict must not return masked predictions")
    output = np.asarray(raw_output)
    if output.shape != (len(rows),):
        raise ValueError("model.predict must return a single-target vector of shape (n_rows,)")
    predictions = [finite_real(value) for value in output]
    return {"predictions": predictions, "target": target, "features": features,
            "validation": "named_columns_only"}


def train_rl(
    env_config: Optional[Dict] = None,
    n_episodes: int = 100,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """随机策略 rollout 基线入口，不进行策略学习；当前内置环境不可用。

    此历史名称下的函数每一步独立采样随机动作，不训练或返回策略模型。
    当前 FiberNetworkEnv 所需的等效模量 E* 和泊松比 ν* 不在 spring-dynamics
    SimResult 的物理合同中，因此所有配置都会在求解前抛出 NotImplementedError，
    不生成奖励统计。安装可选依赖或修改目标值不能启用这条路线。

    实际策略训练请使用 ``from fibernet import train_policy``
    （与 ``from fibernet.rl import train_rl`` 为同一训练器），并传入适用的、
    由调用方管理的 Gymnasium/SB3 环境。两者的参数、返回值和保存语义不同；
    策略训练器也不会自动提供物理评价器。

    Parameters
    ----------
    env_config : dict, optional
        历史环境配置；当前所有 E*/ν* 目标均不受支持。
    n_episodes : int
        随机策略采样回合数，必须为正整数，不能是布尔值。
    save_path : str, optional
        奖励统计 JSON 文件路径，不是模型文件或检查点目录。
        环境或回合失败时不写入统计，也不报告成功。统计先写入同目录临时文件，
        成功关闭后再原子替换目标；写入失败保留原文件，不保证断电持久性。

    Returns
    -------
    dict
        保留的统计格式：n_episodes、final_reward、mean_reward、max_reward。
        final_reward 是最后一次随机回合的奖励，不是训练后的策略评估结果。
        当前内置环境不可用，因此正常调用不会返回这份统计。

    Raises
    ------
    ValueError
        n_episodes 不是正整数，或回合奖励不是有限实数。
    NotImplementedError
        内置环境不支持所需的 E*/ν* 物理评价。
    RuntimeError
        环境通过 info.error 报告失败。原始执行异常保持原样抛出。
    """
    import math
    from numbers import Integral, Real

    if (isinstance(n_episodes, (bool, np.bool_)) or
            not isinstance(n_episodes, Integral) or n_episodes <= 0):
        raise ValueError("n_episodes must be a positive integer, not a boolean")
    n_episodes = int(n_episodes)

    from fibernet.sim.rl_env import FiberNetworkEnv

    env = FiberNetworkEnv(**(env_config or {}))
    primary_error = None
    try:
        rewards = []
        for ep in range(n_episodes):
            obs, info = env.reset()
            if "error" in info:
                raise RuntimeError(f"Rollout reset failed: {info['error']}")
            total_reward = 0.0
            done = False

            while not done:
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                if "error" in info:
                    raise RuntimeError(f"Rollout step failed: {info['error']}")
                if (isinstance(reward, (bool, np.bool_)) or
                        not isinstance(reward, Real) or not math.isfinite(reward)):
                    raise ValueError("Rollout reward must be a finite real number")
                total_reward += float(reward)
                if not math.isfinite(total_reward):
                    raise ValueError("Total rollout reward must remain finite")
                done = terminated or truncated

            rewards.append(total_reward)

        stats = {
            "n_episodes": n_episodes,
            "final_reward": rewards[-1],
            "mean_reward": math.fsum(value / n_episodes for value in rewards),
            "max_reward": max(rewards),
        }
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        try:
            env.close()
        except BaseException as close_error:
            if primary_error is None:
                raise
            # Preserve the execution exception and its original cause. Python
            # 3.11+ also retains the secondary cleanup failure as a note.
            if hasattr(primary_error, "add_note"):
                primary_error.add_note(f"Environment cleanup also failed: {close_error}")

    # Close successfully before publishing any statistics or success message.
    if save_path:
        import os
        import stat
        import tempfile
        import warnings

        destination = Path(save_path)
        try:
            info = destination.lstat()
        except FileNotFoundError:
            mode = 0o600
        else:
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Statistics destination must be a regular file, not a symlink or nonregular target")
            mode = stat.S_IMODE(info.st_mode)
            if mode & 0o7000:
                raise ValueError("Statistics destination has unsupported special mode bits")
        fd, name = tempfile.mkstemp(prefix=f".{destination.name}.rollout-",
                                    dir=destination.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                fd = None  # The stream owns the descriptor, including on failure.
                json.dump(stats, stream, indent=2, allow_nan=False)
            # Serialization, buffered writes and close must all succeed before
            # replacing an existing result. This does not promise crash durability.
            os.chmod(temporary, mode)
            os.replace(temporary, destination)
        finally:
            for cleanup in ((lambda: os.close(fd)) if fd is not None else None,
                            lambda: temporary.unlink(missing_ok=True)):
                if cleanup is None:
                    continue
                try:
                    cleanup()
                except Exception as exc:
                    try:
                        warnings.warn(f"Statistics cleanup failed for owned temporary {temporary}: {exc!r}; "
                                      "the save outcome is unchanged", RuntimeWarning, stacklevel=2)
                    except Exception:
                        pass  # Do not mask a save failure or a completed replace.
        print(f"OK: Stats saved to {save_path}")

    print(f"OK: Mean reward: {stats['mean_reward']:.2f}, Max: {stats['max_reward']:.2f}")
    return stats

_BATCH_BINDING_SCHEMA = "fibernet-batch-run-1"
_BATCH_SOURCE_RECIPE = "fibernet-batch-source-1"
_BATCH_SOURCE_FILES = (
    "fibernet/easy.py", "fibernet/_json.py", "fibernet/sim/accelerated.py",
    "fibernet/sim/_taichi_geometry.py",
    "fibernet/core/structure_graph.py", "fibernet/core/material.py",
)


def _batch_canonical_json(value):
    """The v1 binding encoding; never accept nonfinite or repr-based values."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _batch_value_sha256(value):
    import hashlib
    return hashlib.sha256(_batch_canonical_json(value).encode("utf-8")).hexdigest()


def _batch_parameters(mode, backend, target_stretch, stiffness, damping,
                      num_steps, save_interval, geometry_policy="reject_internal_points"):
    """Normalize only supported scalar types and the solver's effective None."""
    from numbers import Integral, Real
    import math

    parameters = {"mode": mode, "backend": backend, "auto_steps": False,
                  "geometry_policy": _validate_geometry_policy(geometry_policy)}
    for name, value in (("target_stretch", target_stretch),
                        ("stiffness", stiffness), ("damping", damping)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite real scalar")
        try:
            scalar = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite real scalar") from exc
        if not math.isfinite(scalar):
            raise ValueError(f"{name} must be a finite real scalar")
        parameters[name] = scalar
    for name, value in (("num_steps", 5000 if num_steps is None else num_steps),
                        ("save_interval", save_interval)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                or value <= 0):
            raise ValueError(f"{name} must be a positive integer")
        parameters[name] = int(value)
    return parameters


def _batch_input_sha256(path):
    """Bounded-memory preflight: do not retain an entire directory's bytes."""
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _batch_implementation_binding():
    """Conservative source recipe; inspect distribution metadata, never engines."""
    from importlib import metadata
    import platform

    root = Path(__file__).resolve().parent.parent
    try:
        sources = {name: _batch_input_sha256(root / name)
                   for name in _BATCH_SOURCE_FILES}
    except OSError as exc:
        raise ValueError("Batch implementation source unavailable; cannot verify resume") from exc

    def distribution_version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None  # Explicitly absent distribution; not an invented version.

    return {"recipe": _BATCH_SOURCE_RECIPE, "sources": sources,
            "runtime": {"python": platform.python_version(),
                        "numpy": distribution_version("numpy"),
                        "taichi": distribution_version("taichi")}}


def _batch_binding(input_sha256, parameters, implementation):
    return {"schema": _BATCH_BINDING_SCHEMA, "input_sha256": input_sha256,
            "parameters": parameters,
            "parameters_sha256": _batch_value_sha256(parameters),
            "implementation": implementation,
            "implementation_sha256": _batch_value_sha256(implementation)}


def _batch_validate_binding(raw, filename, parameters, implementation):
    """Validate the complete v1 envelope, then compare this invocation's run."""
    import re

    def fail(reason):
        raise ValueError(f"CSV run binding for {filename!r}: {reason}; "
                         "choose a fresh output directory")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate binding key")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError("nonfinite binding number")

    try:
        saved = json.loads(raw, object_pairs_hook=unique_object,
                           parse_constant=reject_constant)
        if (not isinstance(saved, dict) or set(saved) != {
                "schema", "input_sha256", "parameters", "parameters_sha256",
                "implementation", "implementation_sha256"}):
            fail("missing or malformed binding")
        if saved["schema"] != _BATCH_BINDING_SCHEMA:
            fail("unsupported binding schema")
        for key in ("input_sha256", "parameters_sha256", "implementation_sha256"):
            if not isinstance(saved[key], str) or not re.fullmatch(r"[0-9a-f]{64}", saved[key]):
                fail(f"invalid {key}")
        for key in ("parameters", "implementation"):
            if not isinstance(saved[key], dict):
                fail(f"malformed {key}")
            if _batch_value_sha256(saved[key]) != saved[key + "_sha256"]:
                fail(f"inconsistent {key} digest")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("CSV run binding for "):
            raise
        fail("missing or malformed binding")
    # Canonical comparison distinguishes booleans, integers and other JSON types.
    if _batch_canonical_json(saved["parameters"]) != _batch_canonical_json(parameters):
        fail("parameters mismatch")
    if _batch_canonical_json(saved["implementation"]) != _batch_canonical_json(implementation):
        fail("implementation mismatch")
    return saved


def _batch_graph_from_bytes(raw):
    """Match load_json's default text decoding, parsing the captured bytes only."""
    import io
    with io.TextIOWrapper(io.BytesIO(raw)) as stream:
        return StructureGraph._from_json_record(
            json.load(stream, object_pairs_hook=_unique_json_object_pairs))



def _batch_saved_sim_result(raw):
    """Recognize the native batch result shape without rejecting explicit graphs."""
    import io
    try:
        with io.TextIOWrapper(io.BytesIO(raw)) as stream:
            value = json.load(stream, object_pairs_hook=_unique_json_object_pairs)
    except (ValueError, RecursionError):
        return False  # ordinary malformed input keeps its existing failure handling
    if type(value) is not dict or {'version', 'nodes', 'edges'} & value.keys():
        return False
    return (value.get('mode') in ('dynamics', 'stretch')
            and all(type(value.get(k)) is int and value[k] >= 0
                    for k in ('n_nodes', 'n_edges'))
            and all(type(value.get(k)) in (int, float)
                    for k in ('energy', 'time_seconds', 'max_force', 'max_stretch',
                              'mean_stretch', 'std_stretch', 'max_displacement')))


def batch_simulate_from_json(
    json_dir: str,
    output_dir: str = "simulation_results",
    mode: str = "stretch",
    target_stretch: float = 1.5,
    stiffness: float = 1e5,
    damping: float = 0.3,
    num_steps: int = 1000,
    save_interval: int = 200,
    backend: str = "spring",
    *,
    geometry_policy: str = "reject_internal_points",
) -> str:
    """Batch simulate structures from JSON files.
    
    Reads all .json files in json_dir, simulates each, and saves results.
    
    Parameters
    ----------
    json_dir : str
        Directory containing StructureGraph JSON files.
    output_dir : str
        Directory to save results (CSV + individual JSON results).
    mode : str
        Simulation mode: "stretch".
    target_stretch : float
        Target stretch ratio for stretch mode.
    stiffness : float
        Force-like axial rigidity k in F = k * strain for the spring backend.
    damping : float
        Legacy metadata-only value; does not change the simulation. This batch
        wrapper forwards its default 0.3 explicitly, so an executed case can emit
        the compatibility warning even when damping is omitted. Active numerical
        dissipation retains stretch_test's existing dynamics dashpot/drag defaults;
        use the direct dynamics interface to control dashpot/drag.
    num_steps : int
        Number of simulation steps.
    save_interval : int
        Save trajectory every N steps.
    backend : str
        Simulation backend: "spring" (TaichiEngine).
    geometry_policy : str, keyword-only
        "reject_internal_points" (default) records a per-file failure for
        nonempty edge-owned points. Explicit "endpoint_chord" ignores those
        points mechanically without changing the graph. Invalid policies fail
        before provider construction or output writes.
    
    Tied automatic percentile grips are not admitted for batch results.
    Such cases, and missing stretch protocol metadata, are recorded as
    failures without writing a result JSON. Use direct dynamics with
    explicit fixed_nodes and displacement_schedule for those fixtures.
    A new output directory is required when restarting a previous run
    across this source-bound contract change.

    Returns
    -------
    str
        Path to the output CSV file.
    
    Examples
    --------
    >>> from fibernet import batch_simulate_from_json
    >>> csv_path = batch_simulate_from_json(
    ...     "my_structures/",
    ...     output_dir="results/",
    ...     mode="stretch",
    ...     target_stretch=1.5,
    ... )
    >>> print(f"Results saved to {csv_path}")
    
    Notes
    -----
    - Reads native StructureGraph JSON files with explicit nodes and edges arrays.
    - Saves trajectory data for visualization
    - Resume requires matching input bytes, effective parameters and implementation
      identity recorded in the reserved CSV run_binding column. Legacy unbound
      rows and mismatches raise ValueError; use a fresh output directory.
    - Output CSV uses a union schema: filename, n_nodes, n_edges, max_force,
      max_stretch, mean_stretch, std_stretch, time_seconds, success, error,
      run_binding, plus any existing columns. Missing values are blank.
    - Resume retains all existing rows, including failures, and skips their files.
      Existing CSV success values must be "True" or "False".
    - Each CSV checkpoint is replaced atomically after serialization succeeds.
      Malformed existing CSV files raise ValueError and are left unchanged.
    - Result and CSV output paths must not alias any input JSON path, including
      through symbolic or hard links. This preflight rejects collisions before
      simulation but is not atomic with later writes. Concurrent changes to
      input or output paths, links, or directories are unsupported.
    - Inputs must remain unchanged during a call. Preflight streams file hashes;
      pending files are captured one at a time, rechecked and parsed from those
      exact bytes. Concurrent input modification is unsupported.
    - Keep input and output directories separate when a current or resumed
      case's result path aliases an input JSON, including recorded failures.
    - If a prior successful source was removed, its saved result must not
      reenter as a new graph. A recognizable result at that prior output path
      is refused before solving; a valid graph with that name is not filtered.
    - A matching hit reuses the CSV outcome; it does not verify result JSON files
      or make result JSON and CSV publication a single transaction.
    """
    import csv
    import os
    import tempfile
    from pathlib import Path

    if backend != "spring":
        raise ValueError(f"Unsupported backend: {backend!r}; expected 'spring'")
    if mode != "stretch":
        raise ValueError(f"Unsupported mode: {mode!r}; expected 'stretch'")
    parameters = _batch_parameters(mode, backend, target_stretch, stiffness,
                                   damping, num_steps, save_interval, geometry_policy)

    json_path = Path(json_dir)
    output_path = Path(output_dir)
    csv_file = output_path / "simulation_results.csv"
    fieldnames = [
        "filename", "n_nodes", "n_edges", "max_force", "max_stretch",
        "mean_stretch", "std_stretch", "time_seconds", "success", "error",
        "run_binding",
    ]
    results = []
    existing = set()
    if csv_file.exists():
        try:
            with csv_file.open(newline="", encoding="utf-8") as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, [])
                if (not header or any(not name.strip() for name in header)
                        or len(set(header)) != len(header)
                        or not {"filename", "success"}.issubset(header)):
                    raise ValueError("Invalid existing CSV header")
                fieldnames.extend(name for name in header if name not in fieldnames)
                for values in reader:
                    if len(values) != len(header):
                        raise ValueError("Invalid existing CSV row width")
                    row = dict(zip(header, values))
                    fname = row["filename"]
                    if not fname.strip() or fname in existing:
                        raise ValueError("Invalid or duplicate filename in existing CSV")
                    if row["success"] not in ("True", "False"):
                        raise ValueError("Invalid success value in existing CSV")
                    existing.add(fname)
                    results.append(row)
        except (csv.Error, UnicodeError) as exc:
            raise ValueError(f"Invalid existing CSV: {exc}") from exc

    json_files = sorted(json_path.glob("*.json"))
    if json_files or results:
        implementation = _batch_implementation_binding()
        bindings = {row["filename"]: _batch_validate_binding(
            row.get("run_binding", ""), row["filename"], parameters, implementation)
            for row in results}
    if not json_files:
        print(f"No JSON files found in {json_dir}")
        return ""

    print(f"Found {len(json_files)} JSON files in {json_dir}")
    # Keep only digests, not the whole input directory in memory. All overlapping
    # filenames are checked before constructing the engine or processing a new file.
    input_hashes = {path.name: _batch_input_sha256(path) for path in json_files}
    pending = []
    for json_file in json_files:
        if json_file.name in existing:
            if input_hashes[json_file.name] != bindings[json_file.name]["input_sha256"]:
                raise ValueError(f"CSV run binding for {json_file.name!r}: input bytes mismatch; "
                                 "choose a fresh output directory")
            print(f"  [{json_file.name}] Already simulated, skipping")
        else:
            pending.append(json_file)
    # A result name such as a_result.json can itself be another source file.
    # Check the complete input set before any simulation or output write, not
    # just the current file: atomic result replacement would still destroy that
    # source pathname. Resolve symlinks and detect existing hard-link aliases.
    input_paths = {path.resolve(): path for path in json_files}
    input_ids = {}
    for path in json_files:
        st = path.stat()
        if st.st_ino:
            input_ids[(st.st_dev, st.st_ino)] = path
    # Skipped successes and failures can already own a result path. Reserve
    # outputs only for currently present inputs, not deleted historical files.
    outputs = [csv_file] + [output_path / f"{path.stem}_result.json" for path in json_files]
    def alias_input(destination):
        source = input_paths.get(destination.resolve())
        if source is None:
            try:
                st = destination.stat()
            except FileNotFoundError:
                pass
            else:
                if st.st_ino:
                    source = input_ids.get((st.st_dev, st.st_ino))
        return source

    for destination in outputs:
        source = alias_input(destination)
        if source is not None:
            raise ValueError(f"Batch output {destination} aliases input {source}; "
                             "keep input and output directories separate")

    # Historical successes own their destinations even after their source
    # leaves the input folder. Compare paths and existing file identities
    # before any engine construction or write. normcase conservatively handles
    # Windows directory names which differ only by case, including absent files.
    target_paths, target_ids = {}, {}
    def reserve_result(name, destination):
        key = os.path.normcase(str(destination.resolve()))
        previous = target_paths.get(key)
        try:
            st = destination.stat()
        except FileNotFoundError:
            identity = None
        else:
            identity = (st.st_dev, st.st_ino) if st.st_ino else None
        if previous is None and identity is not None:
            previous = target_ids.get(identity)
        if previous is not None and previous != name:
            raise ValueError(f"Batch result path collision between {previous!r} and {name!r}; "
                             "choose a separate output directory")
        target_paths[key] = name
        if identity is not None:
            target_ids[identity] = name

    for row in results:
        if row["success"] == "True":
            name = row["filename"]
            reserve_result(name, output_path / f"{Path(name).stem}_result.json")
    for source in pending:
        reserve_result(source.name, output_path / f"{source.stem}_result.json")

    if not pending:
        return str(csv_file)

    # Only inspect an input with a bound predecessor's result-path identity,
    # never an arbitrary suffix match. Keep at most one candidate's bytes.
    import hashlib
    pending_set = set(pending)
    examined = set()
    for row in results:
        name = row["filename"]
        if row["success"] != "True" or name in input_hashes:
            continue
        destination = output_path / f"{Path(name).stem}_result.json"
        try:
            source = alias_input(destination)
        except (OSError, RuntimeError):
            # Historical paths not established as active inputs are inert.
            continue
        if source not in pending_set or source in examined:
            continue
        examined.add(source)
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != input_hashes[source.name]:
            raise ValueError(f"Input {source.name!r} changed after batch preflight; "
                             "inputs must remain unchanged during the call")
        if _batch_saved_sim_result(raw):
            raise ValueError(f"Batch input {source} is a saved simulation result, not a StructureGraph; "
                             "keep input structures and saved results in separate directories")
        del raw

    engine = _taichi_engine_class()()
    output_path.mkdir(parents=True, exist_ok=True)

    def write_checkpoint():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", newline="", encoding="utf-8", dir=output_path,
                prefix=".simulation_results.", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(results)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, csv_file)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    for json_file in pending:
        fname = json_file.name
        # Abort unreadable/changed inputs outside the per-file failure handler:
        # they cannot become authenticated reusable outcomes. Earlier committed
        # rows remain committed; this is not a concurrent-writer transaction.
        raw = json_file.read_bytes()
        if hashlib.sha256(raw).hexdigest() != input_hashes[fname]:
            raise ValueError(f"Input {fname!r} changed after batch preflight; "
                             "inputs must remain unchanged during the call")
        binding = _batch_canonical_json(_batch_binding(input_hashes[fname],
                                                       parameters, implementation))
        g = r = None
        try:
            g = _batch_graph_from_bytes(raw)
            _preflight_taichi_geometry(g, geometry_policy=geometry_policy)
            r = engine.stretch_test(
                g,
                target_stretch=target_stretch,
                stiffness=stiffness,
                damping=damping,
                num_steps=num_steps,
                save_interval=save_interval,
                auto_steps=False,
                geometry_policy=geometry_policy,
            )
            metadata = getattr(r, "metadata", None)
            protocol = metadata.get("stretch_protocol") if isinstance(metadata, dict) else None
            if not isinstance(protocol, dict) or protocol.get("partial_boundary_ties") != []:
                raise ValueError(
                    "batch simulation requires unambiguous automatic spring grips "
                    "and recorded stretch_protocol; use direct dynamics with explicit "
                    "fixed_nodes and displacement_schedule for tied structures"
                )
            row = {
                "filename": fname,
                "n_nodes": g.num_nodes,
                "n_edges": g.num_edges,
                "max_force": float(r.max_force),
                "max_stretch": float(r.max_stretch),
                "mean_stretch": float(r.mean_stretch),
                "std_stretch": float(r.std_stretch),
                "time_seconds": float(r.time_seconds),
                "success": True,
            }
            r.save(str(output_path / f"{json_file.stem}_result.json"), detailed=True)
            print(f"  [{fname}] max_force={r.max_force:.0f}, stretch={r.max_stretch:.3f}")
        except Exception as e:
            row = {"filename": fname, "success": False, "error": str(e)}
            print(f"  [{fname}] FAILED: {e}")
        finally:
            # Retain at most one parsed graph/result, including failed cases.
            g = r = None
            del raw
        row["run_binding"] = binding
        results.append(row)
        # Persistence failures propagate; they are not simulation failures.
        write_checkpoint()

    ok = sum(row["success"] in (True, "True") for row in results)
    print(f"\nOK: Simulated {ok}/{len(results)} successfully")
    print(f"  Results: {csv_file}")
    return str(csv_file)


def __getattr__(name):
    # Preserve historical aliases; propagate the owning implementation's error.
    if name in _LAZY_EXPORTS:
        from importlib import import_module
        value = getattr(import_module(_LAZY_EXPORTS[name]),
                        "train_rl" if name == "train_policy" else name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


# Preserve the historical wildcard surface, including incidental public imports.
# A wildcard explicitly requests the renderers; importing this module does not.
__all__ = [name for name in globals() if not name.startswith("_")]
# Retain the original wildcard order as well as its public names.
_index = __all__.index("pattern_3d") + 1
__all__[_index:_index] = ["TaichiEngine", "SimResult"]
del _index
__all__ += ["render_graph", "render_deformation", "train_policy"]
