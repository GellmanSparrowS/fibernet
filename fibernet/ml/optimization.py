"""
Multi-Objective Optimization for FiberNet Structure Design.

Implements:
- MultiObjectiveOptimizer: Optuna-based multi-objective optimization
- NSGA2Optimizer: NSGA-II via pymoo (optional)
- ParetoAnalysis: Analyze and visualize Pareto fronts
- StructureSweeper: Systematic parameter sweeps with checkpoint

Examples
--------
>>> from fibernet.ml.optimization import MultiObjectiveOptimizer, ParetoAnalysis
>>> optimizer = MultiObjectiveOptimizer(
...     objective_fn=lambda params: (-params["max_force"], params["mean_stretch"]),
...     param_space={"grid_x": (2, 6), "n_internal": (0, 5), "damping": (0.1, 0.9)},
...     n_objectives=2,
... )
>>> result = optimizer.optimize(n_trials=50)
>>> pareto = ParetoAnalysis(result)
>>> pareto.front()  # Pareto-optimal solutions
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from ._objective_contract import finite_scalar, objective_row, hypervolume_max


# ======================================================================
# Multi-Objective Optimizer (Optuna)
# ======================================================================

class MultiObjectiveOptimizer:
    """Optuna-based multi-objective optimization for structure design.

    Parameters
    ----------
    objective_fn : callable
        Function(params: dict) -> tuple of objectives to minimize.
        For maximization, return negative values.
    param_space : dict
        Parameter space. Keys: names, Values: (low, high) for continuous/int,
        or list for categorical.
    n_objectives : int
        Number of objectives.
    study_name : str, optional
        Study name for persistence.
    storage : str, optional
        Optuna storage URL.
    seed : int
        Random seed.

    Examples
    --------
    >>> opt = MultiObjectiveOptimizer(
    ...     objective_fn=lambda p: (p["x"]**2, (p["x"]-2)**2),
    ...     param_space={"x": (0, 3)},
    ...     n_objectives=2,
    ... )
    >>> result = opt.optimize(n_trials=30)
    >>> print(f"Pareto front: {len(result['pareto_front'])} solutions")
    """

    def __init__(
        self,
        objective_fn: Callable,
        param_space: Dict[str, Any],
        n_objectives: int = 2,
        study_name: Optional[str] = None,
        storage: Optional[str] = None,
        seed: int = 42,
    ):
        self.objective_fn = objective_fn
        self.param_space = param_space
        self.n_objectives = n_objectives
        self.study_name = study_name or "fibernet_moo"
        self.storage = storage
        self.seed = seed

    def optimize(
        self,
        n_trials: int = 50,
        timeout: Optional[int] = None,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Run multi-objective optimization.

        Parameters
        ----------
        n_trials : int
            Number of optimization trials.
        timeout : int, optional
            Timeout in seconds.
        verbose : bool
            Print progress.

        Returns
        -------
        dict
            Keys: pareto_front, all_trials, study, n_trials.
        """
        try:
            import optuna
        except ImportError:
            raise ImportError("Optuna required: pip install optuna")

        if not verbose:
            optuna.logging.set_verbosity(optuna.logging.WARNING)

        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            directions=["minimize"] * self.n_objectives,
            sampler=optuna.samplers.NSGAIISampler(seed=self.seed),
            load_if_exists=True,
        )

        def objective(trial):
            params = self._suggest_params(trial)
            values = self.objective_fn(params)
            if not isinstance(values, (list, tuple)):
                values = [values]
            if len(values) != self.n_objectives:
                raise ValueError("objective count does not match n_objectives")
            return [finite_scalar(v) for v in values]

        study.optimize(objective, n_trials=n_trials, timeout=timeout)

        # Extract Pareto front
        pareto_trials = [t for t in study.best_trials if t.values is not None and np.isfinite(t.values).all()]
        if not pareto_trials:
            raise ValueError("no successful finite objective trials")
        pareto_front = []
        for t in pareto_trials:
            pareto_front.append({
                "params": t.params,
                "values": t.values,
                "number": t.number,
            })

        all_trials = []
        for t in study.trials:
            if t.values is not None and np.isfinite(t.values).all():
                all_trials.append({
                    "params": t.params,
                    "values": t.values,
                    "number": t.number,
                })

        if verbose:
            print(f"\nPareto front: {len(pareto_front)} solutions from {len(all_trials)} trials")
            for i, sol in enumerate(pareto_front[:5]):
                print(f"  #{i+1}: objectives={sol['values']}, params={sol['params']}")

        return {
            "pareto_front": pareto_front,
            "all_trials": all_trials,
            "study": study,
            "n_trials": len(all_trials),
        }

    def _suggest_params(self, trial) -> Dict[str, Any]:
        """Suggest parameters from space definition."""
        params = {}
        for name, spec in self.param_space.items():
            if isinstance(spec, tuple) and len(spec) == 2:
                low, high = spec
                if isinstance(low, int) and isinstance(high, int):
                    params[name] = trial.suggest_int(name, low, high)
                elif isinstance(low, float) or isinstance(high, float):
                    params[name] = trial.suggest_float(name, float(low), float(high))
                else:
                    params[name] = trial.suggest_float(name, float(low), float(high))
            elif isinstance(spec, list):
                params[name] = trial.suggest_categorical(name, spec)
            elif isinstance(spec, dict):
                # Advanced spec
                t = spec.get("type", "float")
                if t == "float":
                    params[name] = trial.suggest_float(
                        name, spec["low"], spec["high"], log=spec.get("log", False),
                    )
                elif t == "int":
                    params[name] = trial.suggest_int(name, spec["low"], spec["high"])
                elif t == "categorical":
                    params[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                raise ValueError(f"Invalid spec for {name}: {spec}")
        return params


# ======================================================================
# NSGA-II (pymoo, optional)
# ======================================================================

class NSGA2Optimizer:
    """NSGA-II optimizer using pymoo (optional dependency).

    Parameters
    ----------
    objective_fn : callable
        Function(x: np.ndarray) -> np.ndarray of objectives.
    n_var : int
        Number of decision variables.
    n_obj : int
        Number of objectives.
    xl : np.ndarray
        Lower bounds.
    xu : np.ndarray
        Upper bounds.
    seed : int
        Random seed.
    """

    def __init__(
        self,
        objective_fn: Callable,
        n_var: int,
        n_obj: int = 2,
        xl: Optional[np.ndarray] = None,
        xu: Optional[np.ndarray] = None,
        seed: int = 42,
    ):
        self.objective_fn = objective_fn
        self.n_var = n_var
        self.n_obj = n_obj
        self.xl = xl if xl is not None else np.zeros(n_var)
        self.xu = xu if xu is not None else np.ones(n_var)
        self.seed = seed

    def optimize(
        self,
        pop_size: int = 50,
        n_gen: int = 100,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Run NSGA-II optimization.

        Parameters
        ----------
        pop_size : int
            Population size.
        n_gen : int
            Number of generations.

        Returns
        -------
        dict with pareto_front, all_solutions.
        """
        try:
            from pymoo.algorithms.moo.nsga2 import NSGA2
            from pymoo.core.problem import Problem
            from pymoo.optimize import minimize
            from pymoo.termination import get_termination
        except ImportError:
            raise ImportError("pymoo required: pip install pymoo")

        owner = self
        class _FiberProblem(Problem):
            def _evaluate(self, x, out, *args, **kwargs):
                rows = []
                for xi in x:
                    values = owner.objective_fn(xi)
                    if len(values) != owner.n_obj:
                        raise ValueError("objective count does not match n_obj")
                    rows.append([finite_scalar(v) for v in values])
                out["F"] = np.asarray(rows)
        problem = _FiberProblem(n_var=self.n_var, n_obj=self.n_obj, xl=self.xl, xu=self.xu)

        algorithm = NSGA2(pop_size=pop_size)
        termination = get_termination("n_gen", n_gen)

        result = minimize(
            problem, algorithm, termination,
            seed=self.seed, verbose=verbose,
        )

        if result.F is not None:
            pareto_front = []
            for i in range(len(result.X)):
                x = result.X[i] if result.X.ndim > 1 else result.X
                pareto_front.append({
                    "x": x.tolist() if hasattr(x, "tolist") else x,
                    "objectives": result.F[i].tolist(),
                })

            return {
                "pareto_front": pareto_front,
                "n_solutions": len(pareto_front),
                "result": result,
            }
        else:
            return {"pareto_front": [], "n_solutions": 0, "result": result}


# ======================================================================
# Pareto Analysis
# ======================================================================

class ParetoAnalysis:
    """Analyze and manipulate Pareto-optimal solutions.

    Parameters
    ----------
    optimization_result : dict
        Result from MultiObjectiveOptimizer.optimize().
    """

    def __init__(self, optimization_result: Dict[str, Any]):
        self.pareto_front = optimization_result.get("pareto_front", [])
        self.all_trials = optimization_result.get("all_trials", [])
        self.rejected_trials = optimization_result.get("rejected_trials", [])

    def front(self) -> List[Dict]:
        """Get Pareto-optimal solutions."""
        return self.pareto_front

    def front_values(self) -> np.ndarray:
        """Get Pareto front objective values as array."""
        if not self.pareto_front:
            return np.array([])
        return np.array([s["values"] for s in self.pareto_front])

    def select_best(
        self,
        weights: Optional[List[float]] = None,
        method: str = "weighted_sum",
    ) -> Dict[str, Any]:
        """Select best solution from Pareto front.

        Parameters
        ----------
        weights : list of float, optional
            Objective weights (for weighted_sum). Default: uniform.
        method : str
            "weighted_sum": weighted sum of objectives
            "knee_point": solution with max curvature
            "closest_to_ideal": closest to ideal point (0, 0, ...)

        Returns
        -------
        dict
            Selected solution.
        """
        if not self.pareto_front:
            return {}

        values = self.front_values()
        n_obj = values.shape[1]

        if weights is None:
            weights = [1.0 / n_obj] * n_obj

        if method == "weighted_sum":
            scores = values @ np.array(weights)
            best_idx = np.argmin(scores)
        elif method == "knee_point":
            # Normalize to [0, 1]
            v_min = values.min(axis=0)
            v_max = values.max(axis=0)
            v_range = v_max - v_min
            v_range[v_range == 0] = 1.0
            norm_values = (values - v_min) / v_range

            if n_obj != 2:
                raise ValueError("knee_point requires exactly two objectives")
            order = np.lexsort((norm_values[:, 1], norm_values[:, 0]))
            p1, p2 = norm_values[order[0]], norm_values[order[-1]]
            line = p2 - p1
            delta = norm_values[order] - p1
            distances = np.abs(line[0] * delta[:, 1] - line[1] * delta[:, 0])
            best_idx = order[np.argmax(distances)]

        elif method == "closest_to_ideal":
            ideal = values.min(axis=0)
            distances = np.linalg.norm(values - ideal, axis=1)
            best_idx = np.argmin(distances)
        else:
            raise ValueError(f"Unknown method: {method}")

        return self.pareto_front[best_idx]

    def hypervolume(self, reference_point: Optional[List[float]] = None) -> float:
        """Compute hypervolume indicator.

        Parameters
        ----------
        reference_point : list of float, optional
            Reference point. Default: max of each objective + margin.

        Returns
        -------
        float
            Hypervolume value.
        """
        values = self.front_values()
        if len(values) == 0:
            return 0.0

        ref = None if reference_point is None else -np.asarray(reference_point, dtype=float)
        return hypervolume_max(-values, ref)

    def to_dataframe(self):
        """Convert to pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas required: pip install pandas")

        rows = []
        for sol in self.pareto_front:
            row = dict(sol.get("params", {}))
            for i, v in enumerate(sol.get("values", [])):
                row[f"objective_{i}"] = v
            rows.append(row)
        return pd.DataFrame(rows)

    def save(self, path: str):
        """Save Pareto front to JSON."""
        data = {
            "pareto_front": self.pareto_front,
            "all_trials": self.all_trials,
        }
        with open(path, "w") as fh:
            json.dump(data, fh, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> "ParetoAnalysis":
        """Load from JSON."""
        with open(path) as fh:
            data = json.load(fh)
        return cls(data)


# ======================================================================
# Structure Parameter Sweeper
# ======================================================================

class StructureSweeper:
    """Systematic parameter sweep with checkpoint/resume.

    Parameters
    ----------
    objective_fn : callable
        Function(params) -> nonempty dict of named finite real scalar metrics.
        Failed or nonfinite evaluations are recorded and retried, never completed.
    param_grid : dict
        Parameter grid. Keys: names, Values: list of JSON-compatible values.
        NumPy scalars become Python scalars; tuple values become lists.
    checkpoint_path : str, optional
        Checkpoint file for resume. Existing files require a matching checkpoint_id
        and identical parameter grid; older unverified files remain readable as JSON.
    checkpoint_id : str, optional
        Caller-defined identity for objective schema and physical model/configuration.
        Change it whenever these change.
    """

    def __init__(
        self,
        objective_fn: Callable,
        param_grid: Dict[str, List],
        checkpoint_path: Optional[str] = None,
        *,
        checkpoint_id: Optional[str] = None,
    ):
        self.objective_fn = objective_fn
        if not isinstance(param_grid, dict) or any(
                type(k) is not str or not k or k in {"_key","_error"} for k in param_grid):
            raise ValueError("parameter grid requires named, nonreserved keys")
        self.param_grid = {k: [self._json_parameter(v) for v in values]
                           for k, values in param_grid.items()}
        self._grid_choices = {k: {self._json_text(v) for v in values}
                              for k, values in self.param_grid.items()}
        if checkpoint_id is not None and (type(checkpoint_id) is not str or not checkpoint_id.strip()):
            raise ValueError("checkpoint_id must be a nonempty string")
        self.checkpoint_path = checkpoint_path
        self.checkpoint_id = checkpoint_id
        self.results: List[Dict] = []
        self.failed_attempts: List[Dict] = []
        self._completed_keys = set()

        # Only caller-declared, identical physical/objective provenance is
        # resumable. Callable identity/code inspection cannot establish this.
        if checkpoint_path and Path(checkpoint_path).exists():
            with open(checkpoint_path) as fh:
                ckpt = json.load(fh, parse_constant=self._reject_json_constant,
                                 object_pairs_hook=self._unique_dict)
            if not isinstance(ckpt, dict) or not checkpoint_id or ckpt.get("checkpoint_id") != checkpoint_id:
                raise ValueError("checkpoint identity unverified or changed; use a new path")
            if self._json_text(ckpt.get("param_grid")) != self._json_text(self.param_grid):
                raise ValueError("checkpoint parameter grid changed; use a new path")
            if not isinstance(ckpt.get("results"),list) or not isinstance(ckpt.get("failed_attempts"),list):
                raise ValueError("checkpoint requires result and failure-history lists")
            for r in ckpt["failed_attempts"]:
                self.failed_attempts.append(self._validated_record(r, failure=True))
            active_keys = set()
            for r in ckpt["results"]:
                failed = isinstance(r,dict) and "_error" in r
                record = self._validated_record(r, failure=failed)
                key = record["_key"]
                if key in active_keys:
                    raise ValueError("duplicate active checkpoint candidate")
                active_keys.add(key)
                if failed:
                    self.failed_attempts.append(record)
                else:
                    self.results.append(record)
                    self._completed_keys.add(key)

    @staticmethod
    def _reject_json_constant(value):
        raise ValueError(f"nonfinite checkpoint JSON constant: {value}")

    @staticmethod
    def _unique_dict(pairs):
        result = {}
        for key,value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key in checkpoint")
            result[key] = value
        return result

    @staticmethod
    def _json_text(value):
        return json.dumps(value, sort_keys=True, allow_nan=False)

    @classmethod
    def _json_parameter(cls, value):
        """Normalize only JSON-compatible parameter values, never stringify data."""
        if np.ma.isMaskedArray(value):
            raise ValueError("masked parameter")
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or type(value) in (str,bool,int):
            return value
        if isinstance(value,(float,np.floating)):
            return finite_scalar(value)
        if isinstance(value,(tuple,list)):
            return [cls._json_parameter(v) for v in value]
        if isinstance(value,dict) and all(type(k) is str for k in value):
            return {k:cls._json_parameter(v) for k,v in value.items()}
        raise ValueError("parameter value must be JSON-compatible")

    @staticmethod
    def _finite_metrics(metrics):
        if not isinstance(metrics, dict) or not metrics or any(
                type(k) is not str or not k for k in metrics):
            raise ValueError("objective must return a nonempty dictionary of named finite scalars")
        # Preserve exact integer values; other real scalars become binary64.
        out = {}
        for k,v in metrics.items():
            x = finite_scalar(v)
            raw = np.asarray(v)
            out[k] = int(raw) if raw.dtype.kind in "iu" else x
        return out

    def _validated_record(self, record, *, failure):
        if not isinstance(record,dict) or not self.param_grid.keys() <= record.keys():
            raise ValueError("checkpoint result missing parameters")
        params = {k:self._json_parameter(record[k]) for k in self.param_grid}
        if any(self._json_text(v) not in self._grid_choices[k] for k,v in params.items()):
            raise ValueError("checkpoint result outside parameter grid")
        key = self._json_text(params)
        if record.get("_key") != key:
            raise ValueError("checkpoint result key does not match parameters")
        metrics = {k:v for k,v in record.items() if k not in params and k != "_key"}
        if failure:
            if set(metrics) != {"_error"} or type(metrics["_error"]) is not str:
                raise ValueError("invalid checkpoint failure record")
        else:
            if "_error" in metrics:
                raise ValueError("failed candidate cannot be completed")
            metrics = self._finite_metrics(metrics)
        return {**params,**metrics,"_key":key}

    def run(
        self,
        verbose: bool = True,
        checkpoint_every: int = 10,
    ) -> List[Dict]:
        """Run the parameter sweep.

        Returns
        -------
        list of dict
            All results with parameters and metrics.
        """
        import itertools

        keys = list(self.param_grid.keys())
        values = list(self.param_grid.values())
        combos = list(itertools.product(*values))

        total = len(combos)
        done = 0

        self.failed_attempts.extend(r for r in self.results if "_error" in r)
        self.results = [r for r in self.results if "_error" not in r]
        for i, combo in enumerate(combos):
            params = {k: v for k, v in zip(keys, combo)}
            key = self._json_text(params)

            if key in self._completed_keys:
                done += 1
                continue

            # Retry failed points; only the latest result enters the active
            # grid, while the failed attempt remains in explicit history.
            try:
                from copy import deepcopy
                metrics = self._finite_metrics(self.objective_fn(deepcopy(params)))
                if set(metrics) & (set(params) | {"_key", "_error"}):
                    raise ValueError("objective metrics collide with parameter or reserved keys")
                result = {**params, **metrics, "_key": key}
                self.results.append(result)
                self._completed_keys.add(key)
                done += 1

                if verbose:
                    print(f"  [{done}/{total}] {params} → {metrics}")

            except Exception as e:
                result = {**params, "_error": str(e), "_key": key}
                self.results.append(result)
                done += 1
                if verbose:
                    print(f"  [{done}/{total}] FAILED: {e}")

            if self.checkpoint_path and done % checkpoint_every == 0:
                self._save_checkpoint()

        if self.checkpoint_path:
            self._save_checkpoint()

        if verbose:
            print(f"\nSweep complete: {len(self.results)} results")

        return self.results

    def _save_checkpoint(self):
        if self.checkpoint_path:
            import os
            from tempfile import NamedTemporaryFile

            destination = Path(self.checkpoint_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            results = [self._validated_record(r, failure="_error" in r) for r in self.results]
            failures = [self._validated_record(r, failure=True) for r in self.failed_attempts]
            if len({r["_key"] for r in results}) != len(results):
                raise ValueError("duplicate active checkpoint candidate")

            # An exclusively created same-directory temporary file cannot
            # overwrite an unrelated preexisting neighbor. Close it before
            # atomic replacement (required on Windows), and remove only our
            # owned temporary file if serialization or replacement fails.
            tmp = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8",
                                        dir=destination.parent, prefix=".fibernet-sweep-",
                                        suffix=".tmp", delete=False) as fh:
                    tmp = Path(fh.name)
                    json.dump({"results": results, "failed_attempts": failures,
                               "checkpoint_id": self.checkpoint_id, "param_grid": self.param_grid},
                              fh, indent=2, allow_nan=False)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, destination)
                tmp = None
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)

    def to_dataframe(self):
        """Convert results to pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas required")
        return pd.DataFrame(self.results).drop(columns=["_key"], errors="ignore")

    def pareto_front(
        self,
        objective_cols: List[str],
        minimize: Optional[List[bool]] = None,
    ) -> "ParetoAnalysis":
        """Extract Pareto front from sweep results.

        Parameters
        ----------
        objective_cols : list of str
            Column names to use as objectives.
        minimize : list of bool, optional
            Whether to minimize each objective. Default: all minimize.

        Returns
        -------
        ParetoAnalysis
        """
        if minimize is None:
            minimize = [True] * len(objective_cols)
        if not objective_cols or len(minimize) != len(objective_cols):
            raise ValueError("objective directions must match nonempty objective keys")
        all_trials = []
        rejected_trials = []
        for r in self.results:
            try:
                if "_error" in r:
                    raise ValueError(str(r["_error"]))
                values = [v if m else -v for v,m in zip(objective_row(r, objective_cols), minimize)]
            except (KeyError, ValueError, TypeError) as exc:
                rejected_trials.append({"record": r, "reason": str(exc)})
                continue
            params = {k: v for k, v in r.items() if k not in objective_cols and not k.startswith("_")}
            trial = {"params": params, "values": values}
            all_trials.append(trial)

        # Compute Pareto front
        values_arr = np.array([t["values"] for t in all_trials])
        is_pareto = np.ones(len(values_arr), dtype=bool)
        for i in range(len(values_arr)):
            if not is_pareto[i]:
                continue
            for j in range(len(values_arr)):
                if i == j or not is_pareto[j]:
                    continue
                if np.all(values_arr[j] <= values_arr[i]) and np.any(values_arr[j] < values_arr[i]):
                    is_pareto[i] = False
                    break

        pareto_front = [all_trials[i] for i in range(len(all_trials)) if is_pareto[i]]

        return ParetoAnalysis({
            "pareto_front": pareto_front,
            "all_trials": all_trials,
            "rejected_trials": rejected_trials,
        })
