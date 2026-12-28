"""
Design of Experiments (DOE) Module for Fiber Networks

Provides tools for systematic parameter studies:
- Grid search (full factorial)
- Latin hypercube sampling
- Random sampling
- Parameter sweep workflows
- Result aggregation and analysis

References:
- Montgomery, D.C., "Design and Analysis of Experiments", Wiley, 2017
- Santner et al., "The Design and Analysis of Computer Experiments", Springer, 2018
"""

import numpy as np
import inspect
from copy import deepcopy
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass, field
from itertools import product
import warnings

from fibernet.core.network import FiberNetwork
from fibernet.core.material import Material
from fibernet.core.fiber import CrossSection


# Known input types only: no arbitrary importing, pickling or lossy str().
_DOE_TYPE = "__fibernet_doe_type__"


def _encode_effective(value, path):
    if type(value) is Material:
        data = value.to_dict()
        if value.stiffness_tensor is not None:
            data["stiffness_tensor"] = value.stiffness_tensor
        return {_DOE_TYPE: "Material", "value": _encode_effective(data, path)}
    if type(value) is CrossSection:
        return {_DOE_TYPE: "CrossSection", "value": value.value}
    if isinstance(value, np.ndarray) and type(value) is not np.ndarray:
        raise TypeError(f"{path}: unsupported NumPy array subclass {type(value).__name__}")
    if isinstance(value, (np.ndarray, np.generic)):
        array = np.asarray(value)
        if array.dtype.kind not in "biufU" or array.dtype.kind == "f" and array.dtype.itemsize > 8:
            raise TypeError(f"{path}: unsupported NumPy dtype {array.dtype}")
        return {_DOE_TYPE: "ndarray" if isinstance(value, np.ndarray) else "numpy_scalar",
                "dtype": array.dtype.str, "shape": list(array.shape),
                "value": _encode_effective(array.tolist(), path)}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and np.isfinite(value):
        return value
    if type(value) is tuple:
        return {_DOE_TYPE: "tuple", "value": [_encode_effective(v, f"{path}[{i}]") for i, v in enumerate(value)]}
    if type(value) is list:
        return [_encode_effective(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if type(value) is dict:
        if _DOE_TYPE in value or any(type(k) is not str for k in value):
            raise TypeError(f"{path}: effective parameter mapping requires string keys without reserved {_DOE_TYPE!r}")
        return {k: _encode_effective(v, f"{path}.{k}") for k, v in value.items()}
    raise TypeError(f"{path}: unsupported or non-finite effective parameter {type(value).__name__}")


def decode_effective_parameters(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Decode a JSON-round-tripped effective_parameters from row.to_dict()
    for direct keyword replay with the original generator.

    Only Material, CrossSection, plain containers and numeric/string
    NumPy arrays/scalars are supported; no dynamic imports occur.
    In-memory row.effective_parameters already has original Python types.
    """
    def decode(value):
        if isinstance(value, list):
            return [decode(v) for v in value]
        if isinstance(value, dict):
            if _DOE_TYPE not in value:
                return {k: decode(v) for k, v in value.items()}
            tag = value[_DOE_TYPE]
            if tag == "Material":
                return Material.from_dict(decode(value["value"]))
            if tag == "CrossSection":
                return CrossSection(value["value"])
            if tag == "tuple":
                return tuple(decode(value["value"]))
            if tag in ("ndarray", "numpy_scalar"):
                dtype = np.dtype(value["dtype"])
                if dtype.kind not in "biufU" or dtype.kind == "f" and dtype.itemsize > 8:
                    raise ValueError("unsupported effective parameter NumPy dtype")
                shape = tuple(value["shape"])
                arr = np.asarray(decode(value["value"]), dtype=dtype).reshape(shape)
                if tag == "numpy_scalar":
                    if arr.ndim != 0:
                        raise ValueError("invalid effective scalar shape")
                    return arr[()]
                return arr
            raise ValueError(f"unsupported effective parameter type {tag!r}")
        return value
    if not isinstance(parameters, dict) or _DOE_TYPE in parameters:
        raise TypeError("effective_parameters must be a parameter dictionary")
    return decode(parameters)


@dataclass
class ExperimentDesign:
    """Design of experiments specification."""
    parameters: Dict[str, List[Any]] = field(default_factory=dict)
    parameter_names: List[str] = field(default_factory=list)
    design_points: np.ndarray = field(default_factory=lambda: np.array([]))
    num_points: int = 0
    
    def to_dict(self) -> Dict:
        return {
            'parameters': self.parameters,
            'parameter_names': self.parameter_names,
            'num_points': self.num_points,
        }


@dataclass
class ExperimentResult:
    """Result from a single experiment."""
    parameters: Dict[str, Any] = field(default_factory=dict)
    network: Optional[FiberNetwork] = None
    outputs: Dict[str, Any] = field(default_factory=dict)
    # Keep the design point distinct from the exact generator inputs.
    effective_parameters: Dict[str, Any] = field(default_factory=dict)
    row_index: Optional[int] = None
    
    def to_dict(self) -> Dict:
        return {
            'parameters': self.parameters,
            'outputs': self.outputs,
            'effective_parameters': _encode_effective(self.effective_parameters,
                f"experiment row {self.row_index}: effective_parameters"),
            'row_index': self.row_index,
        }


@dataclass
class SweepResult:
    """Result from parameter sweep."""
    design: Optional[ExperimentDesign] = None
    results: List[ExperimentResult] = field(default_factory=list)
    failures: List[Dict[str, Any]] = field(default_factory=list)
    
    def to_dataframe(self):
        """Convert results to pandas DataFrame."""
        try:
            import pandas as pd
            
            data = []
            for result in self.results:
                row = {}
                row.update(result.parameters)
                collisions = row.keys() & result.outputs.keys()
                if collisions:
                    raise ValueError(f'input/output column collision: {sorted(collisions)}')
                row.update(result.outputs)
                data.append(row)
            
            return pd.DataFrame(data)
        except ImportError:
            warnings.warn("Pandas required for DataFrame export")
            return None
    
    def to_dict(self) -> Dict:
        return {
            'design': self.design.to_dict() if self.design else None,
            'num_results': len(self.results),
            'results': [r.to_dict() for r in self.results],
            'failures': [{**row, 'effective_parameters': _encode_effective(
                row['effective_parameters'], f"experiment row {row['row_index']}: effective_parameters")}
                for row in self.failures],
        }




def _convert_params(generator_func: Callable, params: Dict[str, Any]) -> Dict[str, Any]:
    """Auto-convert parameter types based on function signature."""
    try:
        sig = inspect.signature(generator_func)
        converted = {}
        for name, value in params.items():
            if name in sig.parameters:
                param = sig.parameters[name]
                if param.annotation in (int, Optional[int], "int", "Optional[int]") and isinstance(value, (float, np.floating)):
                    converted[name] = int(round(value))
                else:
                    converted[name] = value
            else:
                converted[name] = value
        return converted
    except Exception:
        return params


class DesignOfExperiments:
    """Design and execute parameter studies for fiber networks.
    
    Parameters
    ----------
    generator_func : callable
        Network generator function.
    generator_params : dict
        Base parameters for generator.
    output_func : callable, optional
        Function to compute outputs from network.
        Signature: output_func(network) -> dict
    
    Examples
    --------
    >>> from fibernet import gen
    >>> from fibernet.doe import DesignOfExperiments
    >>> from fibernet.sim import FiberFEM
    >>> 
    >>> # Define parameter ranges
    >>> params = {
    ...     'num_fibers': [50, 100, 150],
    ...     'fiber_length': [5.0, 10.0, 15.0],
    ... }
    >>> 
    >>> # Define output function
    >>> def compute_properties(net):
    ...     fem = FiberFEM(net)
    ...     return {'modulus': fem.effective_modulus()}
    >>> 
    >>> # Create and run experiment
    >>> doe = DesignOfExperiments(gen.random_straight_2d, {}, compute_properties)
    >>> result = doe.grid_search(params)
    >>> print(f"Ran {len(result.results)} experiments")
    """
    
    def __init__(
        self,
        generator_func: Callable,
        generator_params: Dict[str, Any],
        output_func: Optional[Callable[[FiberNetwork], Dict]] = None,
    ):
        self.generator_func = generator_func
        self.generator_params = generator_params
        self.output_func = output_func
    
    def _run_design(self, design, rows, seed, *, shared_seed=False):
        """Run design rows, retaining the effective generator inputs.

        Fixed generator parameters are overridden by the design point.
        Grid scheduling uses one common seed; sampled designs use seed+i,
        preserving their historical seeded realizations. Without an
        explicit seed, generators with a named seed argument get a
        recorded entropy-derived seed. Arbitrary callables without such
        an argument are responsible for deterministic replay.
        """
        if seed is not None and 'seed' in design.parameter_names:
            raise ValueError("swept seed conflicts with scheduling seed")
        try:
            signature = inspect.signature(self.generator_func)
        except (TypeError, ValueError):
            signature = None
        results, failures = [], []
        for index, params in enumerate(rows):
            effective = {**self.generator_params, **params}
            if seed is not None:
                effective['seed'] = seed if shared_seed else seed + index
            elif (signature is not None and 'seed' in signature.parameters
                  and signature.parameters['seed'].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                  and effective.get('seed') is None):
                effective['seed'] = int(np.random.SeedSequence().generate_state(1)[0])
            snapshot = None
            try:
                effective = _convert_params(self.generator_func, effective)
                # Record named defaults too, without passing positional-only
                # arguments or synthetic *args/**kwargs to the callable.
                if signature is not None:
                    for name, parameter in signature.parameters.items():
                        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY) and parameter.default is not parameter.empty:
                            effective.setdefault(name, parameter.default)
                snapshot = deepcopy(effective)
                network = self.generator_func(**effective)
                outputs = self.output_func(network) if self.output_func else {}
                results.append(ExperimentResult(parameters=deepcopy(params), network=network,
                    outputs=outputs, effective_parameters=snapshot, row_index=index))
            except Exception as exc:
                failures.append(dict(row_index=index, parameters=deepcopy(params),
                    effective_parameters=snapshot if snapshot is not None else {},
                    error=f"{type(exc).__name__}: {exc}"))
                warnings.warn(f"Experiment row {index} failed for {params}: {exc}")
        return SweepResult(design=design, results=results, failures=failures)

    def grid_search(
        self,
        parameter_ranges: Dict[str, List[Any]],
        seed: Optional[int] = None,
    ) -> SweepResult:
        """Full factorial grid search.
        
        Parameters
        ----------
        parameter_ranges : dict
            Dictionary mapping parameter names to lists of values.
        seed : int, optional
            Random seed for reproducibility.
        
        Returns
        -------
        result : SweepResult
            Results from all parameter combinations.
        """
        # Create experiment design
        param_names = list(parameter_ranges.keys())
        param_values = list(parameter_ranges.values())
        
        # Generate all combinations
        combinations = list(product(*param_values))
        
        design = ExperimentDesign(
            parameters=parameter_ranges,
            parameter_names=param_names,
            num_points=len(combinations),
        )
        
        return self._run_design(design, (dict(zip(param_names, combo)) for combo in combinations),
                                seed, shared_seed=True)

    def latin_hypercube(
        self,
        parameter_ranges: Dict[str, Tuple[float, float]],
        num_samples: int = 100,
        seed: Optional[int] = None,
    ) -> SweepResult:
        """Latin hypercube sampling.
        
        Parameters
        ----------
        parameter_ranges : dict
            Dictionary mapping parameter names to (min, max) tuples.
        num_samples : int
            Number of samples.
        seed : int, optional
            Random seed.
        
        Returns
        -------
        result : SweepResult
            Results from LHS samples.
        """
        if seed is not None and "seed" in parameter_ranges:
            raise ValueError("swept seed conflicts with scheduling seed")
        # Local legacy RNG preserves historical seeded design points.
        rng = np.random.RandomState(seed)
        
        param_names = list(parameter_ranges.keys())
        param_ranges = list(parameter_ranges.values())
        num_params = len(param_names)
        
        # Generate Latin hypercube samples
        samples = np.zeros((num_samples, num_params))
        
        for i in range(num_params):
            # Divide [0, 1] into num_samples intervals
            intervals = np.linspace(0, 1, num_samples + 1)
            # Sample uniformly from each interval
            points = rng.uniform(intervals[:-1], intervals[1:])
            # Shuffle
            rng.shuffle(points)
            samples[:, i] = points
        
        # Scale to parameter ranges
        for i, (pmin, pmax) in enumerate(param_ranges):
            samples[:, i] = pmin + samples[:, i] * (pmax - pmin)
        
        # Create design
        design = ExperimentDesign(
            parameters={name: list(samples[:, i]) for i, name in enumerate(param_names)},
            parameter_names=param_names,
            num_points=num_samples,
            design_points=samples,
        )
        
        return self._run_design(design, ({name: samples[i, j] for j, name in enumerate(param_names)}
                                         for i in range(num_samples)), seed)

    def random_search(
        self,
        parameter_ranges: Dict[str, Tuple[float, float]],
        num_samples: int = 100,
        seed: Optional[int] = None,
    ) -> SweepResult:
        """Random sampling from parameter ranges.
        
        Parameters
        ----------
        parameter_ranges : dict
            Dictionary mapping parameter names to (min, max) tuples.
        num_samples : int
            Number of samples.
        seed : int, optional
            Random seed.
        
        Returns
        -------
        result : SweepResult
            Results from random samples.
        """
        if seed is not None and "seed" in parameter_ranges:
            raise ValueError("swept seed conflicts with scheduling seed")
        # Local legacy RNG preserves historical seeded design points.
        rng = np.random.RandomState(seed)
        
        param_names = list(parameter_ranges.keys())
        param_ranges = list(parameter_ranges.values())
        
        # Generate random samples
        samples = []
        for pmin, pmax in param_ranges:
            samples.append(rng.uniform(pmin, pmax, num_samples))
        samples = np.array(samples).T
        
        # Create design
        design = ExperimentDesign(
            parameters={name: list(samples[:, i]) for i, name in enumerate(param_names)},
            parameter_names=param_names,
            num_points=num_samples,
            design_points=samples,
        )
        
        return self._run_design(design, ({name: samples[i, j] for j, name in enumerate(param_names)}
                                         for i in range(num_samples)), seed)

    def sensitivity_analysis(
        self,
        sweep_result: SweepResult,
        output_key: str,
    ) -> Dict[str, float]:
        """Compute parameter sensitivity (correlation with output).
        
        Parameters
        ----------
        sweep_result : SweepResult
            Results from parameter sweep.
        output_key : str
            Key of output to analyze.
        
        Returns
        -------
        sensitivities : dict
            Absolute Pearson correlations of effective numeric inputs with the response.
            Missing/non-finite or constant columns and incomplete experiments
            are rejected rather than interpreted as zero.
        """
        if sweep_result.failures:
            raise ValueError("sensitivity analysis requires complete experiments; failed rows: "
                             + ", ".join(str(row['row_index']) for row in sweep_result.failures))
        if not sweep_result.results:
            return {}
        if sweep_result.design is None:
            raise ValueError("sensitivity analysis requires an experiment design")
        if len(sweep_result.results) != sweep_result.design.num_points:
            raise ValueError("sensitivity analysis requires every design row")

        def finite_scalar(mapping, key, row):
            if key not in mapping:
                raise ValueError(f"experiment row {row}: missing column {key!r}")
            value = mapping[key]
            if (not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_)) or not np.isfinite(value)):
                raise ValueError(f"experiment row {row}: column {key!r} must be finite numeric scalar")
            return float(value)

        def column(key, *, output=False):
            return np.array([finite_scalar(r.outputs if output else
                    (r.effective_parameters or r.parameters), key,
                    r.row_index if r.row_index is not None else i)
                    for i, r in enumerate(sweep_result.results)], dtype=float)

        outputs = column(output_key, output=True)
        if len(outputs) < 2 or np.all(outputs == outputs[0]):
            raise ValueError(f"response {output_key!r} has insufficient variation; absolute Pearson correlation undefined")
        sensitivities = {}
        for param in sweep_result.design.parameter_names:
            values = column(param)
            if np.all(values == values[0]):
                raise ValueError(f"factor {param!r} has insufficient variation; absolute Pearson correlation undefined")
            corr = float(np.corrcoef(values, outputs)[0, 1])
            if not np.isfinite(corr):
                raise ValueError(f"absolute Pearson correlation for {param!r} is not finite")
            sensitivities[param] = abs(corr)
        return sensitivities


def run_parameter_sweep(
    generator_func: Callable,
    parameter_ranges: Dict[str, List[Any]],
    output_func: Optional[Callable] = None,
    method: str = 'grid',
    **kwargs,
) -> SweepResult:
    """Convenience function for parameter sweeps.
    
    Parameters
    ----------
    generator_func : callable
        Network generator function.
    parameter_ranges : dict
        Parameter ranges to sweep.
    output_func : callable, optional
        Function to compute outputs.
    method : str
        Sampling method: 'grid', 'lhs', 'random'.
    **kwargs
        Additional arguments.
    
    Returns
    -------
    result : SweepResult
        Sweep results.
    
    Examples
    --------
    >>> from fibernet import gen
    >>> from fibernet.doe import run_parameter_sweep
    >>> 
    >>> params = {
    ...     'num_fibers': [50, 100, 150],
    ...     'fiber_length': [5.0, 10.0],
    ... }
    >>> 
    >>> result = run_parameter_sweep(
    ...     gen.random_straight_2d,
    ...     params,
    ...     method='grid'
    ... )
    >>> 
    >>> print(f"Ran {len(result.results)} experiments")
    """
    doe = DesignOfExperiments(generator_func, {}, output_func)
    
    if method == 'grid':
        return doe.grid_search(parameter_ranges, **kwargs)
    elif method in ['lhs', 'latin_hypercube']:
        return doe.latin_hypercube(parameter_ranges, **kwargs)
    elif method == 'random':
        return doe.random_search(parameter_ranges, **kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")
