"""
YAML-based configuration system for reproducible experiments.

Provides tools for:
- Loading/saving experiment configurations
- Validating configuration schemas
- Managing experiment parameters
- Version control for configs
- Automatic documentation generation

The mechanical template below is retained as a configuration record, not an
executable mechanical workflow. This entry point generates networks only;
DMA and parametric templates are also records. ``run_from_config`` refuses legacy mechanical,
morphology and stress-strain execution. For an explicit StructureGraph
small-deformation linear FEM example, see ``examples/open_source_workflow.py``;
that model is not an equivalent automatic migration of this configuration.

Example configuration record:
```yaml
experiment:
  name: "fiber_network_study"
  version: "1.0"
  description: "Study of fiber orientation effects"

network:
  generator: "random_straight_2d"
  parameters:
    num_fibers: 100
    fiber_length: 10.0
    box_size: [50, 50]
  seed: 42

material:
  type: "carbon_fiber"
  grade: "standard"

simulation:
  type: "mechanical"
  parameters:
    strain: 0.01
    axis: 0
    
output:
  directory: "./results"
  formats: ["vtk", "pandas"]
  save_plots: true
```
"""

from __future__ import annotations

try:
    import yaml
    HAS_YAML = True
except ModuleNotFoundError as exc:
    if exc.name != "yaml":
        raise
    HAS_YAML = False
    yaml = None
import json
from fibernet._json import unique_object_pairs as _unique_json_object_pairs
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, field, asdict
from datetime import datetime
import hashlib
import copy


@dataclass
class ExperimentConfig:
    """
    Configuration for a fiber network experiment.
    
    Attributes
    ----------
    experiment : dict
        Experiment metadata (name, version, description)
    network : dict
        Network generation parameters
    material : dict
        Material specification
    simulation : dict
        Simulation parameters
    analysis : dict
        Analysis request record
    parametric : dict
        Parameter-sweep request record (not an execution backend)
    output : dict
        Output configuration
    metadata : dict
        Additional metadata (timestamp, hash, etc.)
    """
    experiment: Dict[str, Any] = field(default_factory=dict)
    network: Dict[str, Any] = field(default_factory=dict)
    material: Dict[str, Any] = field(default_factory=dict)
    simulation: Dict[str, Any] = field(default_factory=dict)
    analysis: Dict[str, Any] = field(default_factory=dict)
    output: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Retained for template/record round-trip, not an execution backend.
    parametric: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Initialize metadata if not present."""
        if not self.metadata:
            self.metadata = {
                'created_at': datetime.now().isoformat(),
                'config_version': '1.0',
            }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ExperimentConfig':
        """Create config from dictionary."""
        return cls(
            experiment=data.get('experiment', {}),
            network=data.get('network', {}),
            material=data.get('material', {}),
            simulation=data.get('simulation', {}),
            analysis=data.get('analysis', {}),
            output=data.get('output', {}),
            metadata=data.get('metadata', {}),
            parametric=data.get('parametric', {}),
        )
    
    @classmethod
    def from_yaml(cls, filepath: Union[str, Path]) -> 'ExperimentConfig':
        """Load configuration from YAML file."""
        if not HAS_YAML:
            raise ImportError("PyYAML is required for YAML support. Install with: pip install pyyaml")
        filepath = Path(filepath)
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        config = cls.from_dict(data)
        config.metadata['source_file'] = str(filepath.absolute())
        return config
    
    @classmethod
    def from_json(cls, filepath: Union[str, Path]) -> 'ExperimentConfig':
        """Load configuration from JSON file."""
        filepath = Path(filepath)
        with open(filepath, 'r') as f:
            data = json.load(f, object_pairs_hook=_unique_json_object_pairs)
        config = cls.from_dict(data)
        config.metadata['source_file'] = str(filepath.absolute())
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        # Existing ordinary configuration hashes and schemas remain stable.
        if not data['parametric']:
            data.pop('parametric')
        return data
    
    def to_yaml(self, filepath: Union[str, Path], include_metadata: bool = True):
        """Save YAML after serialization succeeds, before touching the destination.

        Serialization errors preserve the target and do not create parents.
        Filesystem write failures or interruption can still leave partial output.
        """
        data = self.to_dict()
        if not include_metadata:
            data.pop('metadata', None)
        
        # Add timestamp
        if include_metadata:
            data['metadata']['saved_at'] = datetime.now().isoformat()
        
        if yaml is None:
            raise ImportError("PyYAML is required for YAML support. Install with: pip install pyyaml")
        payload = yaml.dump(data, default_flow_style=False, sort_keys=False)
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            f.write(payload)
    
    def to_json(self, filepath: Union[str, Path], include_metadata: bool = True):
        """Save JSON after serialization succeeds, before touching the destination.

        Serialization errors preserve the target and do not create parents.
        Filesystem write failures or interruption can still leave partial output.
        """
        data = self.to_dict()
        if not include_metadata:
            data.pop('metadata', None)
        
        # Add timestamp
        if include_metadata:
            data['metadata']['saved_at'] = datetime.now().isoformat()
        
        payload = json.dumps(data, indent=2)
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            f.write(payload)
    
    def compute_hash(self) -> str:
        """Compute hash of configuration (excluding metadata)."""
        data = self.to_dict()
        data.pop('metadata', None)
        
        # Sort dict for consistent hashing
        config_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
    
    def validate(self) -> List[str]:
        """
        Validate required network-generation fields and return list of issues.
        Configuration records may be saved without being executable.
        
        Returns
        -------
        list of str
            List of validation errors (empty if valid)
        """
        errors = []
        
        # Check required fields
        if not self.network:
            errors.append("Missing 'network' configuration")
        elif 'generator' not in self.network:
            errors.append("Missing 'network.generator' field")
        
        # Check material
        if self.material and 'type' not in self.material:
            errors.append("Material specified but missing 'type' field")
        
        # Check simulation
        if self.simulation and 'type' not in self.simulation:
            errors.append("Simulation specified but missing 'type' field")
        
        return errors
    
    def is_valid(self) -> bool:
        """Check if configuration is valid."""
        return len(self.validate()) == 0
    
    def copy(self) -> 'ExperimentConfig':
        """Create a deep copy of the configuration, preserving typed inputs."""
        return copy.deepcopy(self)
    
    def update(self, updates: Dict[str, Any]):
        """
        Update configuration with new values.
        
        Parameters
        ----------
        updates : dict
            Dictionary of updates (nested structure)
        """
        for key, value in updates.items():
            if hasattr(self, key) and isinstance(value, dict):
                current = getattr(self, key)
                current.update(value)
            else:
                setattr(self, key, value)
    
    def get_network_params(self) -> Dict[str, Any]:
        """Extract network generation parameters."""
        return self.network.get('parameters', {})
    
    def get_simulation_params(self) -> Dict[str, Any]:
        """Extract simulation parameters."""
        return self.simulation.get('parameters', {})
    
    def __repr__(self) -> str:
        name = self.experiment.get('name', 'unnamed')
        version = self.experiment.get('version', '1.0')
        return f"ExperimentConfig(name='{name}', version='{version}')"


def create_template_config(
    filepath: Union[str, Path],
    template_type: str = 'mechanical',
) -> ExperimentConfig:
    """
    Create a template configuration record.

    The mechanical, DMA and parametric templates are retained as records for
    storage and editing, not executable configurations; ``run_from_config`` refuses its mechanical, morphology and
    stress-strain requests. Thermal templates are also explicitly unsupported.
    For an explicit StructureGraph small-deformation linear FEM example, see
    ``examples/open_source_workflow.py``. It is not an equivalent automatic
    migration of these template settings.
    
    Parameters
    ----------
    filepath : str or Path
        Output file path
    template_type : str
        Type of template ('mechanical', 'thermal', 'dma', 'parametric')
    
    Returns
    -------
    ExperimentConfig
        The created configuration
    
    Examples
    --------
    >>> config = create_template_config('my_experiment.yaml', template_type='mechanical')
    >>> # Reload the configuration record; this does not run a simulation.
    >>> config = ExperimentConfig.from_yaml('my_experiment.yaml')
    """
    if template_type == 'thermal':
        raise NotImplementedError(
            "Legacy thermal configuration templates are unsupported; no file was written. "
            "See examples/transient_thermal_explicit.py for a different explicit transient model; "
            "it does not compute effective conductivity, CTE or thermal deformation."
        )
    templates = {
        'mechanical': {
            'experiment': {
                'name': 'mechanical_simulation',
                'version': '1.0',
                'description': 'Uniaxial tensile simulation',
            },
            'network': {
                'generator': 'random_straight_2d',
                'parameters': {
                    'num_fibers': 100,
                    'fiber_length': 10.0,
                    'box_size': [50, 50],
                },
                'seed': 42,
            },
            'material': {
                'type': 'carbon_fiber',
                'grade': 'standard',
            },
            'simulation': {
                'type': 'mechanical',
                'parameters': {
                    'strain': 0.01,
                    'axis': 0,
                    'segments_per_fiber': 5,
                },
            },
            'analysis': {
                'stress_strain': True,
                'morphology': True,
            },
            'output': {
                'directory': './results',
                'formats': ['vtk', 'pandas'],
                'save_plots': True,
            },
        },
        
        'thermal': {
            'experiment': {
                'name': 'thermal_simulation',
                'version': '1.0',
                'description': 'Heat conduction simulation',
            },
            'network': {
                'generator': 'square_lattice_2d',
                'parameters': {
                    'spacing': 5.0,
                    'grid_size': [10, 10],
                },
            },
            'material': {
                'type': 'glass_fiber',
                'fiber_type': 'E-glass',
            },
            'simulation': {
                'type': 'thermal',
                'parameters': {
                    'temperature_diff': 100.0,
                    'direction': 0,
                },
            },
            'output': {
                'directory': './results_thermal',
                'formats': ['vtk'],
            },
        },
        
        'dma': {
            'experiment': {
                'name': 'dma_analysis',
                'version': '1.0',
                'description': 'Dynamic mechanical analysis',
            },
            'material': {
                'type': 'custom',
                'properties': {
                    'E_inf': 1e9,
                    'E_i': [5e8, 3e8, 2e8],
                    'tau_i': [0.01, 0.1, 1.0],
                },
            },
            'simulation': {
                'type': 'dma',
                'sweep_type': 'frequency',
                'parameters': {
                    'freq_range': [0.01, 100],
                    'num_points': 50,
                    'temperature': 298.15,
                },
            },
            'output': {
                'directory': './results_dma',
                'formats': ['pandas'],
                'save_plots': True,
            },
        },
        
        'parametric': {
            'experiment': {
                'name': 'parametric_study',
                'version': '1.0',
                'description': 'Parameter sweep study',
            },
            'network': {
                'generator': 'random_straight_2d',
                'base_parameters': {
                    'fiber_length': 10.0,
                    'box_size': [50, 50],
                },
                'seed': 42,
            },
            'parametric': {
                'parameters': {
                    'num_fibers': [50, 100, 150, 200],
                },
                'parallel': True,
                'max_workers': 4,
            },
            'simulation': {
                'type': 'mechanical',
                'parameters': {
                    'strain': 0.01,
                    'axis': 0,
                },
            },
            'output': {
                'directory': './results_parametric',
                'formats': ['pandas'],
            },
        },
    }
    
    if template_type not in templates:
        raise ValueError(f"Unknown template type: {template_type}. "
                        f"Available: {list(templates.keys())}")
    
    config = ExperimentConfig.from_dict(templates[template_type])
    
    # Add metadata
    config.metadata['template_type'] = template_type
    config.metadata['template_execution'] = 'record_only'
    config.metadata['config_hash'] = config.compute_hash()
    
    # Save to file
    filepath = Path(filepath)
    if filepath.suffix == '.json':
        config.to_json(filepath)
    else:
        config.to_yaml(filepath)
    
    return config


def run_from_config(config: Union[str, Path, ExperimentConfig]) -> Dict[str, Any]:
    """
    Generate networks from supported configuration requests (no simulation).

    Legacy mechanical, thermal, morphology and stress-strain requests are
    refused before network generation or output. A stored mechanical template
    is therefore not an executable mechanical workflow. Select an explicit
    solver and result definition instead; ``examples/open_source_workflow.py``
    illustrates StructureGraph small-deformation linear FEM, not an equivalent
    automatic migration of the legacy settings.
    
    Parameters
    ----------
    config : str, Path, or ExperimentConfig
        Configuration file path or object
    
    Returns
    -------
    dict
        Experiment results
    
    Notes
    -----
    Inspect the configuration's requested capabilities before calling this
    function. All nonempty simulation types, enabled analysis, parameter
    sweeps and non-VTK outputs are rejected instead of reporting completion.
    A named material defaults to source='fibernet.materials'; explicitly set
    source='fibernet.core.material' for the distinct legacy core presets.
    Values are illustrative SI presets, not calibrated material properties.
    The returned config is a snapshot; resolved material properties and
    provenance are available in material_resolution and saved metadata.
    Legacy mechanical templates do not produce a stress-strain result.
    """
    # Load config if it's a file path
    if isinstance(config, (str, Path)):
        filepath = Path(config)
        if filepath.suffix == '.json':
            config = ExperimentConfig.from_json(filepath)
        else:
            config = ExperimentConfig.from_yaml(filepath)
    
    if config.simulation and config.simulation.get('type') == 'thermal':
        raise NotImplementedError(
            "Legacy thermal configuration execution is unsupported; no network was generated. "
            "See examples/transient_thermal_explicit.py for a different explicit transient model; "
            "it does not compute effective conductivity, CTE or thermal deformation."
        )

    # Reject unavailable legacy execution before any generation, material lookup,
    # solver import or output. This is a migration notice, not a model substitute.
    unsupported = []
    guidance = []
    if config.simulation and config.simulation.get('type') == 'mechanical':
        unsupported.append('simulation.type=mechanical')
        guidance.append(
            "The legacy FiberFEM configuration path is unavailable. "
            "See examples/open_source_workflow.py for an explicit StructureGraph "
            "small-deformation linear FEM example, not an equivalent automatic migration."
        )
    if config.analysis and config.analysis.get('morphology'):
        unsupported.append('analysis.morphology')
        guidance.append(
            "The legacy morphology report is unavailable. FiberNetwork.total_length "
            "and mean_fiber_length expose individual length quantities only; "
            "analyze_topology and analyze_geometry_paths require StructureGraph, "
            "not FiberNetwork, and do not reproduce the old report."
        )
    if config.analysis and config.analysis.get('stress_strain'):
        unsupported.append('analysis.stress_strain')
        guidance.append(
            "Legacy implicit stress-strain extraction is unavailable. Select an "
            "explicit solver, load and result definition; no equivalent conversion is provided."
        )
    if config.simulation and 'type' in config.simulation and config.simulation['type'] not in ('mechanical', 'thermal'):
        unsupported.append(f"simulation.type={config.simulation['type']}")
        guidance.append("No simulation backend is executed by run_from_config; select an explicit solver.")
    if getattr(config, 'parametric', None):
        unsupported.append('parametric')
        guidance.append("The parametric template is a record. Use DesignOfExperiments for an explicit generator/response study.")
    for name, enabled in config.analysis.items():
        if enabled and name not in ('morphology', 'stress_strain'):
            unsupported.append(f"analysis.{name}")
    if unsupported:
        raise NotImplementedError(
            "Unsupported legacy execution requests: " + ", ".join(unsupported) + ". "
            "No network was generated and no output was written. " + " ".join(guidance)
        )

    # Validate
    errors = config.validate()
    if errors:
        raise ValueError(f"Invalid configuration:\n" + "\n".join(errors))
    
    if config.output:
        formats = config.output.get('formats', [])
        if not isinstance(formats, (list, tuple)):
            raise ValueError("output.formats must be a list of format names")
        if any(fmt != 'vtk' for fmt in formats) or config.output.get('save_plots'):
            raise NotImplementedError("Unsupported output request for network-only configuration; "
                                      "only VTK geometry export and configuration records are supported. "
                                      "No network was generated and no output was written.")

    # Snapshot the request, not the generated network or global material table.
    config = config.copy()
    # A loaded configuration may contain a previous run's resolved record.
    # It is not an input override, and must not survive a changed request.
    config.metadata.pop('resolved_material', None)
    results = {
        'config': config,
        'execution': 'network_only',
        'config_hash': config.compute_hash(),
        'timestamp': datetime.now().isoformat(),
    }
    
    # Import here to avoid circular imports
    from .. import gen
    from ..core.material import Material
    from ..materials import get_material
    from ..core.material import get_material as get_core_material
    
    # Generate network
    gen_name = config.network.get('generator')
    gen_func = getattr(gen, gen_name)
    gen_params = copy.deepcopy(config.get_network_params())
    seed = config.network.get('seed')
    
    if seed is not None:
        if 'seed' in gen_params and gen_params['seed'] not in (None, seed):
            raise ValueError('network.seed conflicts with network.parameters.seed')
        gen_params['seed'] = seed
    
    # Resolve material in a local parameter mapping, never the request.
    if config.material:
        if gen_params.get('material') is not None:
            raise ValueError("material conflicts with network.parameters.material")
        mat_type = config.material['type']
        source = config.material.get('source')
        mat_params = {k: v for k, v in config.material.items() if k not in ('type', 'source')}
        if mat_type == 'custom':
            if source not in (None, 'custom') or set(mat_params) - {'properties'}:
                raise ValueError("custom material accepts only properties and source='custom'")
            material = Material.from_dict(mat_params.get('properties', {}))
            source = 'custom'
        else:
            source = 'fibernet.materials' if source is None else source
            if source not in ('fibernet.materials', 'fibernet.core.material'):
                raise ValueError("material.source must identify fibernet.materials or fibernet.core.material")
            if mat_params:
                raise ValueError("named material presets do not accept additional properties; use type='custom'")
            lookup = get_material if source == 'fibernet.materials' else get_core_material
            material = lookup(mat_type)
        gen_params['material'] = material
        record = {'source': source, 'requested_type': mat_type, 'units': 'SI',
                  'properties': copy.deepcopy(material.to_dict())}
        results['material_resolution'] = record
        config.metadata['resolved_material'] = copy.deepcopy(record)
    elif isinstance(gen_params.get('material'), dict):
        # A Material serialized by ExperimentConfig.to_dict/asdict can be
        # loaded from JSON/YAML as a plain mapping; reconstruct its type.
        gen_params['material'] = Material.from_dict(gen_params['material'])
    if not config.material and isinstance(gen_params.get('material'), Material):
        material = gen_params['material']
        preset = material.extra.get('fibernet_material_preset', {}) if material.extra else {}
        record = {'source': preset.get('source', 'network.parameters.material'),
                  'requested_type': material.name, 'units': 'SI',
                  'properties': copy.deepcopy(material.to_dict())}
        results['material_resolution'] = record
        config.metadata['resolved_material'] = copy.deepcopy(record)

    # Generate network
    print(f"Generating network with {gen_name}...")
    network = gen_func(**gen_params)
    results['network'] = network
    print(f"  Generated {network.num_fibers} fibers")
    
    # Save outputs if specified
    if config.output:
        output_dir = Path(config.output.get('directory', './results'))
        output_dir.mkdir(parents=True, exist_ok=True)
        
        formats = config.output.get('formats', [])
        
        if 'vtk' in formats and 'network' in results:
            from ..io import to_vtk
            vtk_path = output_dir / 'network.vtk'
            to_vtk(results['network'], str(vtk_path))
            print(f"  Saved VTK: {vtk_path}")
        
        # Save config with results
        config.to_yaml(output_dir / 'config.yaml')
        print(f"  Saved config: {output_dir / 'config.yaml'}")
        
    print("\n✓ Network generation complete (no simulation executed).")
    return results
