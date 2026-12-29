"""
Legacy LAMMPS Python-library integration for FiberNet

Provides integration with LAMMPS for molecular dynamics simulations:
- Convert FiberNetwork to LAMMPS data file
- Run MD simulations with various force fields
- Extract trajectories and properties
- Coarse-grained fiber models

This public compatibility route uses FiberNetwork and directly instantiates
Python lammps() in run_simulation. It does not delegate to the bounded
RuntimeSpec/LAMMPSTask CLI backend. It is unvalidated and outside the current
bounded CLI qualification scope; importability is not runtime qualification.
For the explicit CLI route see docs/API_LAYERS.md. Preserve the upstream and
provider notices in LAMMPS_NOTICE.md; optionality is not a license exemption.

LAMMPS is GPL v2 licensed: https://github.com/lammps/lammps
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import os
import warnings
import math
from numbers import Integral, Real

from fibernet.core.network import FiberNetwork


def _checked_legacy_controls(temperature, timestep, nsteps, dump_freq):
    """Validate scalar controls before emitting files or constructing a provider."""
    def real(value, name, *, positive=False):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite real number")
        try:
            value = float(value)
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{name} must be a finite real number") from error
        if not math.isfinite(value) or (value <= 0 if positive else value < 0):
            bound = "positive" if positive else "nonnegative"
            raise ValueError(f"{name} must be finite and {bound}")
        return value

    def integer(value, name, minimum):
        if (isinstance(value, (bool, np.bool_)) or
                not isinstance(value, Integral) or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")
        return int(value)

    return (real(temperature, "temperature"),
            real(timestep, "timestep", positive=True),
            integer(nsteps, "nsteps", 0),
            integer(dump_freq, "dump_freq", 1))


@dataclass
class LAMMPSResult:
    """Result of LAMMPS MD simulation."""
    trajectory: List[np.ndarray] = field(default_factory=list)
    energies: List[float] = field(default_factory=list)
    temperatures: List[float] = field(default_factory=list)
    pressures: List[float] = field(default_factory=list)
    final_structure: np.ndarray = None
    simulation_time: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            'num_frames': len(self.trajectory),
            'final_energy': self.energies[-1] if self.energies else None,
            'final_temperature': self.temperatures[-1] if self.temperatures else None,
            'simulation_time': self.simulation_time,
        }


class LAMMPSBridge:
    """Legacy bridge between FiberNetwork and the Python LAMMPS interface.

    This route is unvalidated and outside current bounded CLI qualification.
    It directly uses Python lammps(), not RuntimeSpec or LAMMPSTask.
    
    Parameters
    ----------
    network : FiberNetwork
        Fiber network to simulate.
    """
    
    def __init__(self, network: FiberNetwork):
        self.network = network
        self._lammps_available = False
        self._lammps_import_error = None
        try:
            from lammps import lammps
            self._lammps_available = True
        except ImportError as error:
            self._lammps_import_error = error
            warnings.warn(
                "LAMMPS Python interface not available. "
                "Install with: pip install lammps"
            )
    
    def write_data_file(
        self,
        filename: str,
        atom_style: str = 'bond',
        segments_per_fiber: int = 10,
    ) -> str:
        """Write LAMMPS data file from FiberNetwork.
        
        Parameters
        ----------
        filename : str
            Output filename.
        atom_style : str
            Only bond style is supported. Coordinates are raw values in the
            script's angstrom-based real units; no unit conversion is applied.
            Crosslinked networks are not representable by this legacy bridge.
        segments_per_fiber : int
            Number of segments per fiber.
        
        Returns
        -------
        filename : str
            Path to written file.
        """
        if getattr(self.network, "crosslinks", ()):
            raise ValueError("legacy LAMMPSBridge cannot represent crosslinks; use the qualified StructureGraph LAMMPS compiler")
        if atom_style != "bond":
            raise ValueError("legacy LAMMPSBridge supports only atom_style='bond'")
        if (isinstance(segments_per_fiber, (bool, np.bool_))
                or not isinstance(segments_per_fiber, Integral) or segments_per_fiber < 2):
            raise ValueError("segments_per_fiber must be an integer >= 2")
        lines = []
        
        # Header
        lines.append("FiberNet LAMMPS data file")
        lines.append("")
        
        # Collect atoms
        atoms = []
        bonds = []
        atom_id = 1
        bond_id = 1
        fiber_atom_ranges = {}
        
        from fibernet.io.vtk import _export_centerline
        for fi, fiber in enumerate(self.network.fibers):
            cl = _export_centerline(fiber.centerline)
            # Resample centerline to segments_per_fiber points
            t = np.linspace(0, 1, segments_per_fiber)
            if len(cl) > 1:
                from scipy.interpolate import interp1d
                t_orig = np.linspace(0, 1, len(cl))
                interp = interp1d(t_orig, cl, axis=0)
                points = interp(t)
            else:
                points = np.tile(cl[0], (segments_per_fiber, 1))
            
            start_id = atom_id
            for pi, point in enumerate(points):
                # LAMMPS bond style: atom-ID molecule-ID atom-type x y z.
                if not np.isfinite(point).all():
                    raise ValueError("fiber coordinates must be finite")
                atoms.append(f"{atom_id} {fi + 1} 1 {point[0]:.17g} {point[1]:.17g} {point[2]:.17g}")
                atom_id += 1
            fiber_atom_ranges[fi] = (start_id, atom_id - 1)
            
            # Bonds between consecutive atoms in fiber
            for bi in range(start_id, atom_id - 1):
                bonds.append(f"{bond_id} 1 {bi} {bi + 1}")
                bond_id += 1
        
        n_atoms = len(atoms)
        n_bonds = len(bonds)
        n_atom_types = 1
        n_bond_types = 1
        
        # Compute bounds
        if not atoms:
            raise ValueError("legacy LAMMPSBridge requires at least one fiber")
        all_coords = np.array([a.split()[3:6] for a in atoms], dtype=float)
        xlo, xhi = all_coords[:, 0].min() - 1, all_coords[:, 0].max() + 1
        ylo, yhi = all_coords[:, 1].min() - 1, all_coords[:, 1].max() + 1
        zlo, zhi = all_coords[:, 2].min() - 1, all_coords[:, 2].max() + 1
        
        lines.append(f"{n_atoms} atoms")
        lines.append(f"{n_bonds} bonds")
        lines.append(f"0 angles")
        lines.append(f"0 dihedrals")
        lines.append(f"0 impropers")
        lines.append("")
        lines.append(f"{n_atom_types} atom types")
        lines.append(f"{n_bond_types} bond types")
        lines.append(f"0 angle types")
        lines.append(f"0 dihedral types")
        lines.append(f"0 improper types")
        lines.append("")
        lines.append(f"{xlo:.17g} {xhi:.17g} xlo xhi")
        lines.append(f"{ylo:.17g} {yhi:.17g} ylo yhi")
        lines.append(f"{zlo:.17g} {zhi:.17g} zlo zhi")
        lines.append("")
        lines.append("Masses")
        lines.append("")
        lines.append("1 1.0")
        lines.append("")
        lines.append("Atoms # bond")
        lines.append("")
        lines.extend(atoms)
        lines.append("")
        lines.append("Bonds")
        lines.append("")
        lines.extend(bonds)
        
        with open(filename, 'w') as f:
            f.write('\n'.join(lines))
        
        return filename
    
    def write_input_script(
        self,
        filename: str,
        data_file: str,
        temperature: float = 300.0,
        timestep: float = 0.001,
        nsteps: int = 10000,
        dump_freq: int = 100,
        force_field: str = 'harmonic',
    ) -> str:
        """Write LAMMPS input script.
        
        Parameters
        ----------
        filename : str
            Output script filename.
        data_file : str
            LAMMPS data file.
        temperature : float
            Finite nonnegative simulation temperature (K).
        timestep : float
            Finite positive time step (ps).
        nsteps : int
            Nonnegative integer number of simulation steps (not boolean).
        dump_freq : int
            Positive integer dump frequency for trajectory (not boolean).
        force_field : str
            Force field type: 'harmonic', 'fene', 'morse'
        
        Returns
        -------
        filename : str
            Path to written script.
        """
        temperature, timestep, nsteps, dump_freq = _checked_legacy_controls(
            temperature, timestep, nsteps, dump_freq)
        if getattr(self.network, "crosslinks", ()):
            raise ValueError("legacy LAMMPSBridge cannot represent crosslinks; use the qualified StructureGraph LAMMPS compiler")
        if force_field not in ("harmonic", "fene", "morse"):
            raise ValueError("force_field must be harmonic, fene, or morse")
        script = f"""# FiberNet LAMMPS Input Script
# Generated automatically

units           real
atom_style      bond
boundary        p p p

read_data       {data_file}

# Force field
pair_style      lj/cut 10.0
pair_coeff      * * 1.0 1.0 10.0

"""
        if force_field == 'harmonic':
            script += """bond_style      harmonic
bond_coeff      * 100.0 1.0
"""
        elif force_field == 'fene':
            script += """bond_style      fene
bond_coeff      * 30.0 1.5 1.0 1.0
"""
        elif force_field == 'morse':
            script += """bond_style      morse
bond_coeff      * 10.0 2.0 1.0
"""
        
        script += f"""
# Thermostat
fix             1 all nvt temp {temperature} {temperature} 100.0

# Output
timestep        {timestep}
thermo          100
thermo_style    custom step temp pe ke etotal press vol

dump            1 all custom {dump_freq} dump.lammpstrj id type x y z
dump_modify     1 sort id

# Run
run             {nsteps}
"""
        
        with open(filename, 'w') as f:
            f.write(script)
        
        return filename
    
    def run_simulation(
        self,
        temperature: float = 300.0,
        nsteps: int = 1000,
        workdir: str = None,
    ) -> LAMMPSResult:
        """Run LAMMPS MD simulation in-process, without resource bounds.

        Provider, execution, extraction and cleanup failures raise exceptions.
        Missing providers fail before any files or temporary directories are
        created. Unavailable energy and temperature serialize as None.
        This legacy model is not redirected to the bounded harmonic backend.
        
        Parameters
        ----------
        temperature : float
            Finite nonnegative simulation temperature (K).
        nsteps : int
            Nonnegative integer number of steps (not boolean).
        workdir : str, optional
            Working directory. Uses temp dir if None.
        
        Returns
        -------
        result : LAMMPSResult
            Simulation results.
        """
        if not self._lammps_available:
            raise self._lammps_import_error

        temperature, _, nsteps, _ = _checked_legacy_controls(
            temperature, 0.001, nsteps, 100)

        if workdir is None:
            workdir = tempfile.mkdtemp()
        
        data_file = os.path.join(workdir, "fiber.data")
        script_file = os.path.join(workdir, "in.fiber")
        
        # Write files
        self.write_data_file(data_file)
        self.write_input_script(
            script_file,
            data_file,
            temperature=temperature,
            nsteps=nsteps,
        )
        
        # Run LAMMPS
        from lammps import lammps
        lmp = lammps(cmdargs=['-log', 'none', '-screen', 'none'])
        try:
            lmp.file(script_file)
            
            # Extract results
            n_atoms = lmp.get_natoms()
            positions = lmp.gather_atoms("x", 1, 3)
            final_structure = np.array(positions).reshape(-1, 3)
            
            result = LAMMPSResult(
                final_structure=final_structure,
                simulation_time=nsteps * 0.001,
            )
            
        except BaseException as error:
            try:
                lmp.close()
            except BaseException as close_error:
                # Cleanup must never replace the original failure, including
                # interrupts. Retain the secondary failure for diagnostics.
                try:
                    error.lammps_close_error = close_error
                except BaseException:
                    pass
            raise
        else:
            # A cleanup-only failure must not report successful simulation.
            lmp.close()
        
        return result


def run_lammps_md(
    network: FiberNetwork,
    temperature: float = 300.0,
    nsteps: int = 1000,
    **kwargs,
) -> LAMMPSResult:
    """Convenience function for LAMMPS MD simulation.
    
    Parameters
    ----------
    network : FiberNetwork
        Fiber network to simulate.
    temperature : float
        Temperature (K).
    nsteps : int
        Number of MD steps.
    
    Returns
    -------
    result : LAMMPSResult
        Simulation results.
    """
    bridge = LAMMPSBridge(network)
    return bridge.run_simulation(
        temperature=temperature,
        nsteps=nsteps,
        **kwargs,
    )
