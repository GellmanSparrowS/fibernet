"""
MDAnalysis Integration for FiberNet

Provides integration with MDAnalysis for trajectory analysis:
- Convert FiberNetwork to MDAnalysis Universe
- RMSD calculation for fiber deformation
- Radius of gyration for network compactness
- End-to-end distance distribution
- Contact analysis between fibers

MDAnalysis is GPL v2 licensed: https://github.com/MDAnalysis/mdanalysis
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import warnings

from fibernet.core.network import FiberNetwork


@dataclass
class MDAnalysisResult:
    """Result of MDAnalysis trajectory analysis."""
    rmsd: float = 0.0
    radius_of_gyration: float = 0.0
    end_to_end_distances: np.ndarray = None
    num_frames: int = 0
    contact_matrix: np.ndarray = None
    
    def to_dict(self) -> Dict:
        return {
            'rmsd': self.rmsd,
            'radius_of_gyration': self.radius_of_gyration,
            'num_frames': self.num_frames,
            'e2e_mean': float(np.mean(self.end_to_end_distances)) if self.end_to_end_distances is not None else 0.0,
            'e2e_std': float(np.std(self.end_to_end_distances)) if self.end_to_end_distances is not None else 0.0,
        }


class MDAnalysisBridge:
    """Bridge between FiberNetwork and MDAnalysis.
    
    Parameters
    ----------
    network : FiberNetwork
        Fiber network to analyze.
    """
    
    def __init__(self, network: FiberNetwork):
        self.network = network
        try:
            import MDAnalysis as mda
            self.mda = mda
        except ImportError:
            raise ImportError(
                "MDAnalysis required. Install with: pip install MDAnalysis"
            )
    
    def to_universe(self):
        """Convert FiberNetwork to MDAnalysis Universe.
        
        Returns
        -------
        u : MDAnalysis.Universe
            MDAnalysis Universe with fibers as residues.
        """
        # Collect all coordinates and fiber assignments
        coords_list = []
        resids_list = []
        resnames_list = []
        
        for i, fiber in enumerate(self.network.fibers):
            cl = fiber.centerline
            n_points = len(cl)
            coords_list.append(cl)
            resids_list.extend([i] * n_points)
            resnames_list.extend([f"FIB{i}"] * n_points)
        
        all_coords = np.vstack(coords_list)
        n_atoms = len(all_coords)
        
        # Build universe from coordinates
        u = self.mda.Universe.empty(
            n_atoms,
            n_residues=len(self.network.fibers),
            atom_resindex=resids_list,
            trajectory=True,
        )
        
        u.add_TopologyAttr('name', ['C'] * n_atoms)
        u.add_TopologyAttr('type', ['C'] * n_atoms)
        u.add_TopologyAttr('resname', [f"FIB{i}" for i in range(len(self.network.fibers))])
        u.add_TopologyAttr('resid', list(range(1, len(self.network.fibers) + 1)))
        
        u.atoms.positions = all_coords
        
        return u
    
    def analyze_structure(self, u=None) -> MDAnalysisResult:
        """Analyze fiber network structure.
        
        Parameters
        ----------
        u : MDAnalysis.Universe, optional
            Pre-computed Universe.
        
        Returns
        -------
        result : MDAnalysisResult
            Analysis results.
        """
        if u is None:
            u = self.to_universe()
        
        positions = u.atoms.positions
        n_residues = len(u.residues)
        
        # RMSD (from mean positions as reference)
        mean_pos = positions.mean(axis=0)
        rmsd = float(np.sqrt(np.mean(np.sum((positions - mean_pos)**2, axis=1))))
        
        # Radius of gyration
        com = positions.mean(axis=0)
        distances_from_com = np.linalg.norm(positions - com, axis=1)
        rg = float(np.sqrt(np.mean(distances_from_com**2)))
        
        # End-to-end distances per fiber
        e2e = []
        for res in u.residues:
            pos = res.atoms.positions
            if len(pos) >= 2:
                dist = np.linalg.norm(pos[-1] - pos[0])
                e2e.append(dist)
        
        return MDAnalysisResult(
            rmsd=rmsd,
            radius_of_gyration=rg,
            end_to_end_distances=np.array(e2e),
            num_frames=1,
        )
    
    def compute_contacts(self, u=None, cutoff: float = 5.0) -> np.ndarray:
        """Compute centerline proximity matrix between fibers.
        
        A pair is adjacent when any two polyline segments are strictly closer
        than cutoff in the supplied coordinate units. Radii, masses, periodic
        images and mechanical welding are not inferred; this is a geometric
        proximity screen with a dense result, not a physical contact solver.
        When u is omitted, use original network coordinates; an explicit
        Universe uses its current residue coordinates. Cutoffs below the
        segment-scale numerical resolution, near-threshold ambiguity and
        unrepresentable geometry raise rather than silently imply separation.
        
        Parameters
        ----------
        u : MDAnalysis.Universe, optional
            Pre-computed Universe.
        cutoff : float
            Contact distance cutoff.
        
        Returns
        -------
        contacts : np.ndarray
            Contact matrix (num_fibers, num_fibers).
        """
        from fibernet.utils.geometry import segment_distance
        from fibernet.io.tet4_meshio import _points

        if isinstance(cutoff, (bool, np.bool_)) or not isinstance(cutoff, (int, float, np.integer, np.floating)):
            raise ValueError("cutoff must be finite and nonnegative")
        try:
            cutoff64 = float(cutoff)
        except (OverflowError, ValueError) as exc:
            raise ValueError("cutoff must be representable in float64") from exc
        if not np.isfinite(cutoff64) or cutoff64 < 0 or (cutoff != 0 and cutoff64 == 0):
            raise ValueError("cutoff must be finite, nonnegative and representable in float64")
        # Default to source float64 geometry, not the Universe's float32
        # positions. Explicit Universe input still uses its current frame.
        fibers = [_points(f.centerline) for f in self.network.fibers] if u is None else [
            _points(res.atoms.positions) for res in u.residues]
        bounds = [(f.min(axis=0), f.max(axis=0)) for f in fibers]
        segments = [list(zip(f[:-1], f[1:])) if len(f) > 1 else [(f[0], f[0])] for f in fibers]
        contacts = np.zeros((len(fibers), len(fibers)))
        # This floating-point proximity screen cannot resolve arbitrarily
        # tiny thresholds relative to segment spans. Reject the numerically
        # ambiguous band instead of treating rounding/NaN as separation.
        eps = 64 * np.finfo(np.float64).eps
        cutoff = cutoff64
        min_uncertainty = 64 * np.finfo(np.float64).smallest_subnormal
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for lo, hi in bounds:
                    if not np.isfinite(hi - lo).all():
                        raise ValueError("centerline span exceeds float64")
                if cutoff == 0:
                    return contacts
                for i, (lo_i, hi_i) in enumerate(bounds):
                    for j in range(i + 1, len(fibers)):
                        lo_j, hi_j = bounds[j]
                        gap = np.maximum(np.maximum(lo_i - hi_j, lo_j - hi_i), 0)
                        if np.any(gap >= cutoff):
                            continue
                        found = False
                        for a, b in segments[i]:
                            for c, d in segments[j]:
                                # Screen segment-level bounds before testing a
                                # small threshold against potentially long spans.
                                seg_gap = np.maximum(np.maximum(np.minimum(a,b)-np.maximum(c,d),
                                                                np.minimum(c,d)-np.maximum(a,b)), 0)
                                if np.any(seg_gap >= cutoff):
                                    continue
                                scale = max(np.max(np.abs(b-a)), np.max(np.abs(d-c)),
                                            np.max(np.abs(a-c)))
                                uncertainty = max(eps * scale, min_uncertainty)
                                if cutoff <= uncertainty:
                                    raise ValueError("contact cutoff is not numerically resolved at segment scale")
                                distance = segment_distance(a,b,c,d)[0]
                                if not np.isfinite(distance):
                                    raise ValueError("centerline distance exceeds float64")
                                if abs(distance-cutoff) <= uncertainty:
                                    raise ValueError("centerline distance is numerically unresolved at cutoff")
                                if distance < cutoff:
                                    found = True
                                    break
                            if found:
                                break
                        if found:
                            contacts[i,j] = contacts[j,i] = 1.
        except FloatingPointError as exc:
            raise ValueError("centerline proximity geometry exceeds float64 range") from exc
        return contacts
    
    def compute_msd(self, positions_frames: List[np.ndarray], dt: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """Compute mean squared displacement from trajectory frames.
        
        Parameters
        ----------
        positions_frames : list of ndarray
            List of position arrays for each frame.
        dt : float
            Time step between frames.
        
        Returns
        -------
        times : np.ndarray
            Time values.
        msd : np.ndarray
            MSD values.
        """
        from fibernet.io.tet4_meshio import _points

        if (isinstance(dt, (bool, np.bool_)) or not isinstance(dt, (int, float, np.integer, np.floating))
                or not np.isfinite(dt) or dt <= 0):
            raise ValueError("dt must be finite and positive")
        n_frames = len(positions_frames)
        if not n_frames:
            return np.array([0.0]), np.array([0.0])
        ref = _points(positions_frames[0])
        if n_frames == 1:
            return np.array([0.0]), np.array([0.0])
        times = np.arange(1, n_frames, dtype=np.float64) * float(dt)
        if not np.isfinite(times).all():
            raise ValueError("trajectory time exceeds float64")
        msd_values = []
        for frame in positions_frames[1:]:
            position = _points(frame)
            if position.shape != ref.shape:
                raise ValueError("trajectory frames must have identical shape")
            with np.errstate(over='raise', invalid='raise'):
                try:
                    disp = position - ref
                    # Divide by row count before summation to avoid overflowing
                    # an otherwise representable mean on very large networks.
                    value = np.sum(np.square(disp / np.sqrt(len(ref))))
                except FloatingPointError as exc:
                    raise ValueError("trajectory MSD exceeds float64") from exc
            msd_values.append(value)
        return times, np.asarray(msd_values)


def analyze_fiber_dynamics(network: FiberNetwork, **kwargs) -> MDAnalysisResult:
    """Convenience function for fiber dynamics analysis.
    
    Parameters
    ----------
    network : FiberNetwork
        Fiber network to analyze.
    
    Returns
    -------
    result : MDAnalysisResult
        Analysis results.
    """
    bridge = MDAnalysisBridge(network)
    return bridge.analyze_structure(**kwargs)
