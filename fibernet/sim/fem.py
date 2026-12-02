"""Finite-element analysis of beam frames.

Use :class:`BeamFrameFEM` for straight two-node beam elements.
Continuum mechanics on tetrahedral meshes is provided by
:mod:`fibernet.sim.tet4`; the two discretizations are not interchangeable.
"""

from fibernet.ml.beam_frame_fem import BeamFrameFEM

__all__ = ["BeamFrameFEM"]
