API Reference
=============

Choose an entry point
---------------------

For new simulations, choose the physical model first. Use
:class:`fibernet.StructureGraph` for fiber-network geometry and stable node and
edge IDs. Use the solver's mesh type for solid analysis.

* **Beam-frame mechanics:** ``fibernet.sim.fem.BeamFrameFEM``.
  Straight beam elements and explicit supports, loads, and material properties.
* **Axial spring dynamics:** :class:`fibernet.sim.TaichiEngine`.
  Prepare ID-keyed forces and supports with
  :func:`fibernet.sim.nodal_controls.prepare_nodal_controls`, or prescribed displacement
  with :func:`fibernet.sim.nodal_controls.prepare_taichi_schedule_by_id`.
* **Sampled interlayer friction:** :func:`fibernet.sim.interlayer_fiber_contact.prepare_interlayer_friction`.
  Prescribed-pose contact wrench and accepted friction history.
* **Tetrahedral solid mechanics:** :mod:`fibernet.sim.tet4`.
  Volume elements, not a beam frame.
* **Coupled fields and backend selection:** see the
  `simulation capability guide <https://github.com/GellmanSparrowS/fibernet/blob/main/docs/API_LAYERS.md>`_.

High-Level API
--------------

.. automodule:: fibernet
   :members:
   :undoc-members:
   :show-inheritance:

Core Data Structures
--------------------

.. automodule:: fibernet.core
   :members:
   :undoc-members:
   :show-inheritance:

Network Generation
------------------

.. automodule:: fibernet.gen
   :members:
   :undoc-members:
   :show-inheritance:

Simulation
----------

.. automodule:: fibernet.sim
   :members:
   :undoc-members:
   :show-inheritance:

Analysis
--------

.. automodule:: fibernet.analysis
   :members:
   :undoc-members:
   :show-inheritance:

Materials Database
------------------

.. automodule:: fibernet.materials
   :members:
   :undoc-members:
   :show-inheritance:

Unit Conversions
----------------

.. automodule:: fibernet.units
   :members:
   :undoc-members:
   :show-inheritance:

Machine Learning
----------------

.. automodule:: fibernet.ml
   :members:
   :undoc-members:
   :show-inheritance:

I/O Formats
-----------

.. automodule:: fibernet.io
   :members:
   :undoc-members:
   :show-inheritance:

Visualization
-------------

.. automodule:: fibernet.visualization
   :members:
   :undoc-members:
   :show-inheritance:

Design of Experiments
---------------------

.. automodule:: fibernet.doe
   :members:
   :undoc-members:
   :show-inheritance:

Utilities
---------

.. automodule:: fibernet.utils
   :members:
   :undoc-members:
   :show-inheritance:
