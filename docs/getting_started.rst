Getting Started
===============

Choose a workflow
-----------------

FiberNet is the Python library. FiberScope is a separate desktop application
in the same repository. Installing the library does not install the desktop UI.
Start with :doc:`quickstart` for a small graph, a beam-FEM simulation, and a
saved result. No GPU, Taichi, or desktop application is needed for that example.

For a 3D ``FiberNetwork``, ``fibernet.viz.plot_3d(network)`` uses the studio
view by default. Use ``theme="publication"`` for white background and labeled
axes. See the `executed visualization notebook
<https://github.com/GellmanSparrowS/fibernet/blob/main/tutorials/FiberNet_3D_visualization.ipynb>`_.

For interactive tubes on a 3D ``StructureGraph``, use
``fibernet.render_structure_graph_3d(graph)`` with the optional PyVista provider.
For edge-force maps, ``fibernet.render_stress_pyvista(graph, result)`` uses a pale
gradient by default. Pass ``background="white"`` for a solid white background.

Installation
------------

The core library requires Python 3.9 or newer. Its base dependencies are NumPy,
SciPy, NetworkX, and Matplotlib. Use a virtual environment to keep optional
workflows separate from your other projects:

.. code-block:: bash

   python -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows PowerShell instead:
   # .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install fibernet

To use the examples included in a source checkout:

.. code-block:: bash

   git clone https://github.com/GellmanSparrowS/fibernet.git
   cd fibernet
   python -m pip install -e .
   python -m examples.open_source_workflow --output-dir demo_output

Source and published package versions can differ. Check the version and
location actually imported before reporting a problem:

.. code-block:: python

   import fibernet as fn
   print(fn.__version__)
   print(fn.__file__)

Optional dependencies
~~~~~~~~~~~~~~~~~~~~~

Install only the extras needed for your workflow. Quote the package expression
so shells do not interpret square brackets:

* ``python -m pip install "fibernet[viz]"``: PyVista 3D visualization
* ``python -m pip install "fibernet[mesh]"``: Trimesh-based mesh tools
* ``python -m pip install "fibernet[manufacturing]"``: solid generation and mesh reduction
* ``python -m pip install "fibernet[ml]"``: scikit-learn, pandas, and tqdm
* ``python -m pip install "fibernet[rl]"``: reinforcement-learning dependencies
* ``python -m pip install "fibernet[accel]"``: optional Taichi backend
* ``python -m pip install "fibernet[io]"``: HDF5 support
* ``python -m pip install "fibernet[fracture]"``: experimental fracture backend

For a checkout, use the equivalent editable command, for example
``python -m pip install -e ".[ml]"``. The desktop application has its own
requirements; library extras do not replace them.

.. _taichi-installation:

Taichi installation
~~~~~~~~~~~~~~~~~~~

Both ``accel`` and ``full`` include ``taichi==1.7.4``. Choose a standard
64-bit CPython environment matching one of its official binary wheel targets:

.. list-table:: Taichi 1.7.4 wheel targets
   :header-rows: 1

   * - System and architecture
     - CPython
     - Platform tag
   * - Apple Silicon, macOS 11.0 or later
     - 3.10–3.13
     - ``macosx_11_0_arm64``
   * - Windows x86-64
     - 3.9–3.13
     - ``win_amd64``
   * - Linux x86-64, glibc 2.27 or later
     - 3.9–3.13
     - ``manylinux_2_27_x86_64``

These are Taichi's wheel-selection targets. Pip also resolves the remaining
requested dependencies, including the other dependencies of ``full``.
The 1.7.4 files do not include Intel macOS, Windows ARM64, Linux ARM64/musl,
PyPy, or CPython 3.14 wheels, and PyPI supplies no source distribution for this
version. Use the base installation for workflows that do not need Taichi.

The macOS 11.0 minimum comes from the wheel's deployment tag; GPU/Metal
availability also depends on the runtime and hardware. Installation does not
select or qualify a GPU backend. Check the installed Taichi version and
initialize its CPU runtime with:

.. code-block:: bash

   python -c "import taichi as ti; print(ti.__version__); ti.init(arch=ti.cpu)"

For FiberNet's dynamic simulator, ``arch="cpu"`` selects CPU execution;
``arch="gpu"`` requests Taichi's GPU selection. Use the backend documented for
your physical model and environment.

The table follows the `official Taichi 1.7.4 files
<https://pypi.org/project/taichi/1.7.4/#files>`_ and the `platform tag specification
<https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/>`_.

Legacy graph image features
~~~~~~~~~~~~~~~~~~~~~~~~~~

The source checkout provides an ``image`` extra for the OpenCV-backed pore
and contact fields in ``GraphFeatureExtractor``:

.. code-block:: bash

   python -m pip install -e ".[image]"

The ``image`` extra is available in FiberNet 4.4.1 and is also included in
``full``. For the published package, use
``python -m pip install "fibernet[image]==4.4.1"``. The published 4.4.0 extras
do not contain it; with that older release, install
``python -m pip install opencv-python-headless`` separately. OpenCV remains
optional for the core library and is not required by ``SnapshotFeatureExtractor``.

OpenCV packages share the ``cv2`` namespace. Use only one OpenCV distribution
in an environment. If a working ``opencv-python`` or contrib distribution is
already installed, keep it and do not add the headless extra alongside it.

When legacy extraction raises ``FeatureUnavailableError`` with
``dependency_missing.cv2``, check the environment running your script with
``python -c "import cv2; print(cv2.__version__); print(cv2.__file__)"``.
Restart the interpreter after installation. Use ``extract_with_status()`` to
inspect feature availability; installing OpenCV does not resolve missing
positions or change the feature definitions.

Choose the model deliberately
-----------------------------

* For small extensions, use beam-frame FEM with ``backend="fem"``,
  ``mode="stretch"`` and ``nonlinear=False``. Set ``stretch_ratio=1.01``
  for 1% extension.
* ``ReducedBeamSolver`` and ``ReducedBeamConfig`` expose the desktop's reduced
  axial-spring, degree-two bending, and optional node-contact model. The
  source example ``python -m examples.reduced_recruitment_workflow`` saves
  trajectories and recruitment results.
* ``analyze_tensile_recruitment`` analyzes positive axial edge-strain
  thresholds on an existing trajectory. Its spanning components are graph
  statistics, not a complete mechanical force-flow calculation.
* The experimental fracture API is a separate linear-static member-removal
  model. Read its methods and limits before using it; selecting a regular
  spring or FEM shortcut does not enable fracture.

These models have different assumptions and output meanings. Their forces
are not calibrated material measurements. See the repository's
`beam-FEM contract <https://github.com/GellmanSparrowS/fibernet/blob/main/docs/METHODS_BEAM_FEM_CONTRACT.md>`_,
`reduced-model methods <https://github.com/GellmanSparrowS/fibernet/blob/main/docs/METHODS_REDUCED_SOLVER_UNIFIED.md>`_,
and `fracture methods <https://github.com/GellmanSparrowS/fibernet/blob/main/docs/FRACTURE_METHODS.md>`_.

Desktop application
-------------------

The documented FiberScope 3.1 Windows build is distributed with the
`4.2.0 release <https://github.com/GellmanSparrowS/fibernet/releases/tag/v4.2.0>`_.
Extract the entire ZIP before running ``FiberScope.exe``. Python is not
required for that executable. Source launch, optional external RL setup, and
first-run steps are in the
`desktop guide <https://github.com/GellmanSparrowS/fibernet/blob/main/FiberScope/README.md>`_.

Next steps
----------

* Follow :doc:`quickstart` for a complete minimal Python workflow
* Browse :doc:`api/index` for API reference
* Use the repository's ``examples/`` directory for runnable source workflows
