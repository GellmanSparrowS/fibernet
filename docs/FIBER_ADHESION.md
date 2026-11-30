# Fiber–sphere adhesion

The Python solver `fibernet.sim.fiber_adhesion.simulate_fiber_sphere_adhesion`
advances an axial `StructureGraph` and a free sphere. Node positions, fiber
radii and all controls use SI. The solver preserves stable node and edge IDs
and returns saved fiber positions plus per-step sphere position, velocity,
contact force, minimum surface gap and energy.

Use `work_per_length_J_per_m=0` for the repulsive control. Positive values
add a reversible, finite-range cohesive potential. The axial springs
carry tension and compression. The model does not include bending,
fiber–fiber contact, friction or damping. A negative gap denotes soft
contact overlap, not an impenetrability constraint.

## Generated benchmark

```sh
python -m fibernet.examples.fiber_adhesion_web --output web-6us
python -m fibernet.examples.fiber_adhesion_web --output web-3us --time-step 0.000003
```

The 16 anchored radial paths and continuous spiral share 97 junctions.
Both runs generate the same 897-node, 992-edge synthetic web, changing
only adhesion strength within each pair. Each saves two NPZ files and a
summary; `--until 0.006` runs the shorter impact-onset case.

Interpret the signed energy trace as kinetic, axial, contact and total
energy. The force and motion are advanced with an explicit timestep;
compare gap events and energy drift when refining it. Runs exceeding
0.1% drift relative to the sum of absolute initial energy components are
refused; reduce the timestep. Large per-step motion relative to the
contact radius or adhesive range is also refused. This is not continuous
collision detection; check grazing events with a smaller step. A transient
positive gap followed by recontact is not escape.

Run the example in a fresh Python process if another native backend has
enabled flush-to-zero arithmetic. The solver does not change thread
arithmetic settings.
