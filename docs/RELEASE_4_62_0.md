# FiberNet 4.62.0

The [fiber–sphere solver](FIBER_ADHESION.md#breakable-crossings) can now
model irreversible separation between pairs of fibers at their crossings.
The original intact-network behavior is unchanged unless the option is used.
The [orb-web example](FIBER_ADHESION.md) records crossing IDs, failure times,
and junction energy. A second example compares uniform and spiral-only
coatings at equal nominal adhesion work.

Point junctions do not model rupture of the fibers themselves.
