# FiberNet 4.73.0

- [Sphere–fiber adhesion](FIBER_ADHESION.md) exposes a read-only energy ledger for viscous loss, stored energy and fracture work.
- [Beam fracture](FRACTURE_METHODS.md) can retain equilibrium positions by stable node ID immediately before each break group. Capture is opt-in and not available with checkpoint or resume.
- The [3D fracture and DC source example](../examples/fracture_transport.py) compares progressive loss and an open circuit. It holds the electrical reference geometry fixed.
