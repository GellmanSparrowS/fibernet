# FiberNet 4.91.3

Resolve narrow repulsive contact when adhesion is also active, preventing incorrect force directions in closely balanced cases. The contact law and public API are unchanged.

The fix resolves the repulsive region separately from the existing cohesive quadrature. This is a numerical correction to the bounded soft contact model, not a hard collision or a calibrated adhesion model.
