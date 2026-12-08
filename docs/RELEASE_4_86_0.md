# FiberNet 4.86.0

- Reduce repeated scans of disconnected components in steady graph DC while preserving node and edge ordering, conservation checks, and the public API.
- The 3D materials notebook now includes a rendered comparison of resistance at matched axial grip reaction.

On a synthetic batch of 64 disconnected 3D octet panels (33,024 edges), median solve time fell from 0.91 to 0.83 seconds with identical serialized results. Single connected networks in the benchmark showed no material timing change.
