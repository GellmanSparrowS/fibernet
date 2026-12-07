# FiberNet 4.84.0

- Bulk edge material replacement validates an ordinary explicit template once and keeps each edge’s tensor and metadata independent. In a 7,588-edge octet example, replacing the full network’s isotropic template took 0.312 s before and 0.245 s after. Replacing 5,068 selected edges from an anisotropic template took 0.484 s before and 0.238 s after. These timings cover material preparation, not solving.
- Two-terminal DC resistance attribution distinguishes its four comparison cases from four-terminal measurements. The new regression preserves the recovered-current range check.
- The [Taichi guide](TAICHI_API_DISPATCH.md) documents the existing cache setting for read-only environments.
