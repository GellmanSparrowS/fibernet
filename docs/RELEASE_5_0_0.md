# FiberNet 5.0.0

- Explicit opt-in for lossy legacy endpoint conversion. Endpoint merging within the requested tolerance remains approximate, not lossless.
- Supported welded converters preserve stated junction topology; unsupported geometry is rejected rather than silently projected.
- FiberScope preserves signed grip forces and invalidates older curve caches.
- See the [migration note](architecture/legacy-trim-crosslinks.md).

