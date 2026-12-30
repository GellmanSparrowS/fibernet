# FiberScope cell providers and cache identity

FiberScope's historical square-boundary and inscribed-diamond cell is now
named `square_diamond` (Square-diamond / 方框菱形). It is not a standard Kagome
lattice. The existing geometry and edge ordering are unchanged. Saved UI
inputs using the obsolete `kagome` key resolve to `square_diamond` with an
explicit migration notice; direct old-key generation rejects. When a custom
cell shadows either old or new key, ambiguous migration rejects and the
user-authored definition is not modified. The library's distinct historical
`pattern_2d(unit='kagome')` motif is separately gated by explicit opt-in.

APP cells use qualified internal registry keys. The public label remains in APP
configuration and, when present, `metadata['pattern']['unit']`; additive
`metadata['generator_identity']` records provider, visible label, effective lookup
key, legacy definition version and requested topology. Cell/points providers include
an ordered geometry digest. Classic library providers instead record callable
module/name and source digest where inspectable; this is not a complete fingerprint
of closure captures or transitive dependencies.
For topnet26 it also identifies the manufacturing compiler. APP JSON exports carry
this identity; graph-native JSON preserves it through normal metadata serialization.
Workflow records are not claimed to acquire full provider provenance automatically.

Custom cells with an exact existing APP key retain their existing override priority;
square/spectrum presets retain their point-provider priority. Case-only ambiguous
keys are rejected with the affected names for explicit migration. No file is silently
renamed or rewritten. Reload, deletion and editor preview changes invalidate stale
intermediate-node counts. Deleted cells cannot be recovered accidentally from old
qualified registry entries.

Code that relied on importing FiberScope to register a bare custom/library name
must use StructureFactory, or explicitly call the public library register_unit API
for its own factory. Bare compatibility aliases are deliberately not provided.
Qualified names are a convention, not a security boundary; list_units may expose
them. Concurrent custom edits and deliberate qualified-name overrides are not
isolated by this change.

The engine fingerprint changes with this source change. New caches and dataset
configuration IDs are expected; old checkpoint resume must reject a different
configuration rather than relabel historical data. Feature dimensionality/schema is unchanged. New outputs record the engine version
and source fingerprint from the current build. Historical results retain their
original fingerprints; a naming migration does not relabel existing records.
