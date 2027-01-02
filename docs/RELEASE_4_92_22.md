# FiberNet 4.92.22

## Spatial reduced-time Maxwell histories

A single optional `reduced_times_s` argument on `homogenize_periodic_frame_history` supports one common clock or a complete edge-ID map, with shared vectors interned exactly. The default uses physical time. Supports linear and compatible geometrically exact kinematics, with independently supplied clocks rather than a temperature or shift-factor model. A linear HistoryCase may carry its own clocks while sharing the unchanged instantaneous elastic reference.

See [periodic histories](PERIODIC_FRAME_HOMOGENIZATION.md#geometrically-exact-section-histories) for units, grouping, and discretization limits.

Periodic supercells and shared grid-count entry points also reject date/time and duration values rather than treating them as coordinates or counts.
