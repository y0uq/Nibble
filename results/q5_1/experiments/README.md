# Q5_1 diagnostic source snapshots

Apply these patches in a disposable checkout of `Q5_1-dev`. The normal branch build uses the native affine encoder.

- `reference.patch` adds opt-in FP32/FP64 global attention, an independent FP64 router, and capture and replay hooks. Use `NIB_DIAG_GLOBAL_ATTENTION=fp32|fp64` and `NIB_DIAG_ROUTER_REFERENCE=native-input|wide-input` to select the diagnostic paths.
- `lattice.patch` saves the final affine-grid search, with variants selected through `NIB_DIAG_Q5_SEARCH`. `pairwise-decode.patch` saves the alternate direct-decode arithmetic. These are the latest scratch snapshots. Historical measurements came from their individual builds.
- `boundary-tests.patch` saves the extra writer and attention boundary checks that ran against the native kernels.
- The earlier encoder patches record the midpoint, stored-grid, key/value isolation, and query-head fitting experiments. They were captured against different scratch revisions.
