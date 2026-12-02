# CyNM 0.1.0

Source distribution. Build the library and command-line tools from the repository. No stable/alpha/beta designation or prebuilt application release has been established.

## Included

- CPU evaluation and distillation; optional Vulkan inference and FP16 training through CyNNL v0.2.
- NeuralParametric and reciprocal NeuralBrdf modes, three profiles, four original procedural references and analytic GGX fallback.
- `.cynm` v1 serialization, exact cosine/GGX mixture sampling, inline Slang and batched direct/indirect recording.
- Comparative sphere rendering, timestamp benchmarks and an English/French manual generated with **CyDoc 0.2.0**.

## Representation and platform limits

Mode 2 modulates a fixed analytic envelope and cannot represent arbitrary BRDFs outside it. Its path estimator is unbiased for its represented BRDF; approximation error against a source remains. Mode 1's view-dependent parameters do not promise reciprocity. Tangent normals are supplied for host integration; the built-in PBR evaluator uses the macro normal.

The references have distinct parametric and reciprocal BRDF contracts. Their compact graphs do not demonstrate a neural runtime advantage. The example path renderer traces a convex sphere to a procedural HDR environment, rather than a general multi-object scene. There is no general external material-graph importer or HDR-file loader.

Medium uses 3×64 because CyNNL v0.2 does not support width 48. GPU training uses FP16. CPU inference shares mutable network scratch: use separate instances per worker or serialize calls. Vulkan resources and their context must outlive submitted work.

Local development covered Windows x64 and an RTX 3090. Linux, ARM64, AMD and Lavapipe need target validation; the CI configuration is not a compatibility guarantee. Files are intended for trusted asset pipelines; CRC32 is corruption detection, not authentication.

## Issues and dependencies

Report reproducible problems through the [issue tracker](https://github.com/MrMybal/CyNM/issues). No bug-by-bug release list is published. Consult the manual for troubleshooting and the README for dependency/license scope. CyDoc's version is independent of the CyNM library version.
