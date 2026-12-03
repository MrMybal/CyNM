# CyNM 0.2.0

Source distribution. Build the library and command-line tools from the repository. No stable/alpha/beta designation or prebuilt application release has been established.

## Included

- CPU evaluation and distillation; optional Vulkan inference and FP16 training through CyNNL 0.3.
- NeuralParametric and reciprocal NeuralBrdf modes, three profiles, four original procedural references and analytic GGX fallback.
- `.cynm` v1 serialization, exact cosine/GGX mixture sampling, inline Slang and batched direct/indirect recording.
- Comparative sphere rendering, timestamp benchmarks and an English/French manual generated with **CyDoc 0.2.0**.

## Changes since 0.1.0

- CyNNL 0.3: the device is created from `queryDeviceRequirements`, CyNM kernels use `ComputeKernel` and `cynnl_add_slang_shader`, inline Slang follows `InlineEvalDescBuffer` and `inlineInferBindings`, and indirect counts accept any 4-byte offset.
- `VkNeuralMaterial` runs CyNNL's batch kernels then one decode pass on every backend (as fast as 0.1.0 or faster on every profile, up to 3.7×); `beginFrame` and `maxFramesInFlight` cover hosts without push descriptors.
- GPU baking records several steps per submission and reads losses back without blocking; `skippedSteps()` reports steps the optimizer skipped.
- `cynmEvalInlineCoopVec<HidN>` evaluates one cooperative-vector width in host shaders. CMake 3.23 is required; `CYNM_FIND_CYNNL` consumes an installed CyNNL, and `CYNM_INSTALL` then provides `find_package(CyNM)`.
- Fixes: the PBR diffuse weight is clamped at zero (the BRDF could turn negative with metallic, clearcoat and sheen at 1); Mode 2 PSNR measures the modulation with a unit peak and no longer depends on the validation sample count; `save` writes a temporary file and renames it; `CpuNeuralMaterial` rejects temporary assets; `--seed` accepts 64-bit values.
- Training and validation redraw guide samples that fall below the surface. Static libraries, private Windows macros, a table-driven CRC32, C++/Slang parity tests of the analytic helpers, AddressSanitizer/UBSan and libFuzzer builds, and CI actions pinned by SHA.

## Representation and platform limits

Mode 2 modulates a fixed analytic envelope and cannot represent arbitrary BRDFs outside it. Its path estimator is unbiased for its represented BRDF; approximation error against a source remains. Mode 1's view-dependent parameters do not promise reciprocity. Tangent normals are supplied for host integration; the built-in PBR evaluator uses the macro normal.

The references have distinct parametric and reciprocal BRDF contracts. Their compact graphs do not demonstrate a neural runtime advantage. The example path renderer traces a convex sphere to a procedural HDR environment, rather than a general multi-object scene. There is no general external material-graph importer or HDR-file loader.

Medium keeps 3×64 so existing assets stay valid. GPU training uses FP16. CPU inference is reentrant since CyNNL 0.3 and allocates its scratch per call. Vulkan resources and their context must outlive submitted work.

Local development covered Windows x64 and an RTX 3090. Linux, ARM64, AMD and Lavapipe need target validation; the CI configuration is not a compatibility guarantee. Files are intended for trusted asset pipelines; CRC32 is corruption detection, not authentication.

## Issues and dependencies

Report reproducible problems through the [issue tracker](https://github.com/MrMybal/CyNM/issues). No bug-by-bug release list is published. Consult the manual for troubleshooting and the README for dependency/license scope. CyDoc's version is independent of the CyNM library version.
