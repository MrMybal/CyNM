# CyNM design — v0.1

## Targets and layout

```text
include/cynm/core/   math, GGX, guides, references, material, container
include/cynm/bake/   CPU/GPU distillation and quality reports
include/cynm/vk/     non-owning Vulkan material and inline buffer views
src/{core,bake,vk}/ implementation
shaders/public/     import cynm; (imports the original CyNNL modules)
tools/              cynm-bake and cynm-bench
tests/              CPU physics, container, convergence; Vulkan parity
.github/workflows/  headless CPU CI and opt-in GPU runners
```

`cynm_core` (`cynm::core`) links only `cynnl::core`. `cynm_bake`
(`cynm::bake`) links core, optionally Vulkan. `cynm_vk` (`cynm::vk`)
links core and `cynnl::vk`. CyNNL is consumed unchanged with
`add_subdirectory(CYNNL_DIR)`; its tests and benchmarks are disabled here.
Medium keeps 3×64 so existing assets stay valid; CyNNL also accepts a width of 48.

## Public C++20 API

`MaterialAsset` contains mode, profile, a CyNNL network, `Guide`, fallback
`PbrParameters`, and `QualityReport`. `CpuNeuralMaterial` borrows an asset,
evaluates parametric outputs once per visible sample, and evaluates BRDFs
per light or bounce. `distill(ReferenceMaterial, BakeOptions, TrainingBackend*)`
returns an asset and a measured held-out report. A caller-owned Vulkan
context and queue enable the GPU backend. The CLI owns its own device;
the libraries never own the application's device.

`VkNeuralMaterial` records CyNNL batch inference and one decode pass on
packed feature buffers, and exposes the live CyNNL BufferSlices or device
addresses for inline Slang evaluation. Since 0.3 it is created without any
GPU work; the weights go up with `recordUpload` in the host's command buffer. All samples
in a dispatch belong to one material. Hosts sort visibility/wavefront queues
and retain ownership of scheduling, light loops, MIS, and synchronization.

## Physical contract

Mode 1: features `[u,v,wo.x,wo.y,wo.z,lod/3]`, grid + SH2 + OneBlob.
Fourteen outputs encode albedo RGB, tangent normal XY, anisotropic roughness
XY, metallic, clearcoat, coat roughness, sheen RGB and sheen roughness.
Decoding clamps physical ranges. View-dependent Mode 1 is intended for
raster; reciprocity is a Mode 2 contract.

Mode 2: features `[u,v,(wi+wo)/2,abs(wi-wo)/2,lod/3]`, grid + identity
direction features + OneBlob. Identical features under exchange of wi/wo
guarantee reciprocity. Softplus RGB outputs, capped at one, modulate a
fixed convex diffuse/GGX/coat envelope with unit Fresnel. A separate proposal
guide is fitted by minimizing an estimated second moment of the MC estimator.
It changes sampling variance without changing the represented BRDF. This gives an
energy upper bound for **every set of network weights**, unlike a pointwise
BRDF clamp or a finite white-furnace penalty. It limits representable BRDFs
to the fitted envelope; quality reports expose that tradeoff. Guides are
stored per material, independent of the sampled incident direction.

GGX sampling uses the normalized NDF over upper half-vectors. Reflections
below the macrosurface are returned as explicit zero-contribution events;
they must never be resampled. The PDF integrates to one over the full sphere
(including those events), not generally over the upper hemisphere. A cosine
component with positive weight ensures support for every visible direction.
Path throughput is `f * abs(wi.z) / full_mixture_pdf`; selecting one lobe
never substitutes its conditional PDF. No claim is made that an approximate
neural BRDF is identical to its reference: unbiased means unbiased for the
represented CyNM BRDF.

## Original procedural references

All four references are authored here from elementary analytic functions.
Car paint combines a metallic base, periodic directional flake bands and
clearcoat. Iridescent velvet combines grazing sheen with phase-shifted
spectral bands. Brushed metal combines four scratch frequencies with
anisotropic GGX. Woven cloth combines warp/weft coverage, tangent normals
and colored thread bands. Footprint-integrated sine bands are attenuated
by their analytic Gaussian filter response at fractional LoD. Mode 2 uses
bounded symmetric modulation of each material's fitted envelope.

## Clean-room references

Conceptual background only; no source code or model weights were imported:
[Zeltner et al., Real-Time Neural Appearance Models](https://arxiv.org/abs/2305.02678),
[Weinreich et al., Real-Time Neural Materials using Block-Compressed Features](https://arxiv.org/abs/2311.16121).
The latter was presented at Eurographics 2024. The GGX change of variables
uses the reflection Jacobian `1/(4 abs(dot(wo,h)))`.
