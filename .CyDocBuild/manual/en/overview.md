---
id: overview
title: CyNM overview
description: Choose a material representation and start a CPU or Vulkan integration.
section: Manual
order: 0
revision: 3
---

## Choose a workflow {#getting-started}

CyNM 0.3.0 is a C++20 material library built on unmodified CyNNL 0.4. It supplies neural material evaluation, a C++ offline baker and an optional Slang/Vulkan 1.3 runtime. The host renderer owns its device, its VkContext, light loop, scene and path scheduling; CyNM records into the host's command buffers and never submits in a frame.

- [Build and bake a first material](doc:quickstart#first-material) without a GPU SDK.
- [Distill a reference](doc:baking) and choose a network profile.
- [Integrate raster](doc:raster) when many lights reuse one prediction.
- [Integrate path tracing](doc:path) with a reciprocal BRDF and exact guide PDF.
- [Record Vulkan batches](doc:vulkan) or [evaluate inline Slang](doc:shaders).

## Two representations {#modes}

| Mode | Inputs | Outputs | Intended use |
| --- | --- | --- | --- |
| NeuralParametric | UV, outgoing direction, LoD | Fourteen bounded PBR values | Raster, visibility buffer, multi-light shading |
| NeuralBrdf | UV, symmetric incoming/outgoing features, LoD | Positive bounded modulation of a BRDF envelope | Wavefront path tracing |

The two procedural reference contracts are related appearances, not identical BRDFs. Mode 1 does not promise reciprocity. Mode 2 is reciprocal by construction and conserves energy through its fixed analytic envelope; this envelope also limits its expressiveness. An unbiased estimator of the represented BRDF does not remove distillation error.

```image
{"id":"comparison","src":"assets/comparison.png","alt":"GPU sphere comparison with reference, Mode 1, Mode 2 and GGX fallback; raster above and path rendering below","controls":"minimal"}
```

## Read and redistribute {#navigation}

Open Documentation.html with the complete DocData folder beside it. The reader works directly from local files. Use the page tree, section outline, Ctrl+K search and language selector. English and French share stable page and section IDs. CyDoc 0.2.0 supplies the reader; its version is independent of CyNM.

See [licensing](doc:licensing), [performance context](doc:performance) and [troubleshooting](doc:troubleshooting).
