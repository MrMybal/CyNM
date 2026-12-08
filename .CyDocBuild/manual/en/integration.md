---
id: integration
title: Material integration and public types
description: Load assets, choose a mode and respect ownership and concurrency contracts.
section: Manual
parent: overview
order: 4
revision: 4
---

## Load and retain an asset {#load}

```cpp
#include <cynm/core/container.hpp>
#include <stdexcept>
#include <utility>

auto result = cynm::load("paint.cynm");
if (!result) throw std::runtime_error(result.status().message);
auto asset = std::move(result.value());
cynm::CpuNeuralMaterial material(asset);
```

MaterialAsset owns the CyNNL network, mode, profile, fallback PBR values, energy envelope, samplingGuide and quality report. CpuNeuralMaterial borrows the asset, which must outlive it; constructing one from a temporary asset does not compile. Check Result and Status before accessing their values or consuming output files.

Since CyNNL 0.3, CPU inference is reentrant: CpuNetwork::infer allocates its scratch per call, so rendering workers may share one asset and several CpuNeuralMaterial wrappers. Per-sample evaluation therefore allocates on every call; for throughput, batch samples through the network with a per-thread cynnl::CpuInferWorkspace.

CyNM creates no thread. CPU distillation and large batches run through CyNNL's parallel loop: an engine installs its task system with cynnl::setParallelExecutor and CyNNL then creates no thread either. CyNM keeps nothing allocated once its objects are gone (no singleton, no static container); call cynnl::shutdownThreadPool() before exit when no executor is installed, and read cynnl::hostMemoryStats() to check.

## Coordinates and storage {#coordinates}

SurfaceSample contains UV, LoD, incoming wi and outgoing wo. Directions are finite normalized tangent-space vectors, with positive z above the surface. UV wraps to [0,1); LoD clamps to [0,3]. makeFeatures returns an array with space for nine floats; use inputDimension(mode) entries per packed sample.

PbrParameters stores albedo RGB, tangent normal XY, anisotropic roughness XY, metallic, clearcoat, coat roughness, sheen RGB and sheen roughness. packParameters produces fourteen floats; normal XY is mapped to [0,1]. unpackParameters decodes and clamps physical ranges. The built-in evaluator uses the macro normal. A host that applies normal outputs must handle normalization and shading-normal corrections itself.

## Choose evaluation {#evaluation}

- [Raster](doc:raster): predict parameters once, then evaluate the analytic model per light.
- [Path tracing](doc:path): evaluate the reciprocal learned BRDF for a sampled direction pair.
- [Vulkan](doc:vulkan): record the weight upload, pack the same features and record material batches.
- [Inline Slang](doc:shaders): evaluate the material in a host shader, through bound buffers or device addresses.

Construct CpuNeuralMaterial(asset, true) for the analytic fallback without neural inference. The optional precision argument selects FP32, emulated FP16 or emulated INT8 on CPU; emulation is not a GPU execution backend.
