---
id: baking
title: Distill a reference material
description: Choose mode, profile, backend and quality settings for a .cynm asset.
section: Manual
parent: overview
order: 2
revision: 1
---

## Select a recipe {#options}

```sh
build/cpu-release/cynm-bake --backend cpu --all --mode parametric --profile small --qat --steps 500 --batch 128 --output materials
```

--all treats --output as a directory and creates four named assets. Otherwise --reference selects car-paint, velvet, brushed-metal or woven-cloth. --mode accepts parametric or brdf. --profile accepts tiny (2×16), small (2×32) or medium (3×64). Width 48 is unsupported by CyNNL v0.2.

--backend cpu always uses CPU training. auto uses a supplied GPU trainer when available and CPU otherwise. An explicit unavailable gpu request fails. GPU training uses CyNNL FP16. --steps, --batch, --seed and --validation-samples control training and independent quality sampling; --qat enables quantization-aware training.

## Understand the result {#quality}

Mode 1 trains L2 on bounded PBR parameters. Mode 2 trains RelativeL2 on the BRDF divided by its known conservative envelope. Adam updates the grid and network; EMA supplies inference weights. The baker separately fits a cosine/GGX proposal to reduce sampling variance and averages a stable analytic fallback.

PSNR in Mode 1 measures parameter error with a unit peak. In Mode 2 it measures BRDF error using the held-out reference peak. Do not compare these PSNR values between modes. Relative MSE uses a stabilizing epsilon. Reciprocity error and directional albedo describe sampled configurations; the structural Mode 2 energy bound comes from the representation, not a finite report.

## Call the C++ baker {#api}

```cpp
#include <cynm/bake/bake.hpp>

cynm::BakeOptions options;
options.backend = cynm::BakeBackend::Cpu;
options.mode = cynm::MaterialMode::NeuralBrdf;
options.profile = cynm::Profile::Small;
auto result = cynm::distill(
    cynm::ReferenceMaterial(cynm::ReferenceKind::CarPaint), options);
if (result) {
    auto status = cynm::save(result.value(), "paint.cynm");
    // Handle a failed status before using the output file.
}
```

For GPU training include cynm/bake/gpu.hpp, construct GpuTraining(ctx, queue, pool), set backend to Gpu and pass its address as the third distill argument. The context, queue and pool remain application-owned and must outlive the trainer. Current CLI references are built in; no general external material-graph importer is provided.
