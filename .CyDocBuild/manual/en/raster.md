---
id: raster
title: Raster and multi-light shading
description: Reuse one neural parameter prediction across a pixel's lights.
section: Manual
parent: integration
order: 5
revision: 1
---

## Evaluate once per pixel {#evaluate}

Load a NeuralParametric asset. Its inputs are [u,v,wo.x,wo.y,wo.z,lod/3], encoded with MultiResGrid2D, SH2 and OneBlob. The network predicts fourteen packed PBR values.

```cpp
auto parameters = material.evalParametric(uv, lod, woTangent);
for (const auto& light : lights) {
    auto f = cynm::evalPbr(parameters, light.wiTangent, woTangent);
    radiance = radiance + f * light.radiance * std::max(0.f, light.wiTangent.z);
}
```

Keep the neural call outside the light loop. In a visibility-buffer renderer, group material samples and cache decoded parameters before lighting. The host supplies light visibility, shadowing and IBL integration.

## Interpret the lobes {#lobes}

The analytic model combines diffuse, anisotropic GGX, clearcoat and a bounded grazing sheen lobe. Roughness is clamped to 0.08..1. Tangent normal outputs are available to the host but are not applied by evalPbr. View-dependent parameters target raster appearance; they do not guarantee Helmholtz reciprocity.

The standalone sphere renderer evaluates Mode 1 once per visible pixel. Its raster environment uses deterministic cosine quadrature; low --spp settings can produce visible quadrature highlights. Increase --spp for exported comparisons.
