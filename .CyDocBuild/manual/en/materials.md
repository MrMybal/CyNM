---
id: materials
title: Built-in reference materials
description: Explore the four asset-free procedural material families and LoD behavior.
section: Manual
parent: baking
order: 3
revision: 1
---

## Reference families {#families}

| CLI name | Appearance |
| --- | --- |
| car-paint | Metallic base, directional periodic flake bands and clearcoat |
| velvet | Grazing sheen and phase-shifted spectral bands |
| brushed-metal | Four directional scratch frequencies and anisotropic roughness |
| woven-cloth | Warp/weft coverage, tangent normal outputs and colored threads |

ReferenceMaterial exposes parameters(uv, lod, wo) for the parametric appearance and brdf(surface) for a bounded reciprocal appearance. The two contracts are intentionally distinct. These original analytic references are compact test materials, not measured optical stacks or reproductions of the research papers.

## Scale filtering {#lod}

LoD is clamped to 0..3, including fractional levels. Periodic sine bands are attenuated using an analytic Gaussian footprint response. The neural inputs include OneBlob-encoded LoD so the learned appearance can vary with distance. Quality depends on capacity, sampling and training; a small network can also smooth detail through underfitting.

```gallery
{"id":"examples","controls":"minimal","items":[{"type":"image","src":"assets/reference-raster.png","alt":"Car-paint reciprocal reference in raster sphere rendering","title":"Reference"},{"type":"image","src":"assets/neural-raster.png","alt":"Learned car-paint BRDF in raster sphere rendering","title":"Neural BRDF"},{"type":"image","src":"assets/neural-path.png","alt":"Learned car-paint BRDF with stochastic environment sampling","title":"Path rendering"}]}
```

Each image is an actual sphere render with three directional lights and a procedural HDR environment. The path image retains Monte Carlo noise. These renders illustrate the workflow; they do not establish quality in a general scene.
