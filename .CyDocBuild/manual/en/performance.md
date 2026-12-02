---
id: performance
title: Measure performance and export comparisons
description: Interpret material timings and generate raster/path sphere images.
section: Manual
parent: overview
order: 10
revision: 1
---

## Benchmark material evaluation {#timings}

```sh
build/vk-release/cynm-bench --backend gpu --csv gpu.csv
build/cpu-release/cynm-bench --backend cpu --samples 4096 --csv cpu.csv
```

GPU defaults to 1080p and 1440p sample counts, all three profiles, both modes and detected backends. Device-local input staging finishes before timing. Queries bracket fused inference and material decoding, including chunking. Pipeline creation, upload and CPU submission are excluded. Rows contain median/min/max of seven measurements after two warm-ups. These are material costs, not total renderer frame times.

CPU rows measure batches; FP16/INT8 rows emulate those precisions. CPU neural rows time Encoding+MLP only, so they are not directly comparable to GPU rows with decoding.

## Example RTX 3090 results {#results}

CoopVec median milliseconds, device-local buffers:

| Mode / profile | 1080p | 1440p |
| --- | ---: | ---: |
| Parametric / Tiny | 2.169 | 4.171 |
| Parametric / Small | 2.725 | 4.762 |
| Parametric / Medium | 4.785 | 8.784 |
| BRDF / Tiny | 0.791 | 1.647 |
| BRDF / Small | 1.347 | 2.234 |
| BRDF / Medium | 3.078 | 5.614 |

The simple GGX baseline measures about 0.142 / 0.250 ms and the compact procedural graph about 0.143 / 0.251 ms. These references do not demonstrate a neural speedup. Profile throughput uses untrained networks and does not establish a trained quality/performance frontier. Other hardware must be measured independently. The repository includes all FP16/DP4a/CoopMat/CoopVec rows in benchmarks/rtx3090.csv.

## Export sphere images {#render}

```sh
build/vk-release/cynm-bench --backend gpu --render-only --dump-images out/raster --spp 1024
build/vk-release/cynm-bench --backend gpu --render-only --dump-images out/path --renderer path --spp 256
```

Outputs are ref_heavy.ppm, cynm_mode1_parametric.ppm, cynm_mode2_brdf.ppm and fallback_ggx.ppm, plus the two baked assets. --size, --spp and --steps control image size, environment samples and baking effort. --render-only skips timings. GPU images use the live network inline in Slang; CPU export is also available.

The sphere has a procedural HDR sky and three directional lights. Raster uses deterministic cosine quadrature; path uses the exact guide estimator for one sphere-to-environment reflection. Display conversion is Reinhard followed by a gamma approximation. Compare Mode 2 to its BRDF reference; cross-mode differences also reflect distinct reference contracts.
