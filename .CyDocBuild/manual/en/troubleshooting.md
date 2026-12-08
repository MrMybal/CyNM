---
id: troubleshooting
title: Troubleshooting
description: Resolve missing dependencies, invalid assets and biased or unexpected shading.
section: Manual
parent: overview
order: 11
revision: 3
---

## CMake cannot find CyNNL {#dependency}

Set CYNNL_DIR to a CyNNL 0.4 checkout (it must contain include/cynnl/vk/shader_source.hpp), or configure with -DCYNM_FIND_CYNNL=ON and CMAKE_PREFIX_PATH set to an installed CyNNL 0.4. The default expects a sibling folder. Do not copy CyNNL sources into CyNM. For a CPU-only build explicitly set CYNM_ENABLE_VULKAN=OFF.

## GPU backend unavailable {#gpu}

Check Vulkan 1.3 support, enabled device features and the active backend. An explicit gpu baking request fails in a CPU-only build. Select cpu or rebuild Vulkan support. CYNM_VK_DEVICE is case sensitive. Slang discovery is a build-time issue; CYNNL_SLANGC_PATH selects the compiler. A build without embedded SPIR-V fails at material creation with a message naming the missing .spv file: give it through ExternalVkContext::shaderSource. Evaluating before recordUpload was recorded is refused. inlineAddresses() fails unless the material was created with VkNeuralMaterialDesc::deviceAddresses.

## Invalid or corrupt material {#asset}

Read Result.status().message before accessing a value. Confirm that the file is a supported .cynm and that copying finished. Regenerate from the trusted source when checksums fail. Changing only a filename does not convert an asset.

## Unexpected brightness or bias {#sampling}

Normalize tangent directions and use the correct hemisphere. Evaluate the BRDF for the sampled direction, divide by the complete mixture PDF and keep below-surface events at zero contribution. Do not rejection-resample them. Use samplingGuide for the proposal and guide for BRDF decoding. Raw network RGB is modulation, not final reflectance.

## Flicker, noise or different mode colors {#appearance}

Check UV/LoD inputs, network capacity and held-out quality. Increase render samples to reduce environment quadrature artifacts or Monte Carlo noise. The two reference modes have different contracts; Mode 1 is not expected to match the reciprocal Mode 2 reference exactly. Keep CPU assets separate per worker and wait for GPU fences before recycling descriptors or destroying resources.
