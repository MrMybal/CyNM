---
id: vulkan
title: Vulkan batch evaluation
description: Borrow a device context, pack features and record direct or indirect material batches.
section: Manual
parent: integration
order: 7
revision: 1
---

## Create with a borrowed context {#create}

```cpp
#include <cynm/vk/material.hpp>
auto result = cynm::VkNeuralMaterial::create(
    ctx, asset, queue, commandPool, capacity,
    cynnl::ExecutionBackend::Auto);
```

ctx is an existing cynnl::vk::VkContext. CyNM never owns or destroys the engine's VkDevice. Keep the context alive until all associated objects are destroyed, and wait for submitted work before destroying material resources. The CLI/test host owns only its own standalone device.

Auto follows CyNNL's compatible backend selection. Explicit FP16, DP4a, CoopMat and CoopVec requests depend on enabled device features and network shape. Inspect network().activeInferBackend() and isCoopVecOptimalLayoutActive() rather than inferring the selected path from the request.

## Buffer contracts {#buffers}

Inputs are packed float features from makeFeatures or cynmFeatures, not SurfaceSample structures. Each sample has six floats in Mode 1 or nine in Mode 2. Outputs contain fourteen packed parameter floats or three decoded BRDF floats. Honor BufferSlice offsets, ranges and storage-buffer alignment.

recordEvalParametric and recordEvalBrdf record fused CyNNL encoding+MLP followed by material decoding. One material is evaluated per batch; the host sorts its visibility/wavefront queue. The library splits large work into aligned chunks within device group-count/storage-range limits. The optional maxDispatchSamples creation argument can cap chunk size.

## Indirect counts and lifetime {#indirect}

recordEvalBrdfIndirect takes a BufferSlice containing one uint32 count and a maximum sample capacity. Counts are clamped to capacity; zero counts leave output untouched. Chunk counts are adjusted on GPU. Output beyond the actual count remains untouched.

Synchronize externally written feature/count buffers before evaluation and synchronize outputs for their next consumer. Recycle the material's decode descriptors with recycleDescriptors only after the relevant GPU fences. CyNNL has a finite ring: keep no more than 256 outstanding inference chunks for a network. Serial recording on a properly synchronized queue is the supported usage contract.
