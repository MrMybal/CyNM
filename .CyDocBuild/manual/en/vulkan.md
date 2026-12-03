---
id: vulkan
title: Vulkan batch evaluation
description: Borrow a device context, pack features and record direct or indirect material batches.
section: Manual
parent: integration
order: 7
revision: 2
---

## Create with a borrowed context {#create}

```cpp
#include <cynm/vk/material.hpp>
auto result = cynm::VkNeuralMaterial::create(
    ctx, asset, queue, commandPool, capacity,
    cynnl::ExecutionBackend::Auto);
```

ctx is an existing cynnl::vk::VkContext. Since CyNNL 0.3 it is a shared handle that the material copies, but CyNM never owns or destroys the engine's VkDevice: wait for submitted work before destroying material resources. Create the device with the extensions and feature chain returned by cynnl::vk::queryDeviceRequirements, and pass that chain to ExternalVkContext::enabledFeatureChain so CyNNL only selects backends whose features are really enabled. The CLI/test host does exactly this for its own standalone device.

Auto follows CyNNL's compatible backend selection. Explicit FP16, DP4a, CoopMat and CoopVec requests depend on enabled device features and network shape. Inspect network().activeInferBackend() rather than inferring the selected backend from the request.

## Buffer contracts {#buffers}

Inputs are packed float features from makeFeatures or cynmFeatures, not SurfaceSample structures. Each sample has six floats in Mode 1 or nine in Mode 2. Outputs contain fourteen packed parameter floats or three decoded BRDF floats. Honor BufferSlice offsets, ranges and storage-buffer alignment.

On every backend, recordEvalParametric and recordEvalBrdf record CyNNL's batch inference (VkNetwork::recordInfer, or recordInferIndirect) into an internal buffer of at most 2^21 samples, then one CyNM decode pass per chunk. A single fused kernel built on CyNNL's per-thread inline evaluators was measured 1.1x to 9x slower on an RTX 3090, so it is not used; inline evaluation remains available to host shaders (see [Inline Slang](doc:shaders)). One material is evaluated per batch; the host sorts its visibility/wavefront queue. Large work is split into aligned chunks within the storage-range limit, and large dispatches are folded within the group-count limit. The optional maxDispatchSamples creation argument can cap chunk size.

Every call starts with a barrier on prior writes and ends with a compute-to-compute barrier. Add your own barrier before a graphics or host consumer of the outputs.

## Indirect counts and lifetime {#indirect}

recordEvalBrdfIndirect takes a BufferSlice containing one uint32 count, at any 4-byte offset, and a maximum sample capacity. Counts are clamped to capacity; zero counts leave output untouched. Chunk counts are derived on the GPU. Output beyond the actual count remains untouched.

Descriptors are pushed with VK_KHR_push_descriptor, so any number of calls can be recorded in one command buffer or kept in flight. Without that extension, pass maxFramesInFlight to create and call beginFrame(slot) once per frame, after the frame that last used the slot completed; with maxFramesInFlight 0 the sets are recycled implicitly, which bounds the work in flight. Serial recording on a properly synchronized queue is the supported usage contract.
