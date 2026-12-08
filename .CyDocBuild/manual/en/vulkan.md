---
id: vulkan
title: Vulkan batch evaluation
description: Borrow the engine context, record the weight upload and direct or indirect material batches.
section: Manual
parent: integration
order: 7
revision: 3
---

## Create with the engine's context {#create}

```cpp
#include <cynm/vk/material.hpp>
auto material = cynm::VkNeuralMaterial::create(ctx, asset, {
    .maxSamples = capacity,
    .backend = cynnl::ExecutionBackend::Auto,
    .deviceAddresses = true}); // inline evaluation through device addresses
uint64_t bytes = material.value().uploadStagingBytes();
// staging: a host-visible range of the engine's upload ring, at least `bytes` long
material.value().recordUpload(cmd, asset, {stagingSlice, stagingMapped});
```

ctx is the engine's cynnl::vk::VkContext, the one every CyNNL and CyNM object shares; CyNM never creates a context, a device, a queue or a command pool. create builds the buffers and pipelines and records nothing. recordUpload copies the asset's weights into the staging range at once and records their upload into the engine's command buffer; record it before the first evaluation (an evaluation recorded earlier is refused), keep the staging range alive until the submission completed. Nothing is submitted or waited for: the material fits a frame's command buffer. Tools and tests can call createAndUpload(ctx, asset, queue, commandPool, desc), which submits once and waits; never in a frame.

The material's network is inference only (CyNNL's permanent frozen form): its weights change only through recordUpload, so evaluation gives the same result frame after frame. A new recordUpload with an asset of the same mode and configuration replaces the material in place.

Create the device with the extensions and feature chain returned by cynnl::vk::queryDeviceRequirements, and pass that chain to ExternalVkContext::enabledFeatureChain so CyNNL only selects backends whose features are really enabled. The context's allocationCallbacks, pipelineCache and shaderSource are followed (see [Shader programs](doc:shaders#programs)); disableCooperativeVector and disableCooperativeMatrix force the common path. The context's VkDevice must outlive the material and its submitted work.

Auto follows CyNNL's compatible backend selection. Explicit FP16, DP4a, CoopMat and CoopVec requests depend on enabled device features and network shape. Inspect network().activeInferBackend() (cynnl::executionBackendName gives a name for logs) rather than inferring the selected backend from the request. allocatedDeviceMemoryBytes() reports the material's device memory.

## Buffer contracts {#buffers}

Inputs are packed float features from makeFeatures or cynmFeatures, not SurfaceSample structures. Each sample has six floats in Mode 1 or nine in Mode 2. Outputs contain fourteen packed parameter floats or three decoded BRDF floats. Honor BufferSlice offsets, ranges and storage-buffer alignment.

On every backend, recordEvalParametric and recordEvalBrdf record CyNNL's batch inference (VkNetwork::recordInfer, or recordInferIndirect) into an internal buffer of at most 2^21 samples, then one CyNM decode pass per chunk. A single fused kernel built on CyNNL's per-thread inline evaluators was measured 1.1x to 9x slower on an RTX 3090, so it is not used; inline evaluation remains available to host shaders (see [Inline Slang](doc:shaders)). One material is evaluated per batch; the host sorts its visibility/wavefront queue. Large work is split into aligned chunks within the storage-range limit, and large dispatches are folded within the group-count limit. VkNeuralMaterialDesc::maxDispatchSamples can cap chunk size.

Every call starts with a barrier on prior writes and ends with a compute-to-compute barrier. Add your own barrier before a graphics or host consumer of the outputs.

## Indirect counts and lifetime {#indirect}

recordEvalBrdfIndirect takes a BufferSlice containing one uint32 count, at any 4-byte offset, and a maximum sample capacity. Counts are clamped to capacity; zero counts leave output untouched. Chunk counts are derived on the GPU. Output beyond the actual count remains untouched.

Descriptors are pushed with VK_KHR_push_descriptor, so any number of calls can be recorded in one command buffer or kept in flight. Without that extension, set VkNeuralMaterialDesc::maxFramesInFlight and call beginFrame(slot) once per frame, after the frame that last used the slot completed; with maxFramesInFlight 0 the sets are recycled implicitly, which bounds the work in flight. Serial recording on a properly synchronized queue is the supported usage contract.
