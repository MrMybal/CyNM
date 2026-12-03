// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/material.hpp"
#include <cynnl/vk/inline_eval.hpp>
#include <cynnl/vk/network.hpp>
namespace cynm {
// GPU material evaluation. The context handle is copied (CyNNL 0.3 contexts are shared handles), but
// the host's VkDevice must outlive this object and its submitted work. Recording is not thread-safe.
//
// Every backend runs VkNetwork::recordInfer (CyNNL's batch kernels) into an internal buffer, then one
// decode pass (parameter clamps or GGX envelope), in chunks of at most 2^21 samples.
class VkNeuralMaterial {
  public:
    VkNeuralMaterial();
    ~VkNeuralMaterial();
    VkNeuralMaterial(VkNeuralMaterial &&) noexcept;
    VkNeuralMaterial &operator=(VkNeuralMaterial &&) noexcept;
    VkNeuralMaterial(const VkNeuralMaterial &) = delete;
    VkNeuralMaterial &operator=(const VkNeuralMaterial &) = delete;
    // maxFramesInFlight only matters without VK_KHR_push_descriptor: when non-zero, call beginFrame
    // once per frame; when zero, descriptor sets are recycled implicitly (bounded in-flight work).
    static Result<VkNeuralMaterial> create(const cynnl::vk::VkContext &, const MaterialAsset &, VkQueue,
                                           VkCommandPool, uint32_t maxSamples = 65536,
                                           cynnl::ExecutionBackend = cynnl::ExecutionBackend::Auto,
                                           uint32_t maxDispatchSamples = 0, uint32_t maxFramesInFlight = 0);
    // Inputs are makeFeatures AoS floats; outputs are 14 packed parameters or 3 BRDF floats.
    // Input/output offsets follow minStorageBufferOffsetAlignment; count slices need 4-byte offsets.
    // Every call starts with a barrier on prior writes and ends with a compute-to-compute barrier;
    // add your own barrier before a non-compute consumer or a host readback.
    Status recordEvalParametric(VkCommandBuffer, cynnl::vk::BufferSlice input, cynnl::vk::BufferSlice output,
                                uint32_t count);
    Status recordEvalBrdf(VkCommandBuffer, cynnl::vk::BufferSlice input, cynnl::vk::BufferSlice output,
                          uint32_t count);
    Status recordEvalBrdfIndirect(VkCommandBuffer, cynnl::vk::BufferSlice input,
                                  cynnl::vk::BufferSlice output, cynnl::vk::BufferSlice count,
                                  uint32_t maxSamples);
    // Only with maxFramesInFlight > 0: after the frame that last used `slot` completed.
    void beginFrame(uint32_t slot);
    // Inline evaluation in host shaders: a CynnlInlineEvalDesc slice and the network buffers
    // (cynnl::vk::InlineInferBindings::forPath order). The descriptor matches the EMA weights.
    cynnl::vk::BufferSlice inlineDesc() const;
    cynnl::vk::InlineInferBindings inlineBindings() const;
    const cynnl::vk::VkNetwork &network() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Status record(VkCommandBuffer, cynnl::vk::BufferSlice, cynnl::vk::BufferSlice, uint32_t,
                  cynnl::vk::BufferSlice indirect = {});
};
} // namespace cynm
