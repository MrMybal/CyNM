// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/material.hpp"
#include <cynnl/vk/network.hpp>
namespace cynm {
struct InlineBuffers {
    cynnl::vk::BufferSlice slices, gridLevels, encodingHalf, layers, weightsHalf, weightsInt8, int8Scales;
    cynnl::vk::BufferSlice coopVecLayers, coopVecWeights, coopVecBiases;
};
// Non-owning context must outlive this object. Caller serializes use on its queue.
class VkNeuralMaterial {
  public:
    VkNeuralMaterial();
    ~VkNeuralMaterial();
    VkNeuralMaterial(VkNeuralMaterial &&) noexcept;
    VkNeuralMaterial &operator=(VkNeuralMaterial &&) noexcept;
    VkNeuralMaterial(const VkNeuralMaterial &) = delete;
    VkNeuralMaterial &operator=(const VkNeuralMaterial &) = delete;
    static Result<VkNeuralMaterial> create(const cynnl::vk::VkContext &, const MaterialAsset &, VkQueue,
                                           VkCommandPool, uint32_t maxSamples = 65536,
                                           cynnl::ExecutionBackend = cynnl::ExecutionBackend::Auto,
                                           uint32_t maxDispatchSamples = 0);
    // Inputs are makeFeatures AoS floats; outputs are 14 packed parameters or 3 BRDF floats.
    // Each record allocates a decode descriptor set; call recycleDescriptors after its fence.
    Status recordEvalParametric(VkCommandBuffer, cynnl::vk::BufferSlice input, cynnl::vk::BufferSlice output,
                                uint32_t count);
    Status recordEvalBrdf(VkCommandBuffer, cynnl::vk::BufferSlice input, cynnl::vk::BufferSlice output,
                          uint32_t count);
    Status recordEvalBrdfIndirect(VkCommandBuffer, cynnl::vk::BufferSlice input,
                                  cynnl::vk::BufferSlice output, cynnl::vk::BufferSlice count,
                                  uint32_t maxSamples);
    Status recycleDescriptors();
    InlineBuffers inlineBuffers(bool ema = true) const;
    const cynnl::vk::VkNetwork &network() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Status record(VkCommandBuffer, cynnl::vk::BufferSlice, cynnl::vk::BufferSlice, uint32_t,
                  cynnl::vk::BufferSlice indirect = {});
};
} // namespace cynm
