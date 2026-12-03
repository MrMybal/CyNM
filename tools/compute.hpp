// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/vk/compute_kernel.hpp>
#include <stdexcept>
#include <vector>
namespace cynm::tools {
inline void requireVk(cynnl::Status st) {
    if (!st)
        throw std::runtime_error(st.message);
}
// CLI pipeline: cynnl::vk::ComputeKernel with a descriptor arena when push descriptors are absent.
// Tools submit and wait one command buffer at a time, so the arena's implicit recycling is safe.
class Compute {
  public:
    Compute(const cynnl::vk::VkContext &ctx, std::span<const uint32_t> spv, const char *entry, uint32_t bindings,
            uint32_t pushBytes) {
        cynnl::vk::ComputeKernelDesc desc;
        desc.spirv = spv;
        desc.entryPoint = entry;
        desc.storageBufferCount = bindings;
        desc.pushConstantBytes = pushBytes;
        auto kernel = cynnl::vk::ComputeKernel::create(ctx, desc);
        requireVk(kernel.status());
        kernel_ = std::move(kernel.value());
        if (!kernel_.usesPushDescriptors()) {
            auto arena = cynnl::vk::DescriptorArena::create(ctx);
            requireVk(arena.status());
            arena_ = std::move(arena.value());
        }
    }
    void bind(std::span<const cynnl::vk::BufferSlice> buffers) { buffers_.assign(buffers.begin(), buffers.end()); }
    void record(VkCommandBuffer cmd, const void *push, uint32_t bytes, uint32_t groupsX, uint32_t groupsY = 1) {
        requireVk(kernel_.bind(cmd, buffers_, push, bytes, arena_.valid() ? &arena_ : nullptr));
        kernel_.dispatch(cmd, groupsX, groupsY);
    }
    void recordLinear(VkCommandBuffer cmd, const void *push, uint32_t bytes, uint64_t groups) {
        requireVk(kernel_.bind(cmd, buffers_, push, bytes, arena_.valid() ? &arena_ : nullptr));
        kernel_.dispatchLinear(cmd, groups);
    }

  private:
    cynnl::vk::ComputeKernel kernel_;
    cynnl::vk::DescriptorArena arena_;
    std::vector<cynnl::vk::BufferSlice> buffers_;
};
} // namespace cynm::tools
