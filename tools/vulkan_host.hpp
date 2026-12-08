// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/vk/shader_source.hpp"
#include <atomic>
#include <cynnl/vk/context.hpp>
#include <memory>
namespace cynm::tools {
// Device ownership is restricted to CLI/test hosts, never cynm::vk or cynm::bake. The host plays the
// engine's part: it creates the one VkContext every CyNM and CyNNL object shares, with counting
// allocation callbacks. Environment:
//   CYNM_VK_DEVICE=<substring>  pick a device by name
//   CYNM_VK_COMMON_PATH=1       ExternalVkContext::disableCooperativeVector / disableCooperativeMatrix
//   CYNM_VK_SPIRV_FILES=1       load CyNNL's and CyNM's programs from their build directories through
//                               ExternalVkContext::shaderSource (always so without embedded SPIR-V)
//   CYNM_VK_TRACE=1             trace the initialization
class VulkanHost {
  public:
    ~VulkanHost();
    cynnl::Status initialize();
    const cynnl::vk::VkContext &context() const { return *context_; }
    VkQueue queue() const { return queue_; }
    VkCommandPool pool() const { return pool_; }
    uint32_t apiVersion() const { return apiVersion_; }
    bool commonPath() const { return commonPath_; }
    bool spirvFromFiles() const { return spirvFromFiles_; }
    // A software implementation (VK_PHYSICAL_DEVICE_TYPE_CPU, e.g. llvmpipe).
    bool cpuDevice() const { return cpuDevice_; }
    // Destroys the context and returns the Vulkan host allocations still alive (0 when every CyNNL
    // and CyNM object followed the allocation callbacks and was destroyed first).
    int64_t releaseContext();

  private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t apiVersion_ = 0;
    bool commonPath_ = false, spirvFromFiles_ = false, cpuDevice_ = false;
    std::atomic<int64_t> liveAllocations_{0};
    VkAllocationCallbacks callbacks_{};
    std::unique_ptr<cynnl::vk::DeviceRequirements> requirements_;
    std::unique_ptr<cynnl::vk::SpirvLibrary> cynnlSpirv_;
    std::unique_ptr<cynm::SpirvLibrary> spirv_;
    std::unique_ptr<cynnl::vk::VkContext> context_;
};
} // namespace cynm::tools
