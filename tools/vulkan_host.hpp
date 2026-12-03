// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/vk/context.hpp>
#include <memory>
namespace cynm::tools {
// Device ownership is restricted to CLI/test hosts, never cynm::vk or cynm::bake.
class VulkanHost {
  public:
    ~VulkanHost();
    cynnl::Status initialize();
    const cynnl::vk::VkContext &context() const { return *context_; }
    VkQueue queue() const { return queue_; }
    VkCommandPool pool() const { return pool_; }

  private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    std::unique_ptr<cynnl::vk::DeviceRequirements> requirements_;
    std::unique_ptr<cynnl::vk::VkContext> context_;
};
} // namespace cynm::tools
