// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/bake/bake.hpp"
#include <cynnl/vk/network.hpp>
namespace cynm {
class GpuTraining final : public TrainingBackend {
  public:
    GpuTraining(const cynnl::vk::VkContext &ctx, VkQueue queue, VkCommandPool pool)
        : ctx_(&ctx), queue_(queue), pool_(pool) {}
    Status begin(const cynnl::CpuNetwork &, uint32_t) override;
    Status step(std::span<const float>, std::span<const float>, uint32_t) override;
    Status finish(cynnl::CpuNetwork &) override;
    float lastLoss() const override { return loss_; }

  private:
    const cynnl::vk::VkContext *ctx_;
    VkQueue queue_;
    VkCommandPool pool_;
    cynnl::vk::VkNetwork network_;
    cynnl::vk::GpuBuffer inputs_, targets_;
    float loss_ = 0;
};
} // namespace cynm
