// SPDX-License-Identifier: MIT
#include "cynm/bake/gpu.hpp"
namespace cynm {
Status GpuTraining::begin(const cynnl::CpuNetwork &cpu, uint32_t batch) {
    cynnl::vk::VkNetworkCreateInfo info;
    info.config = cpu.config();
    info.maxInferBatchSize = batch;
    info.maxTrainBatchSize = batch;
    info.enableTraining = true;
    info.trainBackend = cynnl::ExecutionBackend::GpuFp16;
    auto n = cynnl::vk::VkNetwork::create(*ctx_, info);
    if (!n)
        return n.status();
    network_ = std::move(n.value());
    auto make = [&](uint32_t dim) {
        return cynnl::vk::GpuBuffer::create(
            *ctx_, uint64_t(batch) * dim * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    };
    auto in = make(cpu.inputDim()), target = make(cpu.outputDim());
    if (!in)
        return in.status();
    if (!target)
        return target.status();
    inputs_ = std::move(in.value());
    targets_ = std::move(target.value());
    return network_.uploadFromCpu(queue_, pool_, cpu);
}
Status GpuTraining::step(std::span<const float> inputs, std::span<const float> targets, uint32_t count) {
    auto st = inputs_.uploadHost(inputs.data(), inputs.size_bytes());
    if (!st)
        return st;
    st = targets_.uploadHost(targets.data(), targets.size_bytes());
    if (!st)
        return st;
    return cynnl::vk::submitOneShot(*ctx_, queue_, pool_, [&](VkCommandBuffer cmd) {
        network_.recordTrainStep(cmd, inputs_.slice(), targets_.slice(), count);
    });
}
Status GpuTraining::finish(cynnl::CpuNetwork &cpu) {
    auto loss = network_.readLastLoss(queue_, pool_);
    if (!loss)
        return loss.status();
    loss_ = loss.value();
    return network_.downloadToCpu(queue_, pool_, cpu);
}
} // namespace cynm
