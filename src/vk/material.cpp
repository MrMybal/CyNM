// SPDX-License-Identifier: MIT
#include "cynm/vk/material.hpp"
#include "count_spv.hpp"
#include "decode_spv.hpp"
#include <numeric>
namespace cynm {
struct VkNeuralMaterial::Impl {
    const cynnl::vk::VkContext *ctx = nullptr;
    cynnl::vk::VkNetwork net;
    cynnl::vk::GpuBuffer raw, dummy, chunkCount;
    MaterialMode mode;
    Guide guide;
    uint32_t maxSamples = 0;
    uint32_t batchLimit = 0;
    uint64_t alignment = 1;
    VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline countPipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    ~Impl() {
        if (!ctx)
            return;
        auto &t = ctx->table();
        auto d = ctx->device();
        if (pool)
            t.vkDestroyDescriptorPool(d, pool, nullptr);
        if (pipeline)
            t.vkDestroyPipeline(d, pipeline, nullptr);
        if (countPipeline)
            t.vkDestroyPipeline(d, countPipeline, nullptr);
        if (layout)
            t.vkDestroyPipelineLayout(d, layout, nullptr);
        if (descriptors)
            t.vkDestroyDescriptorSetLayout(d, descriptors, nullptr);
    }
};
VkNeuralMaterial::VkNeuralMaterial() = default;
VkNeuralMaterial::~VkNeuralMaterial() = default;
VkNeuralMaterial::VkNeuralMaterial(VkNeuralMaterial &&) noexcept = default;
VkNeuralMaterial &VkNeuralMaterial::operator=(VkNeuralMaterial &&) noexcept = default;
namespace {
struct Push {
    uint32_t count, mode, indirect, reserved;
    float guide[4];
};
Status vkError(const char *m) {
    return Status::error(StatusCode::IoError, m);
}
} // namespace
Result<VkNeuralMaterial> VkNeuralMaterial::create(const cynnl::vk::VkContext &ctx, const MaterialAsset &a,
                                                  VkQueue queue, VkCommandPool cmdPool, uint32_t maxSamples,
                                                  cynnl::ExecutionBackend backend,
                                                  uint32_t maxDispatchSamples) {
    auto st = validateAsset(a);
    if (!st)
        return st;
    if (!maxSamples || maxSamples > 16u * 1024 * 1024)
        return Status::error(StatusCode::InvalidArgument, "Invalid inference capacity");
    VkNeuralMaterial m;
    m.impl_ = std::make_unique<Impl>();
    auto &p = *m.impl_;
    p.ctx = &ctx;
    p.mode = a.mode;
    p.guide = sanitize(a.guide);
    p.maxSamples = maxSamples;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(ctx.physicalDevice(), &properties);
    p.alignment = std::max(uint64_t(1), uint64_t(properties.limits.minStorageBufferOffsetAlignment));
    const uint64_t inputStride = inputDimension(a.mode) * 4, outputStride = outputDimension(a.mode) * 4;
    const uint64_t alignSamples = std::lcm(p.alignment / std::gcd(p.alignment, inputStride),
                                           p.alignment / std::gcd(p.alignment, outputStride));
    uint64_t limit = std::min(uint64_t(65535), uint64_t(properties.limits.maxComputeWorkGroupCount[0])) * 32;
    limit = std::min(limit,
                     uint64_t(properties.limits.maxStorageBufferRange) / std::max(inputStride, outputStride));
    if (maxDispatchSamples)
        limit = std::min(limit, uint64_t(maxDispatchSamples));
    limit = (limit / alignSamples) * alignSamples;
    if (!limit)
        return Status::error(StatusCode::Unsupported,
                             "Dispatch capacity is smaller than descriptor alignment");
    p.batchLimit = uint32_t(std::min(limit, uint64_t(maxSamples)));
    cynnl::vk::VkNetworkCreateInfo info;
    info.config = a.network.config();
    info.maxInferBatchSize = p.batchLimit;
    info.maxTrainBatchSize = 1;
    info.enableTraining = false;
    info.enableFusedInference = true;
    info.inferBackend = backend;
    auto net = cynnl::vk::VkNetwork::create(ctx, info);
    if (!net)
        return net.status();
    p.net = std::move(net.value());
    st = p.net.uploadFromCpu(queue, cmdPool, a.network);
    if (!st)
        return st;
    auto raw =
        cynnl::vk::GpuBuffer::create(ctx, uint64_t(p.batchLimit) * outputDimension(a.mode) * 4,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!raw)
        return raw.status();
    p.raw = std::move(raw.value());
    auto dummy = cynnl::vk::GpuBuffer::create(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!dummy)
        return dummy.status();
    p.dummy = std::move(dummy.value());
    auto counter = cynnl::vk::GpuBuffer::create(ctx, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!counter)
        return counter.status();
    p.chunkCount = std::move(counter.value());
    uint32_t zero = 0;
    st = p.dummy.uploadHost(&zero, 4);
    if (!st)
        return st;
    auto &t = ctx.table();
    auto d = ctx.device();
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t i = 0; i < 4; i++)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ds.bindingCount = 4;
    ds.pBindings = bindings;
    if (t.vkCreateDescriptorSetLayout(d, &ds, nullptr, &p.descriptors) != VK_SUCCESS)
        return vkError("Decode descriptor layout creation failed");
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &p.descriptors;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;
    if (t.vkCreatePipelineLayout(d, &pl, nullptr, &p.layout) != VK_SUCCESS)
        return vkError("Decode pipeline layout creation failed");
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = sizeof(cynnl::shaders::kCynmDecodeSpv);
    sm.pCode = cynnl::shaders::kCynmDecodeSpv;
    VkShaderModule shader;
    if (t.vkCreateShaderModule(d, &sm, nullptr, &shader) != VK_SUCCESS)
        return vkError("Decode shader creation failed");
    VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pc.layout = p.layout;
    pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.stage.module = shader;
    pc.stage.pName = "mainDecode";
    auto result = t.vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &pc, nullptr, &p.pipeline);
    t.vkDestroyShaderModule(d, shader, nullptr);
    if (result != VK_SUCCESS)
        return vkError("Decode compute pipeline creation failed");
    sm.codeSize = sizeof(cynnl::shaders::kCynmCountSpv);
    sm.pCode = cynnl::shaders::kCynmCountSpv;
    if (t.vkCreateShaderModule(d, &sm, nullptr, &shader) != VK_SUCCESS)
        return vkError("Chunk count shader creation failed");
    pc.stage.module = shader;
    pc.stage.pName = "mainChunkCount";
    result = t.vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &pc, nullptr, &p.countPipeline);
    t.vkDestroyShaderModule(d, shader, nullptr);
    if (result != VK_SUCCESS)
        return vkError("Chunk count pipeline creation failed");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 1024;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &ps;
    if (t.vkCreateDescriptorPool(d, &pool, nullptr, &p.pool) != VK_SUCCESS)
        return vkError("Decode descriptor pool creation failed");
    return m;
}
Status VkNeuralMaterial::recordEvalParametric(VkCommandBuffer cmd, cynnl::vk::BufferSlice in,
                                              cynnl::vk::BufferSlice out, uint32_t n) {
    if (!impl_ || impl_->mode != MaterialMode::NeuralParametric)
        return Status::error(StatusCode::InvalidArgument, "Material is not parametric");
    return record(cmd, in, out, n);
}
Status VkNeuralMaterial::recordEvalBrdf(VkCommandBuffer cmd, cynnl::vk::BufferSlice in,
                                        cynnl::vk::BufferSlice out, uint32_t n) {
    if (!impl_ || impl_->mode != MaterialMode::NeuralBrdf)
        return Status::error(StatusCode::InvalidArgument, "Material is not BRDF");
    return record(cmd, in, out, n);
}
Status VkNeuralMaterial::recordEvalBrdfIndirect(VkCommandBuffer cmd, cynnl::vk::BufferSlice in,
                                                cynnl::vk::BufferSlice out, cynnl::vk::BufferSlice count,
                                                uint32_t n) {
    if (!impl_ || impl_->mode != MaterialMode::NeuralBrdf || !count.valid() || count.size < 4)
        return Status::error(StatusCode::InvalidArgument, "Invalid indirect BRDF call");
    return record(cmd, in, out, n, count);
}
Status VkNeuralMaterial::record(VkCommandBuffer cmd, cynnl::vk::BufferSlice in, cynnl::vk::BufferSlice out,
                                uint32_t n, cynnl::vk::BufferSlice indirect) {
    auto &p = *impl_;
    if (n == 0)
        return Status::success();
    const uint64_t inputStride = inputDimension(p.mode) * 4, outputStride = outputDimension(p.mode) * 4;
    if (!cmd || n > p.maxSamples || !in.valid() || !out.valid() || in.size < uint64_t(n) * inputStride ||
        out.size < uint64_t(n) * outputStride || in.offset % p.alignment || out.offset % p.alignment ||
        (indirect.valid() && indirect.offset % p.alignment))
        return Status::error(StatusCode::OutOfRange, "Invalid buffer extents, alignment or dispatch size");
    auto &t = p.ctx->table();
    auto dispatch = [&](VkPipeline pipeline, const cynnl::vk::BufferSlice *slices, const Push &push,
                        uint32_t groups) -> Status {
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = p.pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &p.descriptors;
        VkDescriptorSet set;
        if (t.vkAllocateDescriptorSets(p.ctx->device(), &alloc, &set) != VK_SUCCESS)
            return vkError("Decode descriptors exhausted; recycle after fence");
        VkDescriptorBufferInfo buffers[4];
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t i = 0; i < 4; i++) {
            buffers[i] = {slices[i].buffer, slices[i].offset, slices[i].size};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buffers[i];
        }
        t.vkUpdateDescriptorSets(p.ctx->device(), 4, writes, 0, nullptr);
        t.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        t.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
        t.vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        t.vkCmdDispatch(cmd, groups, 1, 1);
        return Status::success();
    };
    for (uint32_t base = 0; base < n;) {
        const uint32_t count = std::min(p.batchLimit, n - base);
        cynnl::vk::BufferSlice input{in.buffer, in.offset + uint64_t(base) * inputStride,
                                     uint64_t(count) * inputStride};
        cynnl::vk::BufferSlice output{out.buffer, out.offset + uint64_t(base) * outputStride,
                                      uint64_t(count) * outputStride};
        Push push{count,
                  uint32_t(p.mode),
                  indirect.valid() ? 1u : 0u,
                  base,
                  {p.guide.diffuseWeight, p.guide.specRoughness, p.guide.coatWeight, p.guide.coatRoughness}};
        auto countSlice = p.dummy.slice();
        if (indirect.valid()) {
            cynnl::vk::BufferSlice counts[4] = {p.dummy.slice(), p.dummy.slice(), p.chunkCount.slice(),
                                                indirect};
            auto st = dispatch(p.countPipeline, counts, push, 1);
            if (!st)
                return st;
            p.ctx->barrierComputeToIndirectAndCompute(cmd);
            countSlice = p.chunkCount.slice();
            p.net.recordInferIndirect(cmd, input, p.raw.slice(), countSlice, count);
        } else
            p.net.recordInfer(cmd, input, p.raw.slice(), count);
        p.ctx->barrierComputeToCompute(cmd);
        cynnl::vk::BufferSlice slices[4] = {input, p.raw.slice(), output, countSlice};
        auto st = dispatch(p.pipeline, slices, push, (count + 63) / 64);
        if (!st)
            return st;
        p.ctx->barrierComputeToCompute(cmd);
        base += count;
    }
    return Status::success();
}
Status VkNeuralMaterial::recycleDescriptors() {
    if (!impl_)
        return Status::error(StatusCode::InvalidArgument, "Empty material");
    return impl_->ctx->table().vkResetDescriptorPool(impl_->ctx->device(), impl_->pool, 0) == VK_SUCCESS
               ? Status::success()
               : vkError("Descriptor reset failed");
}
InlineBuffers VkNeuralMaterial::inlineBuffers(bool ema) const {
    auto &n = impl_->net;
    return {n.encodingSlicesBuffer(),     n.gridLevelsBuffer(),           n.encodingParamsHalfBuffer(ema),
            n.mlpLayerDescsBuffer(),      n.mlpFp16WeightsBuffer(ema),    n.mlpInt8WeightsBuffer(ema),
            n.mlpInt8ScalesBuffer(ema),   n.mlpCoopVecLayerDescsBuffer(), n.mlpCoopVecWeightsBuffer(ema),
            n.mlpCoopVecBiasesBuffer(ema)};
}
const cynnl::vk::VkNetwork &VkNeuralMaterial::network() const {
    return impl_->net;
}
} // namespace cynm
