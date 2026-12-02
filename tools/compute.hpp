// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/vk/buffer.hpp>
#include <stdexcept>
namespace cynm::tools {
inline void requireVk(cynnl::Status st) {
    if (!st)
        throw std::runtime_error(st.message);
}
// Small CLI-only pipeline helper. Callers wait for submitted work before destruction.
class Compute {
  public:
    Compute(const cynnl::vk::VkContext &ctx, std::span<const uint32_t> spv, const char *entry,
            uint32_t bindings, uint32_t pushBytes)
        : ctx_(&ctx) {
        auto &t = ctx.table();
        auto d = ctx.device();
        std::vector<VkDescriptorSetLayoutBinding> bs(bindings);
        for (uint32_t i = 0; i < bindings; i++)
            bs[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        try {
            VkDescriptorSetLayoutCreateInfo dc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            dc.bindingCount = bindings;
            dc.pBindings = bs.data();
            ok(t.vkCreateDescriptorSetLayout(d, &dc, nullptr, &ds_));
            VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
            VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            lc.setLayoutCount = 1;
            lc.pSetLayouts = &ds_;
            lc.pushConstantRangeCount = 1;
            lc.pPushConstantRanges = &range;
            ok(t.vkCreatePipelineLayout(d, &lc, nullptr, &layout_));
            VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            sc.codeSize = spv.size_bytes();
            sc.pCode = spv.data();
            ok(t.vkCreateShaderModule(d, &sc, nullptr, &shader_));
            VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pc.layout = layout_;
            pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pc.stage.module = shader_;
            pc.stage.pName = entry;
            ok(t.vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &pc, nullptr, &pipeline_));
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings};
            VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pool.maxSets = 1;
            pool.poolSizeCount = 1;
            pool.pPoolSizes = &ps;
            ok(t.vkCreateDescriptorPool(d, &pool, nullptr, &pool_));
            VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            alloc.descriptorPool = pool_;
            alloc.descriptorSetCount = 1;
            alloc.pSetLayouts = &ds_;
            ok(t.vkAllocateDescriptorSets(d, &alloc, &set_));
        } catch (...) {
            destroy();
            throw;
        }
    }
    ~Compute() { destroy(); }
    Compute(const Compute &) = delete;
    Compute &operator=(const Compute &) = delete;
    void bind(std::span<const cynnl::vk::BufferSlice> buffers) {
        std::vector<VkDescriptorBufferInfo> bi(buffers.size());
        std::vector<VkWriteDescriptorSet> writes(buffers.size());
        for (uint32_t i = 0; i < buffers.size(); i++) {
            bi[i] = {buffers[i].buffer, buffers[i].offset, buffers[i].size};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set_;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &bi[i];
        }
        ctx_->table().vkUpdateDescriptorSets(ctx_->device(), uint32_t(writes.size()), writes.data(), 0,
                                             nullptr);
    }
    void record(VkCommandBuffer cmd, const void *push, uint32_t bytes, uint32_t groups,
                uint32_t groupsY = 1) {
        auto &t = ctx_->table();
        t.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        t.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set_, 0, nullptr);
        t.vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, push);
        t.vkCmdDispatch(cmd, groups, groupsY, 1);
    }

  private:
    static void ok(VkResult r) {
        if (r != VK_SUCCESS)
            throw std::runtime_error("CLI compute pipeline creation failed");
    }
    void destroy() {
        auto &t = ctx_->table();
        auto d = ctx_->device();
        if (pool_)
            t.vkDestroyDescriptorPool(d, pool_, nullptr);
        if (pipeline_)
            t.vkDestroyPipeline(d, pipeline_, nullptr);
        if (shader_)
            t.vkDestroyShaderModule(d, shader_, nullptr);
        if (layout_)
            t.vkDestroyPipelineLayout(d, layout_, nullptr);
        if (ds_)
            t.vkDestroyDescriptorSetLayout(d, ds_, nullptr);
    }
    const cynnl::vk::VkContext *ctx_;
    VkDescriptorSetLayout ds_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkShaderModule shader_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
};
} // namespace cynm::tools
