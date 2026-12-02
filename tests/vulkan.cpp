// SPDX-License-Identifier: MIT
#include "../tools/vulkan_host.hpp"
#include "cynm/bake/gpu.hpp"
#include "cynm/vk/material.hpp"
#include "inline_coopvec_spv.hpp"
#include "inline_fp16_spv.hpp"
#include <iostream>
#include <stdexcept>
namespace {
void require(bool b, const char *s) {
    if (!b)
        throw std::runtime_error(s);
}
void require(cynm::Status s) {
    if (!s)
        throw std::runtime_error(s.message);
}
cynnl::vk::GpuBuffer buffer(const cynnl::vk::VkContext &ctx, uint64_t size) {
    auto b = cynnl::vk::GpuBuffer::create(ctx, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    require(b.ok(), "buffer allocation");
    return std::move(b.value());
}
void multiScaleCheck(cynm::tools::VulkanHost &host, const cynm::MaterialAsset &asset) {
    constexpr uint32_t perLevel = 1024, count = perLevel * 4;
    const uint32_t id = cynm::inputDimension(asset.mode), od = cynm::outputDimension(asset.mode);
    std::vector<float> inputs(size_t(count) * id), outputs(size_t(count) * od);
    cynm::ReferenceMaterial ref;
    double naiveSum = 0, naiveSquared = 0;
    for (uint32_t level = 0; level < 4; level++)
        for (uint32_t i = 0; i < perLevel; i++) {
            cynm::SurfaceSample s{
                {std::fmod((i + .37f) * .61803398875f, 1.f), std::fmod((i + .61f) * .754877666f, 1.f)},
                float(level),
                {-.3f, 0, std::sqrt(.91f)},
                {.6f, 0, .8f}};
            auto f = cynm::makeFeatures(asset.mode, s);
            std::copy_n(f.begin(), id, inputs.begin() + size_t(level * perLevel + i) * id);
            if (level == 0) {
                float value = asset.mode == cynm::MaterialMode::NeuralBrdf
                                  ? ref.brdf(s).x
                                  : ref.parameters(s.uv, 0, s.wo).albedo.x;
                naiveSum += value;
                naiveSquared += value * value;
            }
        }
    auto in = buffer(host.context(), inputs.size() * 4), out = buffer(host.context(), outputs.size() * 4);
    require(in.uploadHost(inputs.data(), inputs.size() * 4));
    auto material = cynm::VkNeuralMaterial::create(host.context(), asset, host.queue(), host.pool(), count,
                                                   cynnl::ExecutionBackend::GpuFp16);
    require(material.ok(), "multiscale material");
    cynm::Status recorded;
    require(cynnl::vk::submitOneShot(host.context(), host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
        recorded = asset.mode == cynm::MaterialMode::NeuralBrdf
                       ? material.value().recordEvalBrdf(cmd, in.slice(), out.slice(), count)
                       : material.value().recordEvalParametric(cmd, in.slice(), out.slice(), count);
    }));
    require(recorded);
    require(out.downloadHost(outputs.data(), outputs.size() * 4));
    double coarseSum = 0, coarseSquared = 0;
    for (uint32_t i = 0; i < perLevel; i++) {
        float value = outputs[size_t(3 * perLevel + i) * od];
        coarseSum += value;
        coarseSquared += value * value;
    }
    const double naive = naiveSquared / perLevel - std::pow(naiveSum / perLevel, 2),
                 coarse = coarseSquared / perLevel - std::pow(coarseSum / perLevel, 2);
    std::cout << "LoD variance mode=" << uint32_t(asset.mode) << " unfiltered=" << naive
              << " neural-coarse=" << coarse << '\n';
    require(coarse < naive * .25, "coarse neural appearance reduces unfiltered UV variance");
    std::vector<float> raw(outputs.size());
    asset.network.infer(inputs, raw, count);
    for (uint32_t level = 0; level < 4; level++)
        for (uint32_t i = 0; i < perLevel; i++) {
            const uint32_t index = level * perLevel + i;
            if (asset.mode == cynm::MaterialMode::NeuralBrdf) {
                cynm::Vec3 wi{-.3f, 0, std::sqrt(.91f)}, wo{.6f, 0, .8f};
                float envelope = cynm::evalEnvelope(asset.guide, wi, wo);
                for (uint32_t j = 0; j < od; j++)
                    require(std::abs(outputs[size_t(index) * od + j] -
                                     cynm::saturate(raw[size_t(index) * od + j]) * envelope) < .003f,
                            "trained multiscale CPU GPU parity");
            } else
                for (uint32_t j = 0; j < od; j++)
                    require(std::abs(outputs[size_t(index) * od + j] - raw[size_t(index) * od + j]) < .003f,
                            "trained multiscale parameter parity");
        }
}
void inlineTest(cynm::tools::VulkanHost &host, const cynm::MaterialAsset &asset,
                const cynm::VkNeuralMaterial &material, cynnl::vk::BufferSlice in, cynnl::vk::BufferSlice out,
                uint32_t count, bool coop) {
    auto &ctx = host.context();
    auto &t = ctx.table();
    auto d = ctx.device();
    auto views = material.inlineBuffers();
    VkDescriptorSetLayoutBinding bindings[8]{};
    for (uint32_t i = 0; i < 8; i++)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayout ds = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    struct Cleanup {
        const VolkDeviceTable &t;
        VkDevice d;
        VkDescriptorSetLayout &ds;
        VkPipelineLayout &l;
        VkPipeline &p;
        VkShaderModule &s;
        VkDescriptorPool &pool;
        ~Cleanup() {
            if (pool)
                t.vkDestroyDescriptorPool(d, pool, nullptr);
            if (p)
                t.vkDestroyPipeline(d, p, nullptr);
            if (s)
                t.vkDestroyShaderModule(d, s, nullptr);
            if (l)
                t.vkDestroyPipelineLayout(d, l, nullptr);
            if (ds)
                t.vkDestroyDescriptorSetLayout(d, ds, nullptr);
        }
    } cleanup{t, d, ds, layout, pipeline, shader, pool};
    VkDescriptorSetLayoutCreateInfo dc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dc.bindingCount = 8;
    dc.pBindings = bindings;
    require(t.vkCreateDescriptorSetLayout(d, &dc, nullptr, &ds) == VK_SUCCESS, "inline layout");
    struct Push {
        uint32_t count, inputDim, outputDim, sliceCount, encodedDim, layers, width, optimal;
    };
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lc.setLayoutCount = 1;
    lc.pSetLayouts = &ds;
    lc.pushConstantRangeCount = 1;
    lc.pPushConstantRanges = &range;
    require(t.vkCreatePipelineLayout(d, &lc, nullptr, &layout) == VK_SUCCESS, "inline pipeline layout");
    VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sc.pCode = coop ? cynnl::shaders::kCynmInline_coopvecSpv : cynnl::shaders::kCynmInline_fp16Spv;
    sc.codeSize =
        coop ? sizeof(cynnl::shaders::kCynmInline_coopvecSpv) : sizeof(cynnl::shaders::kCynmInline_fp16Spv);
    require(t.vkCreateShaderModule(d, &sc, nullptr, &shader) == VK_SUCCESS, "inline shader");
    VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pc.layout = layout;
    pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pc.stage.module = shader;
    pc.stage.pName = "mainInline";
    require(t.vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &pc, nullptr, &pipeline) == VK_SUCCESS,
            "inline pipeline");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &ps;
    require(t.vkCreateDescriptorPool(d, &poolInfo, nullptr, &pool) == VK_SUCCESS, "inline pool");
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = pool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &ds;
    VkDescriptorSet set;
    require(t.vkAllocateDescriptorSets(d, &alloc, &set) == VK_SUCCESS, "inline set");
    cynnl::vk::BufferSlice bufs[8] = {views.slices,
                                      views.gridLevels,
                                      views.encodingHalf,
                                      coop ? views.coopVecLayers : views.layers,
                                      coop ? views.coopVecWeights : views.weightsHalf,
                                      in,
                                      out,
                                      coop ? views.coopVecBiases : views.weightsHalf};
    VkDescriptorBufferInfo bi[8];
    VkWriteDescriptorSet writes[8]{};
    for (uint32_t i = 0; i < 8; i++) {
        require(bufs[i].valid(), "zero-copy view valid");
        bi[i] = {bufs[i].buffer, bufs[i].offset, bufs[i].size};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bi[i];
    }
    t.vkUpdateDescriptorSets(d, 8, writes, 0, nullptr);
    const auto &n = material.network();
    Push push{count,
              n.inputDim(),
              n.outputDim(),
              uint32_t(asset.network.config().encoding.slices.size()),
              n.encodedDim(),
              asset.network.config().mlp.hiddenLayers + 1,
              asset.network.config().mlp.hiddenWidth,
              n.isCoopVecOptimalLayoutActive() ? 1u : 0u};
    require(cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
        t.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        t.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        t.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        t.vkCmdDispatch(cmd, (count + 63) / 64, 1, 1);
    }));
}
} // namespace
int main() {
    try {
        std::cout.setf(std::ios::unitbuf);
        cynm::tools::VulkanHost host;
        auto status = host.initialize();
        if (!status) {
            std::cerr << "SKIP: " << status.message << '\n';
            return 77;
        }
        auto &ctx = host.context();
        auto &caps = ctx.capabilities();
        std::cout << "GPU=" << caps.deviceName << " FP16=" << caps.supportsFp16
                  << " DP4a=" << caps.supportsDp4a << " CoopMat=" << caps.canUseCoopMat16x16x16
                  << " CoopVec=" << caps.supportsCoopVec << '\n';
        std::vector<cynnl::ExecutionBackend> backends{cynnl::ExecutionBackend::GpuFp16};
        if (caps.supportsDp4a)
            backends.push_back(cynnl::ExecutionBackend::GpuDp4a);
        if (caps.canUseCoopMat16x16x16)
            backends.push_back(cynnl::ExecutionBackend::GpuCoopMat);
        if (caps.supportsCoopVec)
            backends.push_back(cynnl::ExecutionBackend::GpuCoopVec);
        constexpr uint32_t count = 197;
        cynnl::Rng rng(42);
        for (auto mode : {cynm::MaterialMode::NeuralParametric, cynm::MaterialMode::NeuralBrdf}) {
            cynm::MaterialAsset a;
            a.mode = mode;
            a.profile = cynm::Profile::Small;
            auto n = cynnl::CpuNetwork::create(cynm::networkConfig(mode, a.profile));
            require(n.ok(), "network");
            a.network = std::move(n.value());
            uint32_t id = cynm::inputDimension(mode), od = cynm::outputDimension(mode);
            std::vector<float> input(count * id), reference(count * od), actual(count * od),
                rawReference(count * od);
            std::vector<cynm::SurfaceSample> surfaces;
            for (uint32_t i = 0; i < count; i++) {
                cynm::SurfaceSample s{{rng.nextUniform01(), rng.nextUniform01()},
                                      3 * rng.nextUniform01(),
                                      cynm::cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()}),
                                      cynm::cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()})};
                surfaces.push_back(s);
                auto f = cynm::makeFeatures(mode, s);
                std::copy_n(f.begin(), id, input.begin() + i * id);
                cynm::CpuNeuralMaterial cpu(a);
                if (mode == cynm::MaterialMode::NeuralParametric) {
                    auto p = cynm::packParameters(cpu.evalParametric(s.uv, s.lod, s.wo));
                    std::copy(p.begin(), p.end(), reference.begin() + i * od);
                } else {
                    auto c = cpu.evalBrdf(s);
                    reference[i * 3] = c.x;
                    reference[i * 3 + 1] = c.y;
                    reference[i * 3 + 2] = c.z;
                }
            }
            a.network.infer(input, rawReference, count);
            auto in = buffer(ctx, input.size() * 4), out = buffer(ctx, actual.size() * 4),
                 ind = buffer(ctx, 4);
            require(in.uploadHost(input.data(), input.size() * 4));
            uint32_t indirectCount = count - 13;
            require(ind.uploadHost(&indirectCount, 4));
            for (auto backend : backends) {
                auto m =
                    cynm::VkNeuralMaterial::create(ctx, a, host.queue(), host.pool(), count, backend, 64);
                require(m.ok(), "Vulkan material creation");
                require(m.value().network().activeInferBackend() == backend,
                        "requested backend must be active");
                cynm::Status record;
                require(cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
                    record = mode == cynm::MaterialMode::NeuralBrdf
                                 ? m.value().recordEvalBrdf(cmd, in.slice(), out.slice(), count)
                                 : m.value().recordEvalParametric(cmd, in.slice(), out.slice(), count);
                }));
                require(record);
                require(out.downloadHost(actual.data(), actual.size() * 4));
                float err = 0;
                for (size_t i = 0; i < actual.size(); i++)
                    err = std::max(err, std::abs(reference[i] - actual[i]) / (.01f + std::abs(reference[i])));
                std::cout << "parity mode=" << uint32_t(mode) << " backend=" << unsigned(backend)
                          << " maxRel=" << err << '\n';
                require(err < (backend == cynnl::ExecutionBackend::GpuDp4a ? .01f : .003f),
                        "CPU GPU decoded parity");
                if (mode == cynm::MaterialMode::NeuralBrdf) {
                    std::vector<float> sentinel(actual.size(), -123.f);
                    require(out.uploadHost(sentinel.data(), sentinel.size() * 4));
                    require(
                        cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
                            record = m.value().recordEvalBrdfIndirect(cmd, in.slice(), out.slice(),
                                                                      ind.slice(), count);
                        }));
                    require(record);
                    require(out.downloadHost(sentinel.data(), sentinel.size() * 4));
                    for (size_t i = 0; i < size_t(indirectCount) * od; i++)
                        require(std::abs(sentinel[i] - actual[i]) < 1e-5f, "indirect direct parity");
                    for (size_t i = size_t(indirectCount) * od; i < sentinel.size(); i++)
                        require(sentinel[i] == -123.f, "indirect tail untouched");
                    for (uint32_t value : {0u, count + 17u}) {
                        require(ind.uploadHost(&value, 4));
                        std::fill(sentinel.begin(), sentinel.end(), -123.f);
                        require(out.uploadHost(sentinel.data(), sentinel.size() * 4));
                        require(cynnl::vk::submitOneShot(
                            ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
                                record = m.value().recordEvalBrdfIndirect(cmd, in.slice(), out.slice(),
                                                                          ind.slice(), count);
                            }));
                        require(record);
                        require(out.downloadHost(sentinel.data(), sentinel.size() * 4));
                        for (size_t i = 0; i < sentinel.size(); i++)
                            require(value == 0 ? sentinel[i] == -123.f
                                               : std::abs(sentinel[i] - actual[i]) < 1e-5f,
                                    "indirect zero/capacity clamp");
                    }
                    require(ind.uploadHost(&indirectCount, 4));
                }
                if (backend == cynnl::ExecutionBackend::GpuFp16 ||
                    backend == cynnl::ExecutionBackend::GpuCoopVec) {
                    inlineTest(host, a, m.value(), in.slice(), out.slice(), count,
                               backend == cynnl::ExecutionBackend::GpuCoopVec);
                    require(out.downloadHost(actual.data(), actual.size() * 4));
                    float e = 0;
                    for (size_t i = 0; i < actual.size(); i++)
                        e = std::max(e, std::abs(actual[i] - rawReference[i]));
                    require(e < .003f, "zero-copy inline parity");
                }
                require(m.value().recycleDescriptors());
            }
        }
        cynm::GpuTraining training(ctx, host.queue(), host.pool());
        for (unsigned kind = 0; kind < 4; kind++)
            for (auto mode : {cynm::MaterialMode::NeuralBrdf, cynm::MaterialMode::NeuralParametric}) {
                cynm::BakeOptions o;
                o.mode = mode;
                o.backend = cynm::BakeBackend::Gpu;
                o.steps = 400;
                o.batchSize = 64;
                o.validationSamples = 128;
                auto result = cynm::distill(cynm::ReferenceMaterial(cynm::ReferenceKind(kind)), o, &training);
                require(result.ok(), "GPU distillation");
                auto q = result.value().quality;
                std::cout << "bake kind=" << kind << " mode=" << uint32_t(mode) << " PSNR=" << q.psnr
                          << " initial=" << q.initialPsnr << " RelMSE=" << q.relativeMse << '\n';
                require(q.psnr > q.initialPsnr + 2, "GPU held-out convergence");
                require(q.psnr > 18, "GPU quality floor");
                if (mode == cynm::MaterialMode::NeuralBrdf)
                    require(q.maxDirectionalAlbedo <= 1.05f, "GPU trained furnace");
                if (kind == 0)
                    multiScaleCheck(host, result.value());
            }
        std::cout << "Vulkan tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
