// SPDX-License-Identifier: MIT
#include "../tools/compute.hpp"
#include "../tools/vulkan_host.hpp"
#include "cynm/bake/gpu.hpp"
#include "cynm/vk/material.hpp"
#include "analytic_spv.hpp"
#include "inline_coopvec_addr_spv.hpp"
#include "inline_coopvec_spv.hpp"
#include "inline_fp16_addr_spv.hpp"
#include "inline_fp16_spv.hpp"
#include <cmath>
#include <cstdlib>
#include <cynnl/core/executor.hpp>
#include <cynnl/core/host_allocator.hpp>
#include <iostream>
#include <stdexcept>
#include <string_view>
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
    auto material = cynm::VkNeuralMaterial::createAndUpload(
        host.context(), asset, host.queue(), host.pool(),
        {.maxSamples = count, .backend = cynnl::ExecutionBackend::GpuFp16});
    require(material.ok(), "multiscale material");
    cynm::Status recorded;
    require(cynnl::vk::submitOneShot(host.context(), host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
        recorded = asset.mode == cynm::MaterialMode::NeuralBrdf
                       ? material.value().recordEvalBrdf(cmd, in.slice(), out.slice(), count)
                       : material.value().recordEvalParametric(cmd, in.slice(), out.slice(), count);
        host.context().barrierToHost(cmd);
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
// The analytic helpers exist twice (C++ for the baker and CPU material, Slang for host shaders):
// compare them on random inputs for every reference so neither copy drifts silently.
void analyticParity(cynm::tools::VulkanHost &host) {
    auto &ctx = host.context();
    constexpr uint32_t perKind = 1024, count = perKind * 4;
    std::vector<float> inputs(size_t(count) * 32), outputs(size_t(count) * 32);
    cynnl::Rng rng(7);
    for (uint32_t i = 0; i < count; i++) {
        float *f = inputs.data() + size_t(i) * 32;
        const cynm::ReferenceMaterial ref{cynm::ReferenceKind(i / perKind)};
        auto wi = cynm::cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()}),
             wo = cynm::cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()});
        auto g = cynm::sanitize(ref.guide());
        float values[31] = {float(i / perKind), rng.nextUniform01(), rng.nextUniform01(), 3 * rng.nextUniform01(),
                            wi.x, wi.y, wi.z, wo.x, wo.y, wo.z, rng.nextUniform01(), rng.nextUniform01(),
                            rng.nextUniform01()};
        for (uint32_t j = 0; j < 14; j++)
            values[13 + j] = 1.4f * rng.nextUniform01() - .2f; // also exercises the decode clamps
        values[27] = g.diffuseWeight;
        values[28] = g.specRoughness;
        values[29] = g.coatWeight;
        values[30] = g.coatRoughness;
        std::copy_n(values, 31, f);
    }
    auto in = buffer(ctx, inputs.size() * 4), out = buffer(ctx, outputs.size() * 4);
    require(in.uploadHost(inputs.data(), inputs.size() * 4));
    cynnl::vk::BufferSlice buffers[] = {in.slice(), out.slice()};
    cynm::tools::Compute kernel(ctx, cynm::shaders::getAnalyticSpv(), "mainAnalytic", 2, 16);
    kernel.bind(buffers);
    const uint32_t push[4] = {count, 0, 0, 0};
    require(cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
        ctx.barrierAllComputeTransfer(cmd);
        kernel.record(cmd, push, sizeof(push), (count + 63) / 64);
        ctx.barrierToHost(cmd);
    }));
    require(out.downloadHost(outputs.data(), outputs.size() * 4));
    float worst = 0;
    const char *worstName = "";
    auto compare = [&](float cpu, float gpu, const char *name) {
        float e = std::abs(cpu - gpu) / (1e-3f + std::abs(cpu));
        if (!(e <= worst)) {
            worst = std::isfinite(e) ? e : 1e30f;
            worstName = name;
        }
    };
    for (uint32_t i = 0; i < count; i++) {
        const float *f = inputs.data() + size_t(i) * 32, *o = outputs.data() + size_t(i) * 32;
        const cynm::ReferenceMaterial ref{cynm::ReferenceKind(i / perKind)};
        cynm::Vec3 wi{f[4], f[5], f[6]}, wo{f[7], f[8], f[9]};
        cynm::Guide g{f[27], f[28], f[29], f[30]};
        cynm::SurfaceSample s{{f[1], f[2]}, f[3], wi, wo};
        auto pbr = cynm::evalPbr(cynm::unpackParameters(f + 13), wi, wo);
        compare(pbr.x, o[0], "evalPbr");
        compare(pbr.y, o[1], "evalPbr");
        compare(pbr.z, o[2], "evalPbr");
        compare(cynm::evalEnvelope(g, wi, wo), o[3], "evalEnvelope");
        compare(cynm::guidePdf(g, wi, wo), o[4], "guidePdf");
        auto sample = cynm::sampleGuide(g, wo, f[10], {f[11], f[12]});
        if (sample.aboveSurface) {
            compare(sample.wi.x, o[5], "sampleGuide wi");
            compare(sample.wi.y, o[6], "sampleGuide wi");
            compare(sample.wi.z, o[7], "sampleGuide wi");
            compare(sample.pdf, o[8], "sampleGuide pdf");
        }
        auto packed = cynm::packParameters(ref.parameters(s.uv, s.lod, wo));
        for (uint32_t j = 0; j < 14; j++)
            compare(packed[j], o[9 + j], "reference parameters");
        auto brdf = ref.brdf(s);
        compare(brdf.x, o[23], "reference BRDF");
        compare(brdf.y, o[24], "reference BRDF");
        compare(brdf.z, o[25], "reference BRDF");
        auto rg = ref.guide();
        compare(rg.diffuseWeight, o[26], "reference guide");
        compare(rg.specRoughness, o[27], "reference guide");
        compare(rg.coatWeight, o[28], "reference guide");
        compare(rg.coatRoughness, o[29], "reference guide");
        compare(cynm::powerHeuristic(f[3], f[10]), o[30], "powerHeuristic");
    }
    std::cout << "analytic C++/Slang parity maxRel=" << worst << " (" << worstName << ")" << std::endl;
    require(worst < 2e-3f, "analytic C++/Slang parity");
}
// Host-visible staging range the test owns, as an engine owns its upload ring.
struct Staging {
    cynnl::vk::GpuBuffer buffer;
    void *mapped = nullptr;
    Staging(const cynnl::vk::VkContext &ctx, uint64_t bytes) {
        auto b = cynnl::vk::GpuBuffer::create(ctx, bytes,
                                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        require(b.ok(), "staging allocation");
        buffer = std::move(b.value());
        require(ctx.table().vkMapMemory(ctx.device(), buffer.memory(), buffer.memoryOffset(), bytes, 0, &mapped) ==
                    VK_SUCCESS,
                "staging map");
    }
    cynnl::vk::StagingRange range() const { return {buffer.slice(), mapped}; }
};
// The material as a host shader sees it (tests/inline.slang): bound buffers or a CynmInlineMaterial
// record at a device address, FP16 or CoopVec variant. Checks the raw network outputs against the CPU
// network and the BRDF value against the CPU material.
void inlineTest(cynm::tools::VulkanHost &host, const cynm::VkNeuralMaterial &material,
                const std::vector<cynm::SurfaceSample> &surfaces, const std::vector<float> &rawReference,
                const std::vector<cynm::Vec3> &brdfReference, bool coop, bool addresses) {
    auto &ctx = host.context();
    const uint32_t count = uint32_t(surfaces.size()), od = cynm::outputDimension(material.mode());
    std::vector<float> samples(size_t(count) * 9 + 4);
    for (uint32_t i = 0; i < count; i++) {
        const auto &s = surfaces[i];
        const float v[9] = {s.uv.x, s.uv.y, s.lod, s.wi.x, s.wi.y, s.wi.z, s.wo.x, s.wo.y, s.wo.z};
        std::copy_n(v, 9, samples.begin() + size_t(i) * 9);
    }
    const auto guide = material.inlineGuide();
    std::copy(guide.begin(), guide.end(), samples.begin() + size_t(count) * 9);
    auto in = buffer(ctx, samples.size() * 4), out = buffer(ctx, size_t(count) * (od + 3) * 4),
         dummy = buffer(ctx, 256);
    require(in.uploadHost(samples.data(), samples.size() * 4));
    std::vector<float> sentinel(size_t(count) * (od + 3), -123.f);
    require(out.uploadHost(sentinel.data(), sentinel.size() * 4));
    // Bindings 1..8 are the CynnlInlineBuffers fields; a network without CoopVec buffers binds a
    // placeholder there (the FP16 path never reads it).
    using B = cynnl::vk::InlineBinding;
    const auto bindings = material.inlineBindings();
    std::vector<cynnl::vk::BufferSlice> buffers{material.inlineDesc()};
    for (B b : {B::EncodingSlices, B::GridLevels, B::EncodingParamsFp16, B::MlpLayers, B::MlpFp16, B::CoopLayers,
                B::CoopWeights, B::CoopBiases})
        buffers.push_back(bindings[b].valid() ? bindings[b] : dummy.slice());
    buffers.push_back(in.slice());
    buffers.push_back(out.slice());
    cynnl::vk::GpuBuffer record;
    struct Push {
        uint32_t count, mode;
        uint64_t material;
    } push{count, uint32_t(material.mode()), 0};
    if (addresses) {
        auto im = material.inlineMaterial();
        require(im.ok(), "inline material record");
        auto r = cynnl::vk::GpuBuffer::create(ctx, sizeof(cynm::InlineMaterial),
                                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        require(r.ok(), "record buffer");
        record = std::move(r.value());
        require(record.uploadHost(&im.value(), sizeof(cynm::InlineMaterial)));
        push.material = record.deviceAddress();
        require(push.material != 0, "record address");
    }
    std::span<const uint32_t> spirv = coop ? (addresses ? cynm::shaders::getInlineCoopvecAddrSpv()
                                                        : cynm::shaders::getInlineCoopvecSpv())
                                           : (addresses ? cynm::shaders::getInlineFp16AddrSpv()
                                                        : cynm::shaders::getInlineFp16Spv());
    cynm::tools::Compute kernel(ctx, spirv, "mainInline", uint32_t(buffers.size()), sizeof(Push));
    kernel.bind(buffers);
    require(cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
        ctx.barrierAllComputeTransfer(cmd);
        kernel.record(cmd, &push, sizeof(push), (count + 63) / 64);
        ctx.barrierToHost(cmd);
    }));
    std::vector<float> result(sentinel.size());
    require(out.downloadHost(result.data(), result.size() * 4));
    float rawError = 0, brdfError = 0;
    for (uint32_t i = 0; i < count; i++) {
        for (uint32_t j = 0; j < od; j++)
            rawError = std::max(rawError, std::abs(result[size_t(i) * (od + 3) + j] - rawReference[size_t(i) * od + j]));
        const float *f = result.data() + size_t(i) * (od + 3) + od;
        const cynm::Vec3 r = brdfReference[i];
        for (auto [gpu, cpu] : {std::pair{f[0], r.x}, std::pair{f[1], r.y}, std::pair{f[2], r.z}}) {
            const float e = std::abs(gpu - cpu) / (.01f + std::abs(cpu));
            brdfError = std::isfinite(e) ? std::max(brdfError, e) : 1e30f;
        }
    }
    std::cout << "inline mode=" << uint32_t(material.mode())
              << " backend=" << cynnl::executionBackendName(material.network().activeInferBackend())
              << " shader=" << (coop ? "coopvec" : "common") << (addresses ? "+addresses" : "+buffers")
              << " rawMaxAbs=" << rawError << " brdfMaxRel=" << brdfError << '\n';
    require(rawError < .003f, "inline network parity");
    require(brdfError < .02f, "inline material parity");
}
void run(cynm::tools::VulkanHost &host) {
        auto &ctx = host.context();
        auto &caps = ctx.capabilities();
        // Device addresses for the inline record, as Cyveyl's path hooks read materials.
        const bool addresses = caps.supportsBufferDeviceAddress && caps.supportsInt64;
        // Known issue (CyNNL 0.4.0 + Mesa llvmpipe): the inline FP16 MLP read through device addresses
        // faults on llvmpipe with CyNM's networks (a layer offset read as garbage, a load ~2 GB past
        // the FP16 weights), while it matches the CPU on NVIDIA. CyNNL's own address test passes there
        // with another network shape. The shader through addresses is skipped on a software device
        // unless CYNM_VK_INLINE_ADDRESSES_ON_CPU=1 (to reproduce it).
        const char *forceCpu = std::getenv("CYNM_VK_INLINE_ADDRESSES_ON_CPU");
        const bool inlineAddresses =
            addresses && (!host.cpuDevice() || (forceCpu != nullptr && std::string_view(forceCpu) == "1"));
        std::cout << "GPU=" << caps.deviceName << " Vulkan=" << VK_API_VERSION_MAJOR(host.apiVersion()) << '.'
                  << VK_API_VERSION_MINOR(host.apiVersion()) << " FP16=" << caps.supportsFp16
                  << " DP4a=" << caps.supportsDp4a << " CoopMat=" << caps.canUseCoopMat16x16x16
                  << " CoopVec=" << caps.supportsCoopVec << " addresses=" << addresses
                  << " commonPathForced=" << host.commonPath() << " spirvFiles=" << host.spirvFromFiles() << '\n';
        if (addresses && !inlineAddresses)
            std::cout << "inline shader through device addresses skipped on a software device "
                         "(known llvmpipe fault; CYNM_VK_INLINE_ADDRESSES_ON_CPU=1 runs it)\n";
        if (host.commonPath())
            require(!caps.supportsCoopVec && !caps.supportsCoopMat, "common path forced");
        analyticParity(host);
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
            std::vector<cynm::Vec3> brdfReference;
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
                    auto param = cpu.evalParametric(s.uv, s.lod, s.wo);
                    auto p = cynm::packParameters(param);
                    std::copy(p.begin(), p.end(), reference.begin() + i * od);
                    brdfReference.push_back(cynm::evalPbr(param, s.wi, s.wo));
                } else {
                    brdfReference.push_back(cpu.evalBrdf(s));
                    auto c = cpu.evalBrdf(s);
                    reference[i * 3] = c.x;
                    reference[i * 3 + 1] = c.y;
                    reference[i * 3 + 2] = c.z;
                }
            }
            a.network.infer(input, rawReference, count);
            auto in = buffer(ctx, input.size() * 4), out = buffer(ctx, actual.size() * 4),
                 ind = buffer(ctx, 16);
            require(in.uploadHost(input.data(), input.size() * 4));
            // CyNNL 0.3 accepts count slices at any 4-byte offset: keep the count off alignment.
            const auto countSlice = ind.slice(4, 4);
            uint32_t indirectCount = count - 13;
            require(ind.uploadHost(&indirectCount, 4, 4));
            for (auto backend : backends) {
                // create() records and submits nothing; the weights go up in the same command buffer
                // as the first evaluation, from a staging range the host owns.
                auto m = cynm::VkNeuralMaterial::create(
                    ctx, a, {.maxSamples = count, .backend = backend, .maxDispatchSamples = 64,
                             .deviceAddresses = addresses});
                require(m.ok(), "Vulkan material creation");
                require(m.value().network().activeInferBackend() == backend,
                        "requested backend must be active");
                Staging staging(ctx, m.value().uploadStagingBytes());
                cynm::Status record, early;
                require(cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
                    early = m.value().recordEvalBrdf(cmd, in.slice(), out.slice(), count);
                    record = m.value().recordUpload(cmd, a, staging.range());
                    if (!record)
                        return;
                    record = mode == cynm::MaterialMode::NeuralBrdf
                                 ? m.value().recordEvalBrdf(cmd, in.slice(), out.slice(), count)
                                 : m.value().recordEvalParametric(cmd, in.slice(), out.slice(), count);
                    ctx.barrierToHost(cmd);
                }));
                require(!early, "evaluation before recordUpload is refused");
                require(record);
                require(out.downloadHost(actual.data(), actual.size() * 4));
                std::cout << "material device memory=" << m.value().allocatedDeviceMemoryBytes() << " bytes\n";
                float err = 0;
                for (size_t i = 0; i < actual.size(); i++)
                    err = std::max(err, std::abs(reference[i] - actual[i]) / (.01f + std::abs(reference[i])));
                std::cout << "parity mode=" << uint32_t(mode) << " backend=" << cynnl::executionBackendName(backend)
                          << " maxRel=" << err << '\n';
                require(err < (backend == cynnl::ExecutionBackend::GpuDp4a ? .01f : .003f),
                        "CPU GPU decoded parity");
                if (mode == cynm::MaterialMode::NeuralBrdf) {
                    std::vector<float> sentinel(actual.size(), -123.f);
                    require(out.uploadHost(sentinel.data(), sentinel.size() * 4));
                    require(
                        cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
                            record = m.value().recordEvalBrdfIndirect(cmd, in.slice(), out.slice(),
                                                                      countSlice, count);
                            ctx.barrierToHost(cmd);
                        }));
                    require(record);
                    require(out.downloadHost(sentinel.data(), sentinel.size() * 4));
                    for (size_t i = 0; i < size_t(indirectCount) * od; i++)
                        require(std::abs(sentinel[i] - actual[i]) < 1e-5f, "indirect direct parity");
                    for (size_t i = size_t(indirectCount) * od; i < sentinel.size(); i++)
                        require(sentinel[i] == -123.f, "indirect tail untouched");
                    for (uint32_t value : {0u, count + 17u}) {
                        require(ind.uploadHost(&value, 4, 4));
                        std::fill(sentinel.begin(), sentinel.end(), -123.f);
                        require(out.uploadHost(sentinel.data(), sentinel.size() * 4));
                        require(cynnl::vk::submitOneShot(
                            ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
                                record = m.value().recordEvalBrdfIndirect(cmd, in.slice(), out.slice(),
                                                                          countSlice, count);
                                ctx.barrierToHost(cmd);
                            }));
                        require(record);
                        require(out.downloadHost(sentinel.data(), sentinel.size() * 4));
                        for (size_t i = 0; i < sentinel.size(); i++)
                            require(value == 0 ? sentinel[i] == -123.f
                                               : std::abs(sentinel[i] - actual[i]) < 1e-5f,
                                    "indirect zero/capacity clamp");
                    }
                    require(ind.uploadHost(&indirectCount, 4, 4));
                    // Many records in one command buffer: no descriptor set may be overwritten in flight.
                    std::fill(sentinel.begin(), sentinel.end(), -123.f);
                    require(out.uploadHost(sentinel.data(), sentinel.size() * 4));
                    require(cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
                        for (uint32_t r = 0; r < 300 && record; r++)
                            record = r % 2 ? m.value().recordEvalBrdf(cmd, in.slice(), out.slice(), count)
                                           : m.value().recordEvalBrdfIndirect(cmd, in.slice(), out.slice(),
                                                                              countSlice, count);
                        ctx.barrierToHost(cmd);
                    }));
                    require(record);
                    require(out.downloadHost(sentinel.data(), sentinel.size() * 4));
                    for (size_t i = 0; i < sentinel.size(); i++)
                        require(std::abs(sentinel[i] - actual[i]) < 1e-5f, "300 records in one command buffer");
                }
                // One host shader, its common and CoopVec variants (the latter falls back to FP16 on a
                // network without CoopVec), through bound buffers and through device addresses.
                if (backend == cynnl::ExecutionBackend::GpuFp16 ||
                    backend == cynnl::ExecutionBackend::GpuCoopVec)
                    for (bool coop : {false, true})
                        for (bool viaAddresses : {false, true})
                            if ((!coop || caps.supportsCoopVec) && (!viaAddresses || inlineAddresses))
                                inlineTest(host, m.value(), surfaces, rawReference, brdfReference, coop,
                                           viaAddresses);
            }
        }
        cynm::GpuTraining training(ctx, host.queue());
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
                std::cout << "bake kind=" << kind << " mode=" << uint32_t(mode) << " loss=" << q.finalLoss
                          << " PSNR=" << q.psnr
                          << " initial=" << q.initialPsnr << " RelMSE=" << q.relativeMse << '\n';
                require(q.psnr > q.initialPsnr + 2, "GPU held-out convergence");
                require(training.skippedSteps() == 0, "no skipped GPU optimizer step");
                require(std::isfinite(q.finalLoss) && q.finalLoss > 0, "GPU loss read back");
                require(q.psnr > 18, "GPU quality floor");
                if (mode == cynm::MaterialMode::NeuralBrdf)
                    require(q.maxDirectionalAlbedo <= 1.05f, "GPU trained furnace");
                if (kind == 0)
                    multiScaleCheck(host, result.value());
            }
}
} // namespace
int main() {
    try {
        std::cout.setf(std::ios::unitbuf);
        {
            cynm::tools::VulkanHost host;
            auto status = host.initialize();
            if (!status) {
                std::cerr << "SKIP: " << status.message << '\n';
                return 77;
            }
            run(host);
            // Cyngine counts what is left when it quits: every Vulkan host allocation went through the
            // context's allocation callbacks and was freed with the objects.
            const int64_t live = host.releaseContext();
            std::cout << "Vulkan host allocations left after the context=" << live << '\n';
            require(live == 0, "no Vulkan host allocation left at exit");
        }
        cynnl::shutdownThreadPool();
        const auto memory = cynnl::hostMemoryStats();
        std::cout << "CyNNL host memory left=" << memory.allocatedBytes << " peak=" << memory.peakBytes << '\n';
        require(memory.allocatedBytes == 0 && memory.allocationCount == 0, "no CyNNL host memory left at exit");
        std::cout << "Vulkan tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
