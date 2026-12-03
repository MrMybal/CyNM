// SPDX-License-Identifier: MIT
#include "../tools/compute.hpp"
#include "../tools/vulkan_host.hpp"
#include "cynm/bake/gpu.hpp"
#include "cynm/vk/material.hpp"
#include "analytic_spv.hpp"
#include "inline_coopvec_spv.hpp"
#include "inline_fp16_spv.hpp"
#include <cmath>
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
void inlineTest(cynm::tools::VulkanHost &host, const cynm::VkNeuralMaterial &material, cynnl::vk::BufferSlice in,
                cynnl::vk::BufferSlice out, uint32_t count, bool coop) {
    auto &ctx = host.context();
    const auto path = coop ? cynnl::vk::InlinePath::CoopVec : cynnl::vk::InlinePath::Fp16;
    require(!coop || material.network().config().mlp.hiddenWidth == 32, "inline CoopVec test kernel is built for width 32");
    std::vector<cynnl::vk::BufferSlice> buffers{material.inlineDesc()};
    for (auto &b : material.inlineBindings().forPath(path)) {
        require(b.valid(), "zero-copy view valid");
        buffers.push_back(b);
    }
    buffers.push_back(in);
    buffers.push_back(out);
    cynm::tools::Compute kernel(ctx, coop ? cynm::shaders::getInlineCoopvecSpv() : cynm::shaders::getInlineFp16Spv(),
                                "mainInline", uint32_t(buffers.size()), 16);
    kernel.bind(buffers);
    const uint32_t push[4] = {count, 0, 0, 0};
    require(cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
        ctx.barrierAllComputeTransfer(cmd);
        kernel.record(cmd, push, sizeof(push), (count + 63) / 64);
        ctx.barrierToHost(cmd);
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
                 ind = buffer(ctx, 16);
            require(in.uploadHost(input.data(), input.size() * 4));
            // CyNNL 0.3 accepts count slices at any 4-byte offset: keep the count off alignment.
            const auto countSlice = ind.slice(4, 4);
            uint32_t indirectCount = count - 13;
            require(ind.uploadHost(&indirectCount, 4, 4));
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
                    ctx.barrierToHost(cmd);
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
                if (backend == cynnl::ExecutionBackend::GpuFp16 ||
                    backend == cynnl::ExecutionBackend::GpuCoopVec) {
                    inlineTest(host, m.value(), in.slice(), out.slice(), count,
                               backend == cynnl::ExecutionBackend::GpuCoopVec);
                    require(out.downloadHost(actual.data(), actual.size() * 4));
                    float e = 0;
                    for (size_t i = 0; i < actual.size(); i++)
                        e = std::max(e, std::abs(actual[i] - rawReference[i]));
                    require(e < .003f, "zero-copy inline parity");
                }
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
        std::cout << "Vulkan tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
