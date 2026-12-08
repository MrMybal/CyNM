// SPDX-License-Identifier: MIT
#include "bench_gpu.hpp"
#include "baseline_spv.hpp"
#include "compute.hpp"
#include "cynm/vk/material.hpp"
#include <cynnl/vk/profiler.hpp>
#include <iostream>
#include <stdexcept>
namespace cynm::tools {
namespace {
void must(cynnl::Status st) {
    if (!st)
        throw std::runtime_error(st.message);
}
cynnl::vk::GpuBuffer make(const cynnl::vk::VkContext &ctx, uint64_t size, bool host) {
    auto b = cynnl::vk::GpuBuffer::create(
        ctx, size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!b)
        throw std::runtime_error(b.status().message);
    return std::move(b.value());
}
cynnl::vk::GpuBuffer upload(VulkanHost &host, std::span<const float> data) {
    auto staging = make(host.context(), data.size_bytes(), true),
         device = make(host.context(), data.size_bytes(), false);
    must(staging.uploadHost(data.data(), data.size_bytes()));
    must(cynnl::vk::submitOneShot(host.context(), host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
        VkBufferCopy copy{0, 0, data.size_bytes()};
        host.context().table().vkCmdCopyBuffer(cmd, staging.handle(), device.handle(), 1, &copy);
        host.context().barrierTransferToCompute(cmd);
    }));
    return device;
}
} // namespace
void benchmarkGpu(VulkanHost &host, std::ostream &out, uint32_t samples) {
    auto &ctx = host.context();
    auto caps = ctx.capabilities();
    std::cerr << "GPU timestamps: " << caps.deviceName << '\n';
    std::vector<cynnl::ExecutionBackend> backends{cynnl::ExecutionBackend::GpuFp16};
    if (caps.supportsDp4a)
        backends.push_back(cynnl::ExecutionBackend::GpuDp4a);
    if (caps.canUseCoopMat16x16x16)
        backends.push_back(cynnl::ExecutionBackend::GpuCoopMat);
    if (caps.supportsCoopVec)
        backends.push_back(cynnl::ExecutionBackend::GpuCoopVec);
    std::vector<uint32_t> sizes =
        samples ? std::vector<uint32_t>{samples} : std::vector<uint32_t>{1920 * 1080, 2560 * 1440};
    out << "device,mode,profile,backend,samples,median_ms,min_ms,max_ms\n";
    for (auto mode : {MaterialMode::NeuralParametric, MaterialMode::NeuralBrdf})
        for (auto profile : {Profile::Tiny, Profile::Small, Profile::Medium}) {
            const uint32_t count = *std::max_element(sizes.begin(), sizes.end());
            MaterialAsset a;
            a.mode = mode;
            a.profile = profile;
            auto cpu = cynnl::CpuNetwork::create(networkConfig(mode, profile));
            if (!cpu)
                throw std::runtime_error(cpu.status().message);
            a.network = std::move(cpu.value());
            uint32_t id = inputDimension(mode), od = outputDimension(mode);
            std::vector<float> input(size_t(count) * id);
            cynnl::Rng rng(42);
            for (uint32_t i = 0; i < count; i++) {
                SurfaceSample s{{rng.nextUniform01(), rng.nextUniform01()},
                                3 * rng.nextUniform01(),
                                cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()}),
                                cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()})};
                auto f = makeFeatures(mode, s);
                std::copy_n(f.begin(), id, input.begin() + size_t(i) * id);
            }
            auto in = upload(host, input), output = make(ctx, uint64_t(count) * od * 4, false);
            auto profiler = cynnl::vk::VkTimestampProfiler::create(ctx, 2);
            if (!profiler)
                throw std::runtime_error(profiler.status().message);
            for (auto backend : backends) {
                auto material = VkNeuralMaterial::createAndUpload(ctx, a, host.queue(), host.pool(),
                                                                {.maxSamples = count, .backend = backend});
                if (!material)
                    throw std::runtime_error(material.status().message);
                if (material.value().network().activeInferBackend() != backend)
                    throw std::runtime_error("Requested benchmark backend was substituted");
                std::cerr << "mode=" << uint32_t(mode) << " profile=" << uint32_t(profile)
                          << " backend=" << uint32_t(backend) << '\n';
                for (auto measuredCount : sizes) {
                    std::vector<double> times;
                    for (unsigned iteration = 0; iteration < 9; iteration++) {
                        Status record;
                        must(cynnl::vk::submitOneShot(
                            ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
                                profiler.value().reset(cmd, 2);
                                profiler.value().writeTimestamp(cmd, 0);
                                record = mode == MaterialMode::NeuralBrdf
                                             ? material.value().recordEvalBrdf(cmd, in.slice(),
                                                                               output.slice(), measuredCount)
                                             : material.value().recordEvalParametric(
                                                   cmd, in.slice(), output.slice(), measuredCount);
                                profiler.value().writeTimestamp(cmd, 1);
                            }));
                        must(record);
                        auto ticks = profiler.value().readResults(2);
                        if (!ticks)
                            throw std::runtime_error(ticks.status().message);
                        if (iteration >= 2)
                            times.push_back(profiler.value().ticksToMs(ticks.value()[0], ticks.value()[1]));
                    }
                    std::sort(times.begin(), times.end());
                    out << '"' << caps.deviceName << "\"," << uint32_t(mode) << ',' << uint32_t(profile)
                        << ',' << uint32_t(backend) << ',' << measuredCount << ',' << times[times.size() / 2]
                        << ',' << times.front() << ',' << times.back() << '\n';
                    out.flush();
                }
            }
        }
    Compute baseline(ctx, cynm::shaders::getBaselineSpv(), "mainBaseline", 2, 16);
    for (auto count : sizes) {
        std::vector<float> input(size_t(count) * 12);
        cynnl::Rng rng(42);
        for (uint32_t i = 0; i < count; i++) {
            auto wi = cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()}),
                 wo = cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()});
            float *f = input.data() + size_t(i) * 12;
            f[0] = rng.nextUniform01();
            f[1] = rng.nextUniform01();
            f[2] = 3 * rng.nextUniform01();
            f[3] = wi.x;
            f[4] = wi.y;
            f[5] = wi.z;
            f[6] = wo.x;
            f[7] = wo.y;
            f[8] = wo.z;
        }
        auto in = upload(host, input), output = make(ctx, uint64_t(count) * 12, false);
        cynnl::vk::BufferSlice buffers[] = {in.slice(), output.slice()};
        baseline.bind(buffers);
        auto profiler = cynnl::vk::VkTimestampProfiler::create(ctx, 2);
        if (!profiler)
            throw std::runtime_error(profiler.status().message);
        for (uint32_t heavy = 0; heavy < 2; heavy++) {
            struct Push {
                uint32_t count, heavy, p0, p1;
            };
            Push push{count, heavy, 0, 0};
            std::vector<double> times;
            for (unsigned i = 0; i < 9; i++) {
                must(cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
                    profiler.value().reset(cmd, 2);
                    profiler.value().writeTimestamp(cmd, 0);
                    baseline.recordLinear(cmd, &push, sizeof(push), (count + 63) / 64);
                    profiler.value().writeTimestamp(cmd, 1);
                }));
                auto ticks = profiler.value().readResults(2);
                if (!ticks)
                    throw std::runtime_error(ticks.status().message);
                if (i >= 2)
                    times.push_back(profiler.value().ticksToMs(ticks.value()[0], ticks.value()[1]));
            }
            std::sort(times.begin(), times.end());
            out << '"' << caps.deviceName << "\",0,0," << (heavy ? "reference-heavy" : "fallback-ggx") << ','
                << count << ',' << times[3] << ',' << times.front() << ',' << times.back() << '\n';
            out.flush();
        }
    }
}
} // namespace cynm::tools
