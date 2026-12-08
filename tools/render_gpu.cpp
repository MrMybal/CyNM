// SPDX-License-Identifier: MIT
#include "render_gpu.hpp"
#include "compute.hpp"
#include "cynm/vk/material.hpp"
#include "render_spv.hpp"
#include <fstream>
#include <iostream>
namespace cynm::tools {
void renderGpu(VulkanHost &host, const std::filesystem::path &directory, const MaterialAsset &param,
               const MaterialAsset &brdf, uint32_t size, uint32_t spp, bool path) {
    auto &ctx = host.context();
    auto make = [&](uint64_t bytes) {
        auto b = cynnl::vk::GpuBuffer::create(ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!b)
            throw std::runtime_error(b.status().message);
        return std::move(b.value());
    };
    auto pixels = make(uint64_t(size) * size * 16), fallback = make(14 * 4);
    auto fb = packParameters(brdf.fallback);
    requireVk(fallback.uploadHost(fb.data(), fb.size() * 4));
    Compute shader(ctx, cynm::shaders::getRenderSpv(), "mainRender", 8, 64);
    std::vector<float> output(size_t(size) * size * 4);
    const char *names[] = {"ref_heavy.ppm", "cynm_mode1_parametric.ppm", "cynm_mode2_brdf.ppm",
                           "fallback_ggx.ppm"};
    // Kinds 0 (reference) and 3 (analytic fallback) never read the network: they bind the BRDF
    // material's views, so only the two neural materials are created.
    auto createMaterial = [&](const MaterialAsset &asset) {
        auto m = VkNeuralMaterial::createAndUpload(ctx, asset, host.queue(), host.pool(),
                                                  {.maxSamples = 1, .backend = cynnl::ExecutionBackend::GpuFp16});
        if (!m)
            throw std::runtime_error(m.status().message);
        return std::move(m.value());
    };
    VkNeuralMaterial materials[2] = {createMaterial(param), createMaterial(brdf)};
    for (uint32_t kind = 0; kind < 4; kind++) {
        const auto &asset = kind == 1 ? param : brdf;
        const auto &material = materials[kind == 1 ? 0 : 1];
        std::vector<cynnl::vk::BufferSlice> buffers{material.inlineDesc()};
        for (auto &b : material.inlineBindings().forPath(cynnl::vk::InlinePath::Fp16))
            buffers.push_back(b);
        buffers.push_back(pixels.slice());
        buffers.push_back(fallback.slice());
        shader.bind(buffers);
        auto g = sanitize(brdf.guide), sg = sanitize(brdf.samplingGuide);
        struct Push {
            uint32_t size, spp, kind, path, mode, pad0, pad1, pad2;
            float guide[4], proposal[4];
        };
        static_assert(sizeof(Push) == 64);
        Push push{size,
                  spp,
                  kind,
                  path ? 1u : 0u,
                  uint32_t(asset.mode),
                  0,
                  0,
                  0,
                  {g.diffuseWeight, g.specRoughness, g.coatWeight, g.coatRoughness},
                  {sg.diffuseWeight, sg.specRoughness, sg.coatWeight, sg.coatRoughness}};
        requireVk(cynnl::vk::submitOneShot(ctx, host.queue(), host.pool(), [&](VkCommandBuffer cmd) {
            shader.record(cmd, &push, sizeof(push), (size + 7) / 8, (size + 7) / 8);
            ctx.barrierToHost(cmd);
        }));
        requireVk(pixels.downloadHost(output.data(), output.size() * 4));
        std::ofstream f(directory / names[kind], std::ios::binary);
        if (!f)
            throw std::runtime_error("Cannot create GPU image");
        f << "P6\n" << size << ' ' << size << "\n255\n";
        for (size_t i = 0; i < output.size(); i += 4) {
            unsigned char rgb[3];
            for (unsigned j = 0; j < 3; j++) {
                float v = output[i + j];
                if (!std::isfinite(v))
                    throw std::runtime_error("Non-finite GPU radiance");
                rgb[j] = static_cast<unsigned char>(255 * std::pow(saturate(v / (1 + v)), 1 / 2.2f) + .5f);
            }
            f.write(reinterpret_cast<char *>(rgb), 3);
        }
        if (!f)
            throw std::runtime_error("GPU image write failed");
        std::cerr << "GPU rendered " << names[kind] << '\n';
    }
}
} // namespace cynm::tools
