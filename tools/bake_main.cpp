// SPDX-License-Identifier: MIT
#include "cynm/bake/bake.hpp"
#include <charconv>
#include <iostream>
#ifdef CYNM_HAS_VULKAN
#include "cynm/bake/gpu.hpp"
#include "vulkan_host.hpp"
#endif
namespace {
template <class T = uint32_t> T number(const std::string &s) {
    T n = 0;
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc{} || p != s.data() + s.size())
        throw std::runtime_error("Invalid integer: " + s);
    return n;
}
cynm::ReferenceKind reference(const std::string &s) {
    for (unsigned i = 0; i < 4; i++) {
        cynm::ReferenceMaterial r{cynm::ReferenceKind(i)};
        if (r.name() == s)
            return r.kind();
    }
    throw std::runtime_error("Unknown reference: " + s);
}
} // namespace
int main(int argc, char **argv) {
    try {
        cynm::BakeOptions o;
        cynm::ReferenceKind kind = cynm::ReferenceKind::CarPaint;
        std::string output = "material.cynm";
        bool all = false;
        for (int i = 1; i < argc; i++) {
            std::string k = argv[i];
            if (k == "--help") {
                std::cout << "cynm-bake --reference car-paint|velvet|brushed-metal|woven-cloth --mode "
                             "parametric|brdf --profile tiny|small|medium --backend auto|gpu|cpu --steps N "
                             "--batch N --seed N (64-bit) --validation-samples N --qat --output file.cynm\n"
                             "          [--all (output directory)]\n";
                return 0;
            }
            if (k == "--qat") {
                o.qat = true;
                continue;
            }
            if (k == "--all") {
                all = true;
                continue;
            }
            if (i + 1 == argc)
                throw std::runtime_error("Missing value for " + k);
            std::string v = argv[++i];
            if (k == "--reference")
                kind = reference(v);
            else if (k == "--output")
                output = v;
            else if (k == "--steps")
                o.steps = number(v);
            else if (k == "--batch")
                o.batchSize = number(v);
            else if (k == "--seed")
                o.seed = number<uint64_t>(v);
            else if (k == "--validation-samples")
                o.validationSamples = number(v);
            else if (k == "--mode") {
                if (v == "parametric")
                    o.mode = cynm::MaterialMode::NeuralParametric;
                else if (v == "brdf")
                    o.mode = cynm::MaterialMode::NeuralBrdf;
                else
                    throw std::runtime_error("Unknown mode");
            } else if (k == "--profile") {
                if (v == "tiny")
                    o.profile = cynm::Profile::Tiny;
                else if (v == "small")
                    o.profile = cynm::Profile::Small;
                else if (v == "medium")
                    o.profile = cynm::Profile::Medium;
                else
                    throw std::runtime_error("Unknown profile");
            } else if (k == "--backend") {
                if (v == "auto")
                    o.backend = cynm::BakeBackend::Auto;
                else if (v == "cpu")
                    o.backend = cynm::BakeBackend::Cpu;
                else if (v == "gpu")
                    o.backend = cynm::BakeBackend::Gpu;
                else
                    throw std::runtime_error("Unknown backend");
            } else
                throw std::runtime_error("Unknown option: " + k);
        }
        cynm::TrainingBackend *accelerator = nullptr;
#ifdef CYNM_HAS_VULKAN
        cynm::tools::VulkanHost host;
        std::unique_ptr<cynm::GpuTraining> training;
        if (o.backend != cynm::BakeBackend::Cpu) {
            auto st = host.initialize();
            if (st) {
                training = std::make_unique<cynm::GpuTraining>(host.context(), host.queue(), host.pool());
                accelerator = training.get();
                std::cerr << "GPU: " << host.context().capabilities().deviceName << '\n';
            } else if (o.backend == cynm::BakeBackend::Gpu)
                throw std::runtime_error(st.message);
            else
                std::cerr << "Using CPU: " << st.message << '\n';
        }
#endif
        if (all)
            std::filesystem::create_directories(output);
        for (unsigned i = 0; i < (all ? 4u : 1u); i++) {
            cynm::ReferenceMaterial ref(all ? cynm::ReferenceKind(i) : kind);
            auto result = cynm::distill(ref, o, accelerator);
            if (!result)
                throw std::runtime_error(result.status().message);
            auto path = all ? std::filesystem::path(output) / (std::string(ref.name()) + ".cynm")
                            : std::filesystem::path(output);
            auto st = cynm::save(result.value(), path);
            if (!st)
                throw std::runtime_error(st.message);
            const auto &q = result.value().quality;
            std::cout << path.string() << " PSNR=" << q.psnr << " dB initial=" << q.initialPsnr
                      << " RelMSE=" << q.relativeMse << " reciprocity=" << q.maxReciprocityError
                      << " furnace=" << q.maxDirectionalAlbedo << '\n';
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "cynm-bake: " << e.what() << '\n';
        return 1;
    }
}
