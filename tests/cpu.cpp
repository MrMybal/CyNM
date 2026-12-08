// SPDX-License-Identifier: MIT
#include "cynm/bake/bake.hpp"
#include <atomic>
#include <cstring>
#include <cynnl/core/executor.hpp>
#include <cynnl/core/host_allocator.hpp>
#include <iostream>
#include <stdexcept>
#include <type_traits>
// CpuNeuralMaterial borrows its asset: binding a temporary must not compile.
static_assert(!std::is_constructible_v<cynm::CpuNeuralMaterial, cynm::MaterialAsset &&>);
static_assert(std::is_constructible_v<cynm::CpuNeuralMaterial, const cynm::MaterialAsset &>);
namespace {
void check(bool b, const char *why) {
    if (!b)
        throw std::runtime_error(why);
}
cynm::Vec2 random2(cynnl::Rng &r) {
    return {r.nextUniform01(), r.nextUniform01()};
}
void containers() {
    check(cynm::crc32(std::span(reinterpret_cast<const uint8_t *>("123456789"), 9)) == 0xcbf43926u,
          "CRC32 known vector");
    for (auto mode : {cynm::MaterialMode::NeuralParametric, cynm::MaterialMode::NeuralBrdf}) {
        cynm::MaterialAsset a;
        a.mode = mode;
        auto n = cynnl::CpuNetwork::create(cynm::networkConfig(mode, a.profile));
        check(n.ok(), "network create");
        a.network = std::move(n.value());
        auto b = cynm::serialize(a);
        check(b.ok(), "serialize");
        auto c = cynm::deserialize(b.value());
        check(c.ok(), "deserialize");
        cynm::SurfaceSample s{{.3f, .6f}, 1, {0, 0, 1}, {.6f, 0, .8f}};
        check(cynm::maxComponent(cynm::abs(cynm::CpuNeuralMaterial(a).evalBrdf(s) -
                                           cynm::CpuNeuralMaterial(c.value()).evalBrdf(s))) < 1e-6f,
              "roundtrip parity");
        for (size_t p : {size_t(0), size_t(24), size_t(64), b.value().size() - 1}) {
            auto d = b.value();
            d[p] ^= 1;
            check(!cynm::deserialize(d), "corruption rejected");
        }
        for (size_t size : {size_t(0), size_t(63), size_t(191), b.value().size() - 1})
            check(!cynm::deserialize(std::span(b.value()).first(size)), "truncation rejected");
        auto d = b.value();
        d[32] = 0;
        uint32_t crc = cynm::crc32(std::span(d).first(52));
        for (int j = 0; j < 4; j++)
            d[52 + j] = uint8_t(crc >> (8 * j));
        check(!cynm::deserialize(d), "extent rejected after valid header CRC");
    }
}
void physics() {
    cynnl::Rng r(876);
    cynm::Guide guide{.3f, .65f, .2f, .55f};
    for (unsigned kind = 0; kind < 4; kind++) {
        cynm::ReferenceMaterial ref{cynm::ReferenceKind(kind)};
        cynm::MaterialAsset a;
        auto n = cynnl::CpuNetwork::create(cynm::networkConfig(a.mode, a.profile));
        a.network = std::move(n.value());
        a.guide = ref.guide();
        cynm::CpuNeuralMaterial m(a);
        for (unsigned i = 0; i < 1024; i++) {
            cynm::SurfaceSample s{random2(r), 3 * r.nextUniform01(), cynm::cosineHemisphere(random2(r)),
                                  cynm::cosineHemisphere(random2(r))};
            auto f = m.evalBrdf(s), t = ref.brdf(s);
            auto features = cynm::makeFeatures(a.mode, s);
            auto rus = cynm::toRusinkiewicz(s.wi, s.wo);
            check(cynm::maxComponent(cynm::abs(cynm::fromRusinkiewicz(rus) - s.wi)) < 2e-5f,
                  "Rusinkiewicz roundtrip");
            std::swap(s.wi, s.wo);
            check(features == cynm::makeFeatures(a.mode, s), "symmetric features");
            check(cynm::maxComponent(cynm::abs(f - m.evalBrdf(s))) < 1e-5f, "neural reciprocity");
            check(cynm::maxComponent(cynm::abs(t - ref.brdf(s))) < 1e-5f, "reference reciprocity");
        }
        auto q = cynm::measureQuality(a, ref, 16, 123);
        check(q.maxDirectionalAlbedo <= 1.035f, "neural white furnace");
        for (float z : {1.f, .5f, .08f}) {
            cynm::Vec3 wo{std::sqrt(1 - z * z), 0, z}, e{}, pbr{};
            constexpr unsigned count = 65536;
            for (unsigned i = 0; i < count; i++) {
                auto s = cynm::sampleGuide(ref.guide(), wo, r.nextUniform01(), random2(r));
                if (s.aboveSurface && s.pdf > 0) {
                    e = e + cynm::Vec3(cynm::evalEnvelope(ref.guide(), s.wi, wo) * s.wi.z / (s.pdf * count));
                    auto p = ref.parameters({.3f, .4f}, 1, wo);
                    pbr = pbr + cynm::evalPbr(p, s.wi, wo) * (s.wi.z / (s.pdf * count));
                }
            }
            check(cynm::maxComponent(e) <= 1.025f, "analytic envelope furnace");
            check(cynm::maxComponent(pbr) <= 1.035f, "analytic fallback furnace");
        }
    }
    for (float z : {1.f, .5f, .1f}) {
        cynm::Vec3 wo{std::sqrt(1 - z * z), 0, z};
        double integral = 0;
        constexpr unsigned nz = 512, np = 1024;
        for (unsigned j = 0; j < nz; j++)
            for (unsigned k = 0; k < np; k++) {
                float zi = -1 + 2 * (j + .5f) / nz, p = 2 * cynm::pi * (k + .5f) / np,
                      rr = std::sqrt(1 - zi * zi);
                integral += cynm::guidePdf(guide, {rr * std::cos(p), rr * std::sin(p), zi}, wo) * 4 *
                            cynm::pi / (nz * np);
            }
        check(std::abs(integral - 1) < .012, "guide PDF full sphere normalization");
        double estimate = 0;
        unsigned lower = 0;
        for (unsigned i = 0; i < 100000; i++) {
            auto s = cynm::sampleGuide(guide, wo, r.nextUniform01(), random2(r));
            check(std::abs(s.pdf - cynm::guidePdf(guide, s.wi, wo)) < 1e-6, "sample/PDF agreement");
            if (s.aboveSurface)
                estimate += s.wi.z / (cynm::pi * s.pdf * 100000);
            else
                lower++;
        }
        check(std::abs(estimate - 1) < .025, "unbiased constant Lambertian estimator");
        check(lower > 0, "below-surface mass retained");
    }
    double fine = 0, coarse = 0;
    for (unsigned i = 0; i < 1024; i++) {
        float u = float(i) / 1024;
        fine += std::pow(cynm::filteredBand(u, 128, 0), 2);
        coarse += std::pow(cynm::filteredBand(u, 128, 3), 2);
    }
    check(coarse < fine * .05, "LoD attenuates microstructure variance");
}
void convergence() {
    for (auto mode : {cynm::MaterialMode::NeuralBrdf, cynm::MaterialMode::NeuralParametric}) {
        cynm::BakeOptions o;
        o.backend = cynm::BakeBackend::Cpu;
        o.mode = mode;
        o.steps = 400;
        o.batchSize = 64;
        o.validationSamples = 128;
        o.seed = 71;
        o.qat = true;
        auto a = cynm::distill(cynm::ReferenceMaterial(cynm::ReferenceKind::BrushedMetal), o);
        check(a.ok(), "CPU distillation");
        const auto &q = a.value().quality;
        std::cout << "convergence mode=" << uint32_t(mode) << " initial=" << q.initialPsnr
                  << " final=" << q.psnr << " furnace=" << q.maxDirectionalAlbedo << '\n';
        check(q.psnr > q.initialPsnr + 3, "held-out PSNR improves by 3dB");
        check(q.psnr > 23, "minimum held-out PSNR");
        if (mode == cynm::MaterialMode::NeuralBrdf)
            check(q.maxDirectionalAlbedo <= 1.035f, "trained furnace");
        for (auto precision :
             {cynnl::CpuPrecisionMode::Fp16Emulated, cynnl::CpuPrecisionMode::Int8Dp4aEmulated}) {
            cynm::CpuNeuralMaterial quant(a.value(), false, precision);
            cynm::SurfaceSample s{{.2f, .4f}, 1, {0, 0, 1}, {0, 0, 1}};
            auto e = cynm::maxComponent(
                cynm::abs(quant.evalBrdf(s) - cynm::CpuNeuralMaterial(a.value()).evalBrdf(s)));
            check(e < .15f, "quantized material parity");
        }
    }
    cynm::BakeOptions o;
    o.backend = cynm::BakeBackend::Gpu;
    check(!cynm::distill(cynm::ReferenceMaterial{}, o), "explicit GPU unavailable is an error");
    o.backend = cynm::BakeBackend::Cpu;
    o.batchSize = 0;
    check(!cynm::distill(cynm::ReferenceMaterial{}, o), "invalid bake rejected");
}
// An engine's task system, reduced to the calling thread: CyNNL then creates no thread.
class SerialExecutor final : public cynnl::IParallelExecutor {
  public:
    void run(uint32_t taskCount, TaskFn task, void *context) override {
        calls++;
        for (uint32_t t = 0; t < taskCount; t++)
            task(context, t);
    }
    uint32_t concurrency() const noexcept override { return 4; }
    std::atomic<uint64_t> calls{0};
};
} // namespace
int main() {
    try {
        // Cyngine: no thread of CyNNL's own when the host installs an executor, nothing left at exit.
        SerialExecutor executor;
        cynnl::setParallelExecutor(&executor);
        containers();
        std::cout << "container OK\n";
        physics();
        std::cout << "physics OK\n";
        convergence();
        // A batch large enough for CyNNL to split it: the work runs as host tasks.
        {
            const auto config = cynm::networkConfig(cynm::MaterialMode::NeuralBrdf, cynm::Profile::Small);
            auto n = cynnl::CpuNetwork::create(config);
            check(n.ok(), "network create");
            constexpr uint32_t count = 1u << 16;
            std::vector<float> in(size_t(count) * config.encoding.inputDim, .5f),
                out(size_t(count) * config.mlp.outputDim);
            n.value().infer(in, out, count);
        }
        check(!cynnl::threadPoolRunning(), "no CyNNL thread pool with a host executor");
        check(executor.calls > 0, "CyNNL's parallel work runs through the host executor");
        cynnl::setParallelExecutor(nullptr);
        cynnl::shutdownThreadPool();
        const auto memory = cynnl::hostMemoryStats();
        std::cout << "executor tasks=" << executor.calls << " CyNNL host memory left=" << memory.allocatedBytes
                  << " peak=" << memory.peakBytes << '\n';
        check(memory.allocatedBytes == 0 && memory.allocationCount == 0, "no CyNNL host memory left at exit");
        std::cout << "CPU tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
