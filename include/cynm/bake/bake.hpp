// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/container.hpp"
namespace cynm {
enum class BakeBackend { Auto, Cpu, Gpu };
struct BakeOptions {
    MaterialMode mode = MaterialMode::NeuralBrdf;
    Profile profile = Profile::Tiny;
    BakeBackend backend = BakeBackend::Auto;
    uint32_t steps = 500, batchSize = 128, validationSamples = 256;
    uint64_t seed = 42;
    bool qat = false;
};
// Optional borrowed accelerator. No Vulkan types are exposed in this CPU header.
class TrainingBackend {
  public:
    virtual ~TrainingBackend() = default;
    virtual Status begin(const cynnl::CpuNetwork &, uint32_t maxBatch) = 0;
    virtual Status step(std::span<const float>, std::span<const float>, uint32_t) = 0;
    virtual Status finish(cynnl::CpuNetwork &) = 0;
    virtual float lastLoss() const { return 0; }
};
QualityReport measureQuality(const MaterialAsset &, const ReferenceMaterial &, uint32_t samples = 256,
                             uint64_t seed = 1234);
Guide fitSamplingGuide(const ReferenceMaterial &, uint64_t seed = 42);
Result<MaterialAsset> distill(const ReferenceMaterial &, const BakeOptions & = {},
                              TrainingBackend *gpu = nullptr);
} // namespace cynm
