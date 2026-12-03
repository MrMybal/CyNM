// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/reference.hpp"
#include <array>
#include <cynnl/core/network.hpp>
namespace cynm {
using cynnl::Result;
using cynnl::Status;
using cynnl::StatusCode;
enum class MaterialMode : uint32_t { NeuralParametric = 1, NeuralBrdf = 2 };
enum class Profile : uint32_t { Tiny = 0, Small = 1, Medium = 2 };
struct QualityReport {
    float psnr = 0, relativeMse = 0, maxReciprocityError = 0, maxDirectionalAlbedo = 0;
    float initialPsnr = 0, finalLoss = 0;
    uint32_t validationSamples = 0;
};
struct MaterialAsset {
    MaterialMode mode = MaterialMode::NeuralBrdf;
    Profile profile = Profile::Tiny;
    Guide guide{}, samplingGuide{};
    PbrParameters fallback{};
    QualityReport quality{};
    cynnl::CpuNetwork network;
};
constexpr uint32_t inputDimension(MaterialMode m) {
    return m == MaterialMode::NeuralParametric ? 6u : 9u;
}
constexpr uint32_t outputDimension(MaterialMode m) {
    return m == MaterialMode::NeuralParametric ? 14u : 3u;
}
std::array<float, 9> makeFeatures(MaterialMode, const SurfaceSample &);
cynnl::NetworkConfig networkConfig(MaterialMode, Profile, uint64_t seed = 42, bool qat = false);
Status validateAsset(const MaterialAsset &);
// Borrows the asset, which must outlive the material (temporaries are rejected at compile time).
// The eval*, sample and pdf calls are const and reentrant (CyNNL 0.3 CPU inference allocates its
// scratch per call): several threads may share one material and one asset.
class CpuNeuralMaterial {
  public:
    explicit CpuNeuralMaterial(const MaterialAsset &asset, bool fallbackOnly = false,
                               cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32)
        : asset_(&asset), fallback_(fallbackOnly), precision_(precision) {}
    explicit CpuNeuralMaterial(MaterialAsset &&, bool = false,
                               cynnl::CpuPrecisionMode = cynnl::CpuPrecisionMode::Fp32) = delete;
    PbrParameters evalParametric(Vec2 uv, float lod, Vec3 wo) const;
    Vec3 evalBrdf(const SurfaceSample &) const;
    BsdfSample sample(Vec3 wo, float choose, Vec2 u) const {
        return sampleGuide(asset_->samplingGuide, wo, choose, u);
    }
    float pdf(Vec3 wi, Vec3 wo) const { return guidePdf(asset_->samplingGuide, wi, wo); }

  private:
    const MaterialAsset *asset_;
    bool fallback_;
    cynnl::CpuPrecisionMode precision_;
};
} // namespace cynm
