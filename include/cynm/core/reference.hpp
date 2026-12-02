// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/bsdf.hpp"
#include <string_view>
namespace cynm {
enum class ReferenceKind : unsigned { CarPaint, Velvet, BrushedMetal, WovenCloth };
struct SurfaceSample {
    Vec2 uv{};
    float lod = 0;
    Vec3 wi{0, 0, 1}, wo{0, 0, 1};
};
class ReferenceMaterial {
  public:
    explicit ReferenceMaterial(ReferenceKind kind = ReferenceKind::CarPaint) : kind_(kind) {}
    ReferenceKind kind() const { return kind_; }
    std::string_view name() const;
    PbrParameters parameters(Vec2 uv, float lod, Vec3 wo) const;
    Vec3 modulation(const SurfaceSample &) const;
    Vec3 brdf(const SurfaceSample &) const;
    Guide guide() const;

  private:
    ReferenceKind kind_;
};
// Analytic Gaussian footprint filtering (LoD=0..3, including fractional LoD).
float filteredBand(float coordinate, float frequency, float lod);
} // namespace cynm
