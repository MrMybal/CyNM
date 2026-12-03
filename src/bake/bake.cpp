// SPDX-License-Identifier: MIT
#include "cynm/bake/bake.hpp"
namespace cynm {
namespace {
// Incident directions come from the guide; lobe samples that leave the hemisphere carry no BRDF
// value, so they are redrawn (a cosine sample after 8 misses keeps the loop bounded).
SurfaceSample randomSample(cynnl::Rng &r, const Guide &g) {
    SurfaceSample s;
    s.uv = {r.nextUniform01(), r.nextUniform01()};
    s.lod = 3 * r.nextUniform01();
    s.wo = cosineHemisphere({r.nextUniform01(), r.nextUniform01()});
    for (int attempt = 0; attempt < 8; attempt++) {
        auto v = sampleGuide(g, s.wo, r.nextUniform01(), {r.nextUniform01(), r.nextUniform01()});
        if (v.aboveSurface && v.wi.z > 0) {
            s.wi = v.wi;
            return s;
        }
    }
    s.wi = cosineHemisphere({r.nextUniform01(), r.nextUniform01()});
    return s;
}
float psnr(double mse, double peak) {
    return float(10 * std::log10(std::max(peak * peak, 1e-12) / std::max(mse, 1e-12)));
}
} // namespace
QualityReport measureQuality(const MaterialAsset &a, const ReferenceMaterial &ref, uint32_t samples,
                             uint64_t seed) {
    QualityReport q;
    q.validationSamples = samples;
    if (samples == 0)
        return q;
    CpuNeuralMaterial m(a);
    cynnl::Rng rng(seed);
    double mse = 0, rel = 0;
    // PSNR uses a unit peak on bounded quantities: the packed parameters in Mode 1, the [0,1] modulation
    // (BRDF divided by its fixed envelope) in Mode 2. Raw BRDF values have heavy specular tails, so their
    // MSE and observed peak both drifted with the validation sample count. Relative MSE stays on the BRDF.
    constexpr double peak = 1;
    for (uint32_t i = 0; i < samples; i++) {
        auto s = randomSample(rng, a.samplingGuide);
        if (a.mode == MaterialMode::NeuralParametric) {
            auto p = packParameters(m.evalParametric(s.uv, s.lod, s.wo)),
                 t = packParameters(ref.parameters(s.uv, s.lod, s.wo));
            for (size_t j = 0; j < p.size(); j++) {
                double e = p[j] - t[j];
                mse += e * e / 14;
                rel += e * e / (.01 + t[j] * t[j]) / 14;
            }
        } else {
            Vec3 t = ref.brdf(s), v = m.evalBrdf(s), e = v - t;
            const float modelEnvelope = evalEnvelope(a.guide, s.wi, s.wo),
                        referenceEnvelope = evalEnvelope(ref.guide(), s.wi, s.wo);
            if (modelEnvelope > 0 && referenceEnvelope > 0) {
                Vec3 em = v * (1 / modelEnvelope) - t * (1 / referenceEnvelope);
                mse += dot(em, em) / 3;
            }
            rel += dot(e, e) / (.01 + dot(t, t));
            std::swap(s.wi, s.wo);
            q.maxReciprocityError = std::max(q.maxReciprocityError, maxComponent(abs(v - m.evalBrdf(s))));
        }
    }
    q.psnr = psnr(mse / samples, peak);
    q.relativeMse = float(rel / samples);
    // Importance-sampled furnace over independent UV/LoD/outgoing configurations.
    for (uint32_t j = 0; j < 12; j++) {
        SurfaceSample s = randomSample(rng, a.samplingGuide);
        Vec3 energy{};
        constexpr uint32_t n = 2048;
        for (uint32_t i = 0; i < n; i++) {
            auto v = sampleGuide(a.samplingGuide, s.wo, rng.nextUniform01(),
                                 {rng.nextUniform01(), rng.nextUniform01()});
            if (v.aboveSurface && v.pdf > 0) {
                s.wi = v.wi;
                energy = energy + m.evalBrdf(s) * (s.wi.z / (v.pdf * n));
            }
        }
        q.maxDirectionalAlbedo = std::max(q.maxDirectionalAlbedo, maxComponent(energy));
    }
    return q;
}
Guide fitSamplingGuide(const ReferenceMaterial &ref, uint64_t seed) {
    // Minimize an independent MC estimate of integral |f cos(theta)|^2 / p.
    // The conservative BRDF envelope is fixed; this affects variance only.
    struct Observation {
        SurfaceSample s;
        float magnitude;
    };
    std::vector<Observation> data;
    data.reserve(1024);
    cynnl::Rng rng(seed);
    for (uint32_t i = 0; i < 1024; i++) {
        SurfaceSample s = randomSample(rng, ref.guide());
        s.wi = cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()});
        Vec3 value = ref.brdf(s);
        data.push_back({s, dot(value, value) * s.wi.z * pi});
    }
    Guide best = ref.guide();
    double bestScore = 1e300;
    for (float diffuse : {.1f, .2f, .4f, .6f, .8f})
        for (float coat : {0.f, .1f, .2f})
            for (float scale : {.8f, 1.f, 1.25f}) {
                Guide g =
                    sanitize({diffuse, ref.guide().specRoughness * scale, coat, ref.guide().coatRoughness});
                double score = 0;
                for (auto &x : data)
                    score += x.magnitude / std::max(1e-8f, guidePdf(g, x.s.wi, x.s.wo));
                if (score < bestScore) {
                    bestScore = score;
                    best = g;
                }
            }
    return best;
}
Result<MaterialAsset> distill(const ReferenceMaterial &ref, const BakeOptions &o, TrainingBackend *gpu) {
    if (o.batchSize == 0 || o.batchSize > 65536 || o.steps == 0 || o.validationSamples == 0 ||
        o.validationSamples > 1000000 || uint32_t(o.profile) > 2 ||
        (o.mode != MaterialMode::NeuralBrdf && o.mode != MaterialMode::NeuralParametric))
        return Status::error(StatusCode::InvalidArgument, "Invalid bake configuration");
    bool useGpu = o.backend == BakeBackend::Gpu || (o.backend == BakeBackend::Auto && gpu);
    if (useGpu && !gpu)
        return Status::error(StatusCode::Unsupported,
                             "GPU backend unavailable; provide a TrainingBackend or select cpu");
    auto created = cynnl::CpuNetwork::create(networkConfig(o.mode, o.profile, o.seed, o.qat));
    if (!created)
        return created.status();
    MaterialAsset a;
    a.mode = o.mode;
    a.profile = o.profile;
    a.network = std::move(created.value());
    a.guide = ref.guide();
    a.samplingGuide = fitSamplingGuide(ref, o.seed + 9);
    // Fit a stable material fallback by averaging a stratified UV/LoD/view set.
    std::array<float, 14> avg{};
    cynnl::Rng rng(o.seed);
    for (int i = 0; i < 256; i++) {
        auto s = randomSample(rng, a.guide);
        auto v = packParameters(ref.parameters(s.uv, s.lod, s.wo));
        for (size_t j = 0; j < v.size(); j++)
            avg[j] += v[j] / 256;
    }
    a.fallback = unpackParameters(avg.data());
    float initial = measureQuality(a, ref, o.validationSamples, o.seed + 1).psnr;
    if (useGpu) {
        auto st = gpu->begin(a.network, o.batchSize);
        if (!st)
            return st;
    }
    std::vector<float> inputs(size_t(o.batchSize) * inputDimension(o.mode)),
        targets(size_t(o.batchSize) * outputDimension(o.mode));
    float loss = 0;
    for (uint32_t step = 0; step < o.steps; step++) {
        for (uint32_t i = 0; i < o.batchSize; i++) {
            auto s = randomSample(rng, a.samplingGuide);
            auto f = makeFeatures(o.mode, s);
            std::copy_n(f.begin(), inputDimension(o.mode),
                        inputs.begin() + size_t(i) * inputDimension(o.mode));
            if (o.mode == MaterialMode::NeuralParametric) {
                auto p = packParameters(ref.parameters(s.uv, s.lod, s.wo));
                std::copy(p.begin(), p.end(), targets.begin() + size_t(i) * 14);
            } else {
                auto c = ref.modulation(s);
                targets[size_t(i) * 3] = c.x;
                targets[size_t(i) * 3 + 1] = c.y;
                targets[size_t(i) * 3 + 2] = c.z;
            }
        }
        if (useGpu) {
            auto st = gpu->step(inputs, targets, o.batchSize);
            if (!st)
                return st;
        } else
            loss = a.network.trainStep(inputs, targets, o.batchSize);
        if (!std::isfinite(loss))
            return Status::error(StatusCode::OutOfRange, "Non-finite training loss");
    }
    if (useGpu) {
        auto st = gpu->finish(a.network);
        if (!st)
            return st;
        loss = gpu->lastLoss();
        if (!std::isfinite(loss))
            return Status::error(StatusCode::OutOfRange, "Non-finite GPU training loss");
    }
    a.network.syncDerivedWeights();
    a.quality = measureQuality(a, ref, o.validationSamples, o.seed + 1);
    a.quality.initialPsnr = initial;
    a.quality.finalLoss = loss;
    return a;
}
} // namespace cynm
