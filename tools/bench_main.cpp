// SPDX-License-Identifier: MIT
#include "cynm/bake/bake.hpp"
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#ifdef CYNM_HAS_VULKAN
#include "bench_gpu.hpp"
#include "render_gpu.hpp"
#endif
namespace {
using namespace cynm;
uint32_t number(const std::string &s) {
    uint32_t n = 0;
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc{} || p != s.data() + s.size() || !n)
        throw std::runtime_error("Invalid positive integer");
    return n;
}
Vec3 environment(Vec3 w) {
    float sky = saturate(w.y * .5f + .5f);
    float sun = std::pow(saturate(dot(w, normalize(Vec3{-.4f, .7f, 1}))), 128.f);
    return lerp(Vec3{.12f, .1f, .08f}, Vec3{.45f, .65f, 1.1f}, sky) + Vec3{8, 6, 4} * sun;
}
void render(const std::filesystem::path &path, const ReferenceMaterial &ref, const MaterialAsset &param,
            const MaterialAsset &brdf, unsigned kind, uint32_t size, uint32_t spp, bool pathTrace) {
    std::ofstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot create image");
    file << "P6\n" << size << ' ' << size << "\n255\n";
    CpuNeuralMaterial p(param), b(brdf), fallback(brdf, true);
    cynnl::Rng rng(123);
    for (uint32_t y = 0; y < size; y++)
        for (uint32_t x = 0; x < size; x++) {
            float sx = (2 * (x + .5f) / size - 1) * 1.12f, sy = (1 - 2 * (y + .5f) / size) * 1.12f;
            Vec3 color{.028f, .035f, .055f};
            if (sx * sx + sy * sy < 1) {
                Vec3 n{sx, sy, std::sqrt(1 - sx * sx - sy * sy)}, t = normalize(cross(Vec3{0, 1, 0}, n)),
                                                                  bit = cross(n, t);
                auto local = [&](Vec3 w) { return Vec3{dot(w, t), dot(w, bit), dot(w, n)}; };
                auto world = [&](Vec3 w) { return t * w.x + bit * w.y + n * w.z; };
                Vec3 wo = local({0, 0, 1});
                SurfaceSample s{{.5f + std::atan2(n.z, n.x) / (2 * pi), std::acos(n.y) / pi},
                                std::clamp(std::log2(512.f / size), 0.f, 3.f),
                                {0, 0, 1},
                                wo};
                // Parametric inference is evaluated exactly once per visible pixel.
                PbrParameters params = kind == 1 ? p.evalParametric(s.uv, s.lod, wo) : brdf.fallback;
                auto eval = [&](Vec3 wi) {
                    s.wi = wi;
                    return kind == 0   ? ref.brdf(s)
                           : kind == 1 ? evalPbr(params, wi, wo)
                           : kind == 2 ? b.evalBrdf(s)
                                       : fallback.evalBrdf(s);
                };
                color = {};
                Vec3 lights[3] = {normalize(Vec3{-.4f, .65f, 1}), normalize(Vec3{.8f, .3f, .6f}),
                                  normalize(Vec3{-.5f, -.5f, .5f})};
                Vec3 intensities[3] = {{2.8f, 2.4f, 1.9f}, {.4f, .6f, 1.2f}, {.5f, .25f, .2f}};
                for (unsigned k = 0; k < 3; k++) {
                    auto wi = local(lights[k]);
                    if (wi.z > 0)
                        color = color + eval(wi) * intensities[k] * wi.z;
                }
                for (uint32_t i = 0; i < spp; i++) {
                    Vec3 wi;
                    float pdf;
                    if (pathTrace) {
                        auto sample = sampleGuide(brdf.samplingGuide, wo, rng.nextUniform01(),
                                                  {rng.nextUniform01(), rng.nextUniform01()});
                        if (!sample.aboveSurface || sample.pdf <= 0)
                            continue;
                        wi = sample.wi;
                        pdf = sample.pdf;
                    } else {
                        wi = cosineHemisphere({(i + .5f) / spp, std::fmod(i * .61803398875f, .999999f)});
                        pdf = wi.z / pi;
                    }
                    color = color + eval(wi) * environment(world(wi)) * (wi.z / (pdf * spp));
                }
            }
            color = {std::pow(saturate(color.x / (1 + color.x)), 1 / 2.2f),
                     std::pow(saturate(color.y / (1 + color.y)), 1 / 2.2f),
                     std::pow(saturate(color.z / (1 + color.z)), 1 / 2.2f)};
            unsigned char rgb[3] = {static_cast<unsigned char>(255 * color.x + .5f),
                                    static_cast<unsigned char>(255 * color.y + .5f),
                                    static_cast<unsigned char>(255 * color.z + .5f)};
            file.write(reinterpret_cast<char *>(rgb), 3);
        }
    if (!file)
        throw std::runtime_error("Image write failed");
}
template <class Fn> double timeMs(Fn &&f) {
    auto start = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
void cpuBench(std::ostream &out, uint32_t count) {
    out << "device,mode,profile,backend,samples,median_ms,min_ms,max_ms\n";
    cynnl::Rng rng(42);
    std::vector<SurfaceSample> surfaces(count);
    for (auto &s : surfaces)
        s = {{rng.nextUniform01(), rng.nextUniform01()},
             3 * rng.nextUniform01(),
             cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()}),
             cosineHemisphere({rng.nextUniform01(), rng.nextUniform01()})};
    double checksum = 0;
    for (auto mode : {MaterialMode::NeuralParametric, MaterialMode::NeuralBrdf})
        for (auto profile : {Profile::Tiny, Profile::Small, Profile::Medium}) {
            auto n = cynnl::CpuNetwork::create(networkConfig(mode, profile));
            if (!n)
                throw std::runtime_error(n.status().message);
            uint32_t id = inputDimension(mode), od = outputDimension(mode);
            std::vector<float> inputs(size_t(count) * id), outputs(size_t(count) * od);
            for (uint32_t i = 0; i < count; i++) {
                auto f = makeFeatures(mode, surfaces[i]);
                std::copy_n(f.begin(), id, inputs.begin() + size_t(i) * id);
            }
            for (auto precision : {cynnl::CpuPrecisionMode::Fp32, cynnl::CpuPrecisionMode::Fp16Emulated,
                                   cynnl::CpuPrecisionMode::Int8Dp4aEmulated}) {
                std::vector<double> times;
                // One warm-up, then five timed runs: times[2] is the true median.
                for (unsigned i = 0; i < 6; i++) {
                    double ms = timeMs([&] { n.value().infer(inputs, outputs, count, true, precision); });
                    checksum += outputs[0];
                    if (i)
                        times.push_back(ms);
                }
                std::sort(times.begin(), times.end());
                out << "CPU," << uint32_t(mode) << ',' << uint32_t(profile) << ",cpu-" << uint32_t(precision)
                    << ',' << count << ',' << times[2] << ',' << times.front() << ',' << times.back() << '\n';
            }
        }
    for (unsigned k = 0; k < 2; k++) {
        ReferenceMaterial ref;
        auto p = ref.parameters({.4f, .4f}, 1, {0, 0, 1});
        std::vector<double> times;
        for (int rep = 0; rep < 5; rep++)
            times.push_back(timeMs([&] {
                for (const auto &s : surfaces) {
                    Vec3 v;
                    if (k == 0) {
                        auto q = ref.parameters(s.uv, s.lod, s.wo);
                        v = evalPbr(q, s.wi, s.wo) + ref.brdf(s);
                    } else
                        v = evalPbr(p, s.wi, s.wo);
                    checksum += luminance(v);
                }
            }));
        std::sort(times.begin(), times.end());
        out << "CPU,0,0," << (k == 0 ? "reference-heavy" : "fallback-ggx") << ',' << count << ',' << times[2]
            << ',' << times.front() << ',' << times.back() << '\n';
    }
    std::cerr << "benchmark checksum=" << checksum << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        std::string backend = "cpu", dump, csv;
        uint32_t samples = 0, size = 256, spp = 32, steps = 400;
        bool path = false, renderOnly = false;
        for (int i = 1; i < argc; i++) {
            std::string k = argv[i];
            if (k == "--help") {
                std::cout << "cynm-bench --backend cpu|gpu --samples N --csv file.csv --dump-images dir "
                             "--size N --spp N --steps N --renderer raster|path [--render-only]\nGPU default: full "
                             "1080p/1440p. CPU default: 4096 samples.\n";
                return 0;
            }
            if (k == "--render-only") {
                renderOnly = true;
                continue;
            }
            if (i + 1 == argc)
                throw std::runtime_error("Missing argument");
            std::string v = argv[++i];
            if (k == "--backend")
                backend = v;
            else if (k == "--dump-images")
                dump = v;
            else if (k == "--csv")
                csv = v;
            else if (k == "--samples")
                samples = number(v);
            else if (k == "--size")
                size = number(v);
            else if (k == "--spp")
                spp = number(v);
            else if (k == "--steps")
                steps = number(v);
            else if (k == "--renderer") {
                if (v != "path" && v != "raster")
                    throw std::runtime_error("Unknown renderer");
                path = v == "path";
            } else
                throw std::runtime_error("Unknown option: " + k);
        }
        if (samples > 16 * 1024 * 1024 || size > 4096 || spp > 16384)
            throw std::runtime_error("Benchmark size exceeds limits");
        std::ofstream csvFile;
        if (!csv.empty()) {
            csvFile.open(csv);
            if (!csvFile)
                throw std::runtime_error("Cannot create CSV");
        }
        auto &out = csv.empty() ? std::cout : csvFile;
#ifdef CYNM_HAS_VULKAN
        cynm::tools::VulkanHost gpuHost;
#endif
        if (renderOnly && dump.empty())
            throw std::runtime_error("--render-only requires --dump-images");
        if (backend == "cpu" && !renderOnly)
            cpuBench(out, samples ? samples : 4096);
        else if (backend == "cpu") {
        } else if (backend == "gpu") {
#ifdef CYNM_HAS_VULKAN
            auto st = gpuHost.initialize();
            if (!st)
                throw std::runtime_error(st.message);
            if (!renderOnly)
                cynm::tools::benchmarkGpu(gpuHost, out, samples);
#else
            throw std::runtime_error("GPU support disabled at build time");
#endif
        } else
            throw std::runtime_error("Unknown backend");
        if (!dump.empty()) {
            std::filesystem::create_directories(dump);
            cynm::BakeOptions o;
            o.backend = cynm::BakeBackend::Cpu;
            o.steps = steps;
            o.profile = cynm::Profile::Small;
            cynm::ReferenceMaterial ref;
            o.mode = cynm::MaterialMode::NeuralParametric;
            auto p = cynm::distill(ref, o);
            if (!p)
                throw std::runtime_error(p.status().message);
            o.mode = cynm::MaterialMode::NeuralBrdf;
            auto b = cynm::distill(ref, o);
            if (!b)
                throw std::runtime_error(b.status().message);
            const char *names[] = {"ref_heavy.ppm", "cynm_mode1_parametric.ppm", "cynm_mode2_brdf.ppm",
                                   "fallback_ggx.ppm"};
            bool renderedOnGpu = false;
#ifdef CYNM_HAS_VULKAN
            if (backend == "gpu") {
                cynm::tools::renderGpu(gpuHost, dump, p.value(), b.value(), size, spp, path);
                renderedOnGpu = true;
            }
#endif
            if (!renderedOnGpu)
                for (unsigned k = 0; k < 4; k++) {
                    render(std::filesystem::path(dump) / names[k], ref, p.value(), b.value(), k, size, spp,
                           path);
                    std::cerr << "Rendered " << names[k] << '\n';
                }
            auto st = cynm::save(p.value(), std::filesystem::path(dump) / "parametric.cynm");
            if (!st)
                throw std::runtime_error(st.message);
            st = cynm::save(b.value(), std::filesystem::path(dump) / "brdf.cynm");
            if (!st)
                throw std::runtime_error(st.message);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "cynm-bench: " << e.what() << '\n';
        return 1;
    }
}
