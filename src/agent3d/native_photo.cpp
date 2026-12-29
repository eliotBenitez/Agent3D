// Agent3D still renderer. Input is the packed scene from native_photo.py.
// CPU paths use Embree. Vulkan paths use the compute integrator in rays.comp.
#include <OpenImageDenoise/oidn.hpp>
#include <embree4/rtcore.h>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

#ifdef AGENT3D_OCIO
#include <OpenColorIO/OpenColorIO.h>
namespace ocio = OCIO_NAMESPACE;
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#if defined(__linux__) && !defined(AGENT3D_VULKAN)
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#endif
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace glm;
using std::vector;
constexpr float PI = pi<float>();
constexpr float EPS = .00015f;
constexpr int MAX_DEPTH = 16;
static_assert(sizeof(vec3) == 12 && sizeof(uvec3) == 12);

template <class T> void readBlock(T *p, size_t count) {
    if (!std::cin.read(reinterpret_cast<char *>(p), sizeof(T) * count))
        throw std::runtime_error("Incomplete photo data");
}
template <class T> T get() {
    T v;
    readBlock(&v, 1);
    return v;
}
template <class T> vector<T> block(size_t n) {
    vector<T> v(n);
    readBlock(v.data(), n);
    return v;
}

vec3 unit(vec3 v, vec3 fallback = vec3(0, 0, 1)) {
    float q = dot(v, v);
    return q > 1e-14f ? v * inversesqrt(q) : fallback;
}
vec3 tangent(vec3 n) {
    return unit(cross(abs(n.z) < .9f ? vec3(0, 0, 1) : vec3(0, 1, 0), n));
}
vec3 zup(vec3 p) {
    return {p.x, -p.z, p.y};
}

float srgbToLinear(float c) {
    c = clamp(c, 0.f, 1.f);
    return c <= 0.04045f ? c / 12.92f : pow((c + 0.055f) / 1.055f, 2.4f);
}
vec3 srgbToLinear(vec3 c) {
    return {srgbToLinear(c.x), srgbToLinear(c.y), srgbToLinear(c.z)};
}
float linearToSrgb(float c) {
    c = clamp(c, 0.f, 1.f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * pow(c, 1.f / 2.4f) - 0.055f;
}
vec3 linearToSrgb(vec3 c) {
    return {linearToSrgb(c.x), linearToSrgb(c.y), linearToSrgb(c.z)};
}
float luminance(vec3 c) {
    return dot(c, vec3(0.2126f, 0.7152f, 0.0722f));
}
float misWeight(float pdfA, float pdfB) {
    float a2 = pdfA * pdfA;
    float denom = a2 + pdfB * pdfB;
    return denom > 0.f ? a2 / denom : 0.f;
}
vec3 mulRows(vec3 r0, vec3 r1, vec3 r2, vec3 c) {
    return {dot(r0, c), dot(r1, c), dot(r2, c)};
}
bool isFiniteVec(vec3 c) {
    return std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z);
}

struct Sampler {
    uint32_t state;
    float next() {
        state = state * 747796405u + 2891336453u;
        uint32_t v = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;
        return float(((v >> 22) ^ v) >> 8) * 0x1p-24f;
    }
    vec2 disk() {
        float a = next() * 2 * PI, r = sqrt(next());
        return r * vec2(cos(a), sin(a));
    }
    vec3 cosine(vec3 n) {
        vec2 d = disk();
        vec3 t = tangent(n);
        return d.x * t + d.y * cross(n, t) + sqrt(max(0.f, 1 - dot(d, d))) * n;
    }
};

// Large immutable arrays can be reclaimed and faulted back from disk by the OS.
// Reserve backing space before the first write to avoid SIGBUS on a full disk.
#if defined(__linux__) && !defined(AGENT3D_VULKAN)
template<class T> struct PagedAllocator {
    using value_type = T;
    PagedAllocator() = default;
    template<class U> PagedAllocator(const PagedAllocator<U>&) {}
    template<class U> bool operator==(const PagedAllocator<U>&) const { return true; }
    static bool paged(size_t bytes) {
        static const size_t threshold = [] {
            const char *v = std::getenv("AGENT3D_PAGE_BYTES");
            return v ? size_t(std::stoull(v)) : size_t(0);
        }();
        return threshold && bytes >= threshold;
    }
    T *allocate(size_t n) {
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
        size_t bytes = n * sizeof(T);
        if (!paged(bytes)) return std::allocator<T>{}.allocate(n);
        const char *dir = std::getenv("AGENT3D_PAGE_DIR");
        std::string path = std::string(dir ? dir : "/tmp") + "/asset-XXXXXX";
        int fd = mkstemp(path.data());
        if (fd < 0) throw std::runtime_error("Cannot create asset paging file");
        if (unlink(path.c_str()) != 0 || posix_fallocate(fd, 0, bytes)) {
            close(fd);
            throw std::runtime_error("Cannot reserve disk space for scene paging");
        }
        void *ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (ptr == MAP_FAILED) throw std::bad_alloc();
        return static_cast<T *>(ptr);
    }
    void deallocate(T *ptr, size_t n) noexcept {
        if (paged(n * sizeof(T))) munmap(ptr, n * sizeof(T));
        else std::allocator<T>{}.deallocate(ptr, n);
    }
};
template<class T> using AssetArray = vector<T, PagedAllocator<T>>;
#else
template<class T> using AssetArray = vector<T>;
#endif

template<class T> AssetArray<T> readAsset(size_t n) {
    AssetArray<T> data(n);
    readBlock(data.data(), n);
    return data;
}

struct Texture {
    int w = 0, h = 0;
    AssetArray<u8vec4> pixels;
    vec4 sample(vec2 uv, bool srgb = false) const {
        if (!w)
            return vec4(1);
        vec2 pos = fract(uv) * vec2(w, h) - .5f;
        if (any(isnan(pos)) || any(isinf(pos)))
            return vec4(0);
        vec2 f = fract(pos);
        ivec2 base = floor(pos);
        int a = (base.x + w) % w, b = (a + 1) % w;
        int y = (base.y + h) % h, z = (y + 1) % h;
        // Filtering encoded RGB darkens high-contrast grains and leaf edges.
        auto texel = [&](int index) {
            u8vec4 p = pixels[index];
            if (!srgb)
                return vec4(p) / 255.f;
            static const auto linear = [] {
                std::array<float, 256> table{};
                for (int i = 0; i < 256; ++i)
                    table[i] = srgbToLinear(float(i) / 255.f);
                return table;
            }();
            return vec4(linear[p.r], linear[p.g], linear[p.b], p.a / 255.f);
        };
        return mix(mix(texel(y * w + a), texel(y * w + b), f.x),
                   mix(texel(z * w + a), texel(z * w + b), f.x), f.y);
    }
};

struct HdrImage {
    int w = 0, h = 0;
    AssetArray<vec3> pixels;
    vec3 sample(vec2 uv) const {
        if (!w || !h)
            return vec3(0);
        if (!std::isfinite(uv.x) || !std::isfinite(uv.y))
            return vec3(0);
        float px = fract(uv.x) * float(w) - .5f;
        float py = clamp(uv.y, 0.f, 1.f) * float(h) - .5f;
        int x0 = int(floor(px));
        int y0 = int(floor(py));
        float fx = px - float(x0);
        float fy = py - float(y0);
        int a = ((x0 % w) + w) % w, b = (a + 1) % w;
        int ya = clamp(y0, 0, h - 1), yb = clamp(y0 + 1, 0, h - 1);
        return mix(mix(pixels[ya * w + a], pixels[ya * w + b], fx),
                   mix(pixels[yb * w + a], pixels[yb * w + b], fx), fy);
    }
};

struct EnvSampler {
    int w = 0, h = 0;
    double totalWeight = 0.0;
    vector<double> margCdf;
    vector<double> condCdf;
    vector<float> lum;
    bool valid() const { return w > 0 && h > 0 && totalWeight > 0.0; }

    void build(const HdrImage &img, float strength) {
        w = img.w;
        h = img.h;
        totalWeight = 0.0;
        if (w <= 0 || h <= 0 || strength <= 0.f) {
            w = h = 0;
            return;
        }
        margCdf.assign(size_t(h) + 1, 0.0);
        condCdf.assign(size_t(h) * size_t(w + 1), 0.0);
        lum.assign(size_t(w) * size_t(h), 0.f);
        for (int y = 0; y < h; y++) {
            float sinTheta = sin((float(y) + .5f) * PI / float(h));
            double rowSum = 0.0;
            size_t rowOff = size_t(y) * size_t(w + 1);
            condCdf[rowOff] = 0.0;
            for (int x = 0; x < w; x++) {
                vec3 c = img.pixels[size_t(y) * size_t(w) + size_t(x)];
                float l = max(0.f, isFiniteVec(c) ? luminance(c) : 0.f);
                lum[size_t(y) * size_t(w) + size_t(x)] = l;
                rowSum += double(l) * double(sinTheta);
                condCdf[rowOff + size_t(x) + 1] = rowSum;
            }
            totalWeight += rowSum;
            margCdf[size_t(y) + 1] = totalWeight;
        }
        if (totalWeight <= 0.0) {
            w = h = 0;
            margCdf.clear();
            condCdf.clear();
            lum.clear();
        }
    }

    float pdf(vec3 d) const {
        if (!valid())
            return 0.f;
        float u = fract(.5f - atan(d.y, d.x) / (2.f * PI));
        float v = clamp(acos(clamp(d.z, -1.f, 1.f)) / PI, 0.f, 1.f);
        int x = clamp(int(u * float(w)), 0, w - 1);
        int y = clamp(int(v * float(h)), 0, h - 1);
        float l = lum[size_t(y) * size_t(w) + size_t(x)];
        if (l <= 0.f)
            return 0.f;
        return float((double(l) / totalWeight) * (double(w) * double(h)) / (2.0 * PI * PI));
    }

    bool sample(const HdrImage &img, float strength, Sampler &rng, vec3 &dir, float &outPdf,
                vec3 &radiance) const {
        if (!valid())
            return false;
        double uMarg = double(rng.next()) * totalWeight;
        auto itY = std::upper_bound(margCdf.begin(), margCdf.end(), uMarg);
        int y = clamp(int(itY - margCdf.begin()) - 1, 0, h - 1);
        size_t rowOff = size_t(y) * size_t(w + 1);
        double rowTotal = condCdf[rowOff + size_t(w)];
        if (rowTotal <= 0.0)
            return false;
        double uCond = double(rng.next()) * rowTotal;
        auto rowBegin = condCdf.begin() + ptrdiff_t(rowOff);
        auto itX = std::upper_bound(rowBegin, rowBegin + ptrdiff_t(w + 1), uCond);
        int x = clamp(int(itX - rowBegin) - 1, 0, w - 1);
        float l = lum[size_t(y) * size_t(w) + size_t(x)];
        if (l <= 0.f)
            return false;
        float u = (float(x) + rng.next()) / float(w);
        float v = (float(y) + rng.next()) / float(h);
        float theta = v * PI;
        float phi = (.5f - u) * 2.f * PI;
        float sinTheta = sin(theta);
        dir = vec3(sinTheta * cos(phi), sinTheta * sin(phi), cos(theta));
        radiance = img.sample(vec2(u, v)) * strength;
        outPdf = float((double(l) / totalWeight) * (double(w) * double(h)) / (2.0 * PI * PI));
        return outPdf > 0.f;
    }
};

struct Layers {
    float coat, coatRoughness, anisotropy, sheen, subsurface, radius, film, thickness, dispersion;
    bool layered() const { return coat || anisotropy || sheen || film; }
};
static_assert(sizeof(Layers)==9*sizeof(float));

struct BsdfLayer {
    float coverage, roughness, metallic, ior;
    bool coat;
    vec3 color;
};

struct ProtoMesh {
    AssetArray<vec3> vertices, normals;
    AssetArray<vec2> texcoords;
    AssetArray<uvec3> faces;
    uint64_t version = 1;
};

struct Mesh {
    unsigned protoId = 0;
    unsigned logicalId = 0;
    mat4 world{1.f};
    mat3 normalMat{1.f};
    float detSign = 1.f;
#ifdef AGENT3D_VULKAN
    mat4 toPrevious{1.f};
    bool transformed = false;
#endif
    Layers layers;
    int priority = 0;
    vector<BsdfLayer> stack;
    vec4 tint;
    float cutoff, rough, metal, normalScale, ao, transmission, ior, ripple;
    vec3 absorption, emission;
    const Texture *base, *normal, *orm, *occlusion;
    const Texture *layerMaps[11];
    unsigned viewExponent;
    bool hidden;
#ifndef AGENT3D_VULKAN
    const ProtoMesh *proto = nullptr;
    vec2 uv(uvec3 f, vec3 weights) const {
        const auto &texcoords = proto->texcoords;
        return texcoords.empty() ? vec2(0)
                                 : texcoords[f.x] * weights.x + texcoords[f.y] * weights.y +
                                       texcoords[f.z] * weights.z;
    }
#endif
};

void mask(const RTCFilterFunctionNArguments *args) {
#ifndef AGENT3D_VULKAN
    const auto &m = *static_cast<const Mesh *>(args->geometryUserPtr);
    for (unsigned i = 0; i < args->N; ++i) {
        if (!args->valid[i])
            continue;
        float u = RTCHitN_u(args->hit, args->N, i), v = RTCHitN_v(args->hit, args->N, i);
        auto f = m.proto->faces[RTCHitN_primID(args->hit, args->N, i)];
        vec2 uv = m.uv(f, {1 - u - v, u, v});
        if (m.base->sample(uv).a * m.tint.a < m.cutoff)
            args->valid[i] = 0;
    }
#else
    (void)args;
#endif
}

struct Camera {
    vec3 eye, target;
    float fov, aperture, focus, exposure, bloom;
};
struct RenderCfg {
    unsigned tonemap;
    float lookContrast, lookSaturation;
    int volumeBounces;
    unsigned sampleSeed;
    float timeSec;
};
static_assert(sizeof(RenderCfg) == 24);
struct Sky {
    vec3 top, horizon, bottom;
    float strength;
    vec3 center, size, color;
    float density, anisotropy;
    vec3 radiance(vec3 d) const {
        return strength * mix(horizon, d.z > 0 ? top : bottom, sqrt(abs(d.z)));
    }
    // Analytic optical depth inside the local homogeneous mist volume.
    float segment(vec3 p, vec3 d, float distance, float &near) const {
        near = 0;
        if (density <= 0)
            return 0;
        vec3 bmin = center - size * .5f, bmax = center + size * .5f;
        float far = distance;
        for (int k = 0; k < 3; k++) {
            if (abs(d[k]) < 1e-12f) {
                if (p[k] < bmin[k] || p[k] > bmax[k])
                    return 0;
                continue;
            }
            float t0 = (bmin[k] - p[k]) / d[k], t1 = (bmax[k] - p[k]) / d[k];
            near = max(near, min(t0, t1));
            far = min(far, max(t0, t1));
        }
        return max(0.f, far - near);
    }
};
struct Light {
    vec3 pos, look, rgb;
    float power, size, area, visibleGlossy, visibleTransmission;
};
static_assert(sizeof(Light) == 56);

struct EmissiveTri {
    unsigned geom, prim;
    float area;
    vec3 ng, emission;
};

struct EmissiveLights {
    vector<EmissiveTri> tris;
    vector<double> cdf;
    vector<int> meshBase;
    double totalWeight = 0.0;

    bool valid() const { return !tris.empty() && totalWeight > 0.0; }

    void build(const vector<Mesh> &meshes, const vector<ProtoMesh> &protos) {
        meshBase.assign(meshes.size(), -1);
        totalWeight = 0.0;
        cdf.push_back(0.0);
        for (unsigned id = 0; id < meshes.size(); ++id) {
            const Mesh &m = meshes[id];
            if (m.hidden) continue;
            float peak = max(m.emission.x, max(m.emission.y, m.emission.z));
            if (!(peak > 0.f) || m.cutoff >= 0.f)
                continue;
            const auto &pr = protos[m.protoId];
            meshBase[id] = int(tris.size());
            for (unsigned i = 0; i < pr.faces.size(); ++i) {
                auto f = pr.faces[i];
                if (m.detSign < 0.f) std::swap(f.y, f.z);
                vec3 a = vec3(m.world * vec4(pr.vertices[f.x], 1.f));
                vec3 b = vec3(m.world * vec4(pr.vertices[f.y], 1.f));
                vec3 c = vec3(m.world * vec4(pr.vertices[f.z], 1.f));
                vec3 crossN = cross(b - a, c - a);
                float area = length(crossN) * .5f;
                vec3 ng = area > 0.f ? crossN / (2.f * area) : vec3(0, 0, 1);
                double w = double(area) * double(max(0.f, luminance(m.emission)));
                tris.push_back({id, i, area, ng, m.emission});
                totalWeight += w;
                cdf.push_back(totalWeight);
            }
        }
        if (totalWeight <= 0.0) {
            tris.clear();
            cdf.clear();
            meshBase.clear();
        }
    }

    float pdf(unsigned geom, unsigned prim, float dist, float cosEmit) const {
        if (!valid() || geom >= meshBase.size() || meshBase[geom] < 0)
            return 0.f;
        const auto &tri = tris[size_t(meshBase[geom]) + size_t(prim)];
        if (tri.area <= 0.f || cosEmit <= 1e-6f)
            return 0.f;
        double w = double(tri.area) * double(max(0.f, luminance(tri.emission)));
        if (w <= 0.0)
            return 0.f;
        return float((w / totalWeight) * (double(dist) * double(dist)) /
                     (double(tri.area) * double(cosEmit)));
    }
};

float pow5(float x) {
    return x * x * x * x * x;
}
vec3 fresnel(vec3 base, float cosine) {
    return mix(base, vec3(1), pow5(1 - clamp(cosine, 0.f, 1.f)));
}
float lambdaGGX(float cosTheta, float a) {
    float c = clamp(cosTheta, 1e-4f, 1.f);
    float a2 = a * a;
    return .5f * (sqrt(a2 + (1.f - a2) * c * c) / c - 1.f);
}
float g1GGX(float cosTheta, float a) {
    return 1.f / (1.f + lambdaGGX(cosTheta, a));
}
float g2GGX(float nl, float nv, float a) {
    return 1.f / (1.f + lambdaGGX(nl, a) + lambdaGGX(nv, a));
}
float dGGX(float nh, float a) {
    float a2 = a * a;
    float denom = nh * nh * (a2 - 1.f) + 1.f;
    return a2 / max(1e-7f, PI * denom * denom);
}

// Precomputed 32x32 GGX VNDF split-sum directional albedo LUT (A, B).
struct BrdfLut {
    static constexpr int N = 32;
    vec2 data[N * N];

    static float radicalInverse(uint32_t bits) {
        bits = (bits << 16u) | (bits >> 16u);
        bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
        bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
        bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
        bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
        return float(bits) * 2.3283064365386963e-10f;
    }

    BrdfLut() {
        constexpr int SAMPLES = 64;
        for (int j = 0; j < N; j++) {
            float rough = clamp((float(j) + .5f) / float(N), .035f, 1.f);
            float a = rough * rough;
            for (int i = 0; i < N; i++) {
                float nv = clamp((float(i) + .5f) / float(N), .01f, 1.f);
                vec3 v(sqrt(max(0.f, 1.f - nv * nv)), 0.f, nv);
                vec3 vhSpace = unit(vec3(a * v.x, a * v.y, v.z));
                vec3 t1 = (vhSpace.z < .9999f) ? unit(cross(vec3(0, 0, 1), vhSpace)) : vec3(1, 0, 0);
                vec3 t2 = cross(vhSpace, t1);
                float A = 0.f, B = 0.f;
                for (int s = 0; s < SAMPLES; s++) {
                    float u1 = (float(s) + .5f) / float(SAMPLES);
                    float u2 = radicalInverse(uint32_t(s));
                    float r = sqrt(u1);
                    float phi = 2.f * PI * u2;
                    float dx = r * cos(phi);
                    float dy = r * sin(phi);
                    dy = mix(sqrt(max(0.f, 1.f - dx * dx)), dy, .5f * (1.f + vhSpace.z));
                    vec3 nh = dx * t1 + dy * t2 + sqrt(max(0.f, 1.f - dx * dx - dy * dy)) * vhSpace;
                    vec3 h = unit(vec3(a * nh.x, a * nh.y, max(0.f, nh.z)));
                    vec3 l = reflect(-v, h);
                    if (l.z > 0.f) {
                        float lamV = lambdaGGX(nv, a);
                        float gRatio = (1.f + lamV) / (1.f + lamV + lambdaGGX(l.z, a));
                        float fc = pow5(1.f - max(0.f, dot(v, h)));
                        A += (1.f - fc) * gRatio;
                        B += fc * gRatio;
                    }
                }
                data[j * N + i] = vec2(A, B) / float(SAMPLES);
            }
        }
    }

    vec2 sample(float nv, float rough) const {
        float u = clamp(nv, 0.f, 1.f) * float(N - 1);
        float v = clamp(rough, 0.f, 1.f) * float(N - 1);
        int x0 = min(int(u), N - 2), y0 = min(int(v), N - 2);
        float fx = u - float(x0), fy = v - float(y0);
        return mix(mix(data[y0 * N + x0], data[y0 * N + x0 + 1], fx),
                   mix(data[(y0 + 1) * N + x0], data[(y0 + 1) * N + x0 + 1], fx), fy);
    }
};

template <class Handle, void (*Release)(Handle)> struct RtcHandle {
    Handle h = nullptr;
    explicit RtcHandle(Handle h = nullptr) : h(h) {}
    RtcHandle(const RtcHandle &) = delete;
    RtcHandle &operator=(const RtcHandle &) = delete;
    ~RtcHandle() {
        if (h)
            Release(h);
    }
    operator Handle() const { return h; }
};

struct V2Portal {
    vec3 p{}, u{}, v{}, n{};
    float area = 0.f;
};

struct V2MatBounces {
    int maxDiff = 16;
    int maxGloss = 16;
    int maxTrans = 16;
};

struct V2CurveSeg {
    vec3 p0{}, p1{}, color{0.35f, 0.25f, 0.18f};
    float r0 = 0.005f, r1 = 0.003f, roughness = 0.f;
};

struct V2VolumeBox {
    vec3 bmin{}, bmax{};
    int nx = 0, ny = 0, nz = 0;
    float sigmaT = 1.f, albedo = 0.8f, g = 0.0f;
    vector<float> density, emission;
    vec3 emissionColor{};
    vec3 emitted(float value, float ext, float dt) const {
        float integral = ext > 1e-6f ? -std::expm1(-ext * dt) / ext : dt;
        return emissionColor * (value * integral);
    }
    bool intersect(vec3 ro, vec3 rd, float tMax, float &t0, float &t1) const {
        vec3 inv = 1.f / vec3(abs(rd.x) > 1e-8f ? rd.x : (rd.x >= 0 ? 1e-8f : -1e-8f),
                              abs(rd.y) > 1e-8f ? rd.y : (rd.y >= 0 ? 1e-8f : -1e-8f),
                              abs(rd.z) > 1e-8f ? rd.z : (rd.z >= 0 ? 1e-8f : -1e-8f));
        vec3 a = (bmin - ro) * inv, b = (bmax - ro) * inv;
        vec3 lo = min(a, b), hi = max(a, b);
        t0 = max(0.f, max(lo.x, max(lo.y, lo.z)));
        t1 = min(tMax, min(hi.x, min(hi.y, hi.z)));
        return t1 > t0;
    }
    float sampleDensity(vec3 wp, float *light = nullptr) const {
        if (nx <= 0 || ny <= 0 || nz <= 0 || density.empty()) return 0.f;
        vec3 u = (wp - bmin) / max(vec3(1e-6f), bmax - bmin);
        if (u.x < 0.f || u.x >= 1.f || u.y < 0.f || u.y >= 1.f || u.z < 0.f || u.z >= 1.f) return 0.f;
        int ix = clamp(int(u.x * nx), 0, nx - 1);
        int iy = clamp(int(u.y * ny), 0, ny - 1);
        int iz = clamp(int(u.z * nz), 0, nz - 1);
        size_t index = (size_t(iz) * ny + iy) * nx + ix;
        if (light && !emission.empty()) *light = emission[index];
        return density[index];
    }
};

struct V2Config {
    std::unordered_map<unsigned, vector<BsdfLayer>> stacks;
    std::unordered_map<unsigned, int> priorities;
    vector<vector<unsigned>> groups;
    bool enabled = false;
    float adaptiveThreshold = 0.f;
    int adaptiveMinSpp = 4;
    std::string checkpointIn, checkpointOut;
    bool tileSet = false;
    int tileX0 = 0, tileY0 = 0, tileX1 = 0, tileY1 = 0;
    std::unordered_map<unsigned, uint32_t> rayVis;
    std::unordered_map<unsigned, uint64_t> lightLink;
    std::unordered_map<unsigned, uint64_t> shadowLink;
    std::unordered_map<unsigned, std::array<float, 181>> ies;
    vector<V2Portal> portals;
    std::unordered_map<unsigned, V2MatBounces> matBounces;
    std::unordered_map<unsigned, bool> shadowCatchers;
    std::string shadowCatcherOut;
    bool profile = false;
    std::string cryptomatteOut, aovOut, deepOut;
    vector<V2CurveSeg> curves;
    unsigned curveGeomID = RTC_INVALID_GEOMETRY_ID;
    std::unordered_map<unsigned, vec3> motionBlurDelta;
    vector<V2VolumeBox> volumes;
    mutable vector<std::atomic<uint64_t>> objHits;
    mutable vector<std::atomic<uint64_t>> objBounces;
    vector<unsigned> curveIndicesTmp;

    uint32_t visMask(unsigned id) const {
        auto it = rayVis.find(id);
        return it == rayVis.end() ? 0x1Fu : it->second;
    }
    uint64_t lightMask(unsigned id) const {
        auto it = lightLink.find(id);
        return it == lightLink.end() ? ~uint64_t(0) : it->second;
    }
    uint64_t shadowMask(unsigned id) const {
        auto it = shadowLink.find(id);
        return it == shadowLink.end() ? ~uint64_t(0) : it->second;
    }
    bool isShadowCatcher(unsigned id) const {
        auto it = shadowCatchers.find(id);
        return it != shadowCatchers.end() && it->second;
    }
    float evalIES(unsigned lightIdx, vec3 axis, vec3 toReceiver) const {
        auto it = ies.find(lightIdx);
        if (it == ies.end()) return 1.f;
        float cosA = clamp(dot(unit(axis), unit(toReceiver)), -1.f, 1.f);
        float deg = clamp(degrees(acos(cosA)), 0.f, 180.f);
        int i0 = clamp(int(floor(deg)), 0, 179);
        float t = deg - float(i0);
        return it->second[i0] * (1.f - t) + it->second[i0 + 1] * t;
    }

    static V2Config loadFromEnv() {
        V2Config cfg;
        const char *envPath = std::getenv("AGENT3D_V2_CONFIG");
        if (!envPath || !envPath[0]) return cfg;
        std::ifstream f(envPath);
        if (!f) throw std::runtime_error(std::string("Cannot open AGENT3D_V2_CONFIG: ") + envPath);
        cfg.enabled = true;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string key;
            ss >> key;
            if (key == "instance_group") {
                unsigned id;
                auto &group = cfg.groups.emplace_back();
                while (ss >> id) group.push_back(id);
            } else if (key == "bsdf_layer") {
                unsigned id;
                BsdfLayer l;
                if (!(ss >> id >> l.coverage >> l.roughness >> l.metallic >> l.ior
                         >> l.color.r >> l.color.g >> l.color.b >> l.coat))
                    throw std::runtime_error("Invalid BSDF layer");
                cfg.stacks[id].push_back(l);
            } else if (key == "medium_priority") {
                unsigned id;
                int priority;
                if (!(ss >> id >> priority)) throw std::runtime_error("Invalid medium priority");
                cfg.priorities[id] = priority;
            } else if (key == "adaptive") {
                ss >> cfg.adaptiveThreshold >> cfg.adaptiveMinSpp;
                cfg.adaptiveMinSpp = max(2, cfg.adaptiveMinSpp);
            } else if (key == "checkpoint_in") {
                ss >> cfg.checkpointIn;
            } else if (key == "checkpoint_out") {
                ss >> cfg.checkpointOut;
            } else if (key == "tile") {
                ss >> cfg.tileX0 >> cfg.tileY0 >> cfg.tileX1 >> cfg.tileY1;
                cfg.tileSet = true;
            } else if (key == "ray_vis") {
                unsigned id = 0; uint32_t m = 0x1Fu;
                ss >> id >> m;
                cfg.rayVis[id] = m;
            } else if (key == "light_link") {
                unsigned id = 0; uint64_t m = ~uint64_t(0);
                ss >> id >> m;
                cfg.lightLink[id] = m;
            } else if (key == "shadow_link") {
                unsigned id = 0; uint64_t m = ~uint64_t(0);
                ss >> id >> m;
                cfg.shadowLink[id] = m;
            } else if (key == "ies") {
                unsigned lidx = 0; ss >> lidx;
                std::array<float, 181> arr{};
                for (int i = 0; i < 181; ++i) ss >> arr[i];
                cfg.ies[lidx] = arr;
            } else if (key == "portal") {
                V2Portal pt;
                ss >> pt.p.x >> pt.p.y >> pt.p.z >> pt.u.x >> pt.u.y >> pt.u.z >> pt.v.x >> pt.v.y >> pt.v.z;
                vec3 cr = cross(pt.u, pt.v);
                pt.area = length(cr);
                pt.n = pt.area > 1e-8f ? cr / pt.area : vec3(0, 0, -1);
                if (pt.area > 1e-8f) cfg.portals.push_back(pt);
            } else if (key == "mat_bounces") {
                unsigned id = 0; V2MatBounces mb;
                ss >> id >> mb.maxDiff >> mb.maxGloss >> mb.maxTrans;
                cfg.matBounces[id] = mb;
            } else if (key == "shadow_catcher") {
                unsigned id = 0; ss >> id;
                cfg.shadowCatchers[id] = true;
            } else if (key == "shadow_catcher_out") {
                ss >> cfg.shadowCatcherOut;
            } else if (key == "profile") {
                int v = 0; ss >> v;
                cfg.profile = (v != 0);
            } else if (key == "cryptomatte_out") {
                ss >> cfg.cryptomatteOut;
            } else if (key == "aov_out") {
                ss >> cfg.aovOut;
            } else if (key == "deep_out") {
                ss >> cfg.deepOut;
            } else if (key == "hair") {
                static_assert(sizeof(V2CurveSeg) == 12 * sizeof(float));
                size_t count = 0;
                ss >> count;
                std::string path;
                std::getline(ss >> std::ws, path);
                std::ifstream file(path, std::ios::binary | std::ios::ate);
                size_t first = cfg.curves.size();
                if (!file || !count || count > UINT32_MAX / 2 - first ||
                    file.tellg() != std::streamoff(count * sizeof(V2CurveSeg)))
                    throw std::runtime_error("Invalid packed hair data");
                cfg.curves.resize(first + count);
                file.seekg(0);
                if (!file.read(reinterpret_cast<char *>(cfg.curves.data() + first),
                               count * sizeof(V2CurveSeg)))
                    throw std::runtime_error("Incomplete hair data");
            } else if (key == "curve") {
                V2CurveSeg c;
                ss >> c.r0 >> c.p0.x >> c.p0.y >> c.p0.z >> c.r1 >> c.p1.x >> c.p1.y >> c.p1.z
                   >> c.color.x >> c.color.y >> c.color.z;
                cfg.curves.push_back(c);
            } else if (key == "motion_blur_delta") {
                unsigned id = 0; vec3 dl{};
                ss >> id >> dl.x >> dl.y >> dl.z;
                cfg.motionBlurDelta[id] = dl;
            } else if (key == "vdb_box" || key == "fluid_box") {
                V2VolumeBox vb; std::string binPath;
                ss >> vb.bmin.x >> vb.bmin.y >> vb.bmin.z >> vb.bmax.x >> vb.bmax.y >> vb.bmax.z
                   >> vb.nx >> vb.ny >> vb.nz >> vb.sigmaT >> vb.albedo >> vb.g;
                if (key == "fluid_box")
                    ss >> vb.emissionColor.x >> vb.emissionColor.y >> vb.emissionColor.z;
                std::getline(ss >> std::ws, binPath);
                size_t total = size_t(max(0, vb.nx)) * size_t(max(0, vb.ny)) * size_t(max(0, vb.nz));
                if (total > 0) {
                    std::ifstream bf(binPath, std::ios::binary);
                    if (!bf) throw std::runtime_error("Cannot open vdb_box density binary: " + binPath);
                    vb.density.resize(total);
                    bf.read(reinterpret_cast<char *>(vb.density.data()), std::streamsize(total * sizeof(float)));
                    if (key == "fluid_box") {
                        vb.emission.resize(total);
                        bf.read(reinterpret_cast<char *>(vb.emission.data()), std::streamsize(total * sizeof(float)));
                    }
                    if (!bf) throw std::runtime_error("Truncated volume grid: " + binPath);
                    cfg.volumes.push_back(std::move(vb));
                }
            }
        }
        return cfg;
    }
};

struct Scene {
    Camera camera = get<Camera>();
    RenderCfg renderCfg = get<RenderCfg>();
    Sky sky = get<Sky>();
    vector<Light> lights = block<Light>(get<unsigned>());
    unsigned photonCount = get<unsigned>();
    float photonRadius = get<float>();
    V2Config v2 = V2Config::loadFromEnv();
    HdrImage panorama{};
    EnvSampler envSampler{};
    EmissiveLights emissive{};
    BrdfLut brdfLut{};
    vec3 environment(vec3 d) const {
        if (!panorama.w)
            return sky.radiance(d);
        vec2 uv(.5f - atan(d.y, d.x) / (2 * PI), acos(clamp(d.z, -1.f, 1.f)) / PI);
        return panorama.sample(uv) * sky.strength;
    }
    vector<Texture> textures;
    vector<ProtoMesh> protos;
    vector<Mesh> meshes;
    bool hasGlass = false;
#ifdef AGENT3D_VULKAN
    // Keep the CPU reference functions compilable without creating an Embree scene.
    RTCScene scene = nullptr;
#else
    RtcHandle<RTCDevice, rtcReleaseDevice> device{rtcNewDevice(nullptr)};
    using Blas = RtcHandle<RTCScene, rtcReleaseScene>;
    vector<std::unique_ptr<Blas>> prototypes;
    vector<std::unique_ptr<Blas>> groups;
    struct Placement {
        RTCScene parent;
        unsigned slot;
    };
    vector<Placement> placements;
    RtcHandle<RTCScene, rtcReleaseScene> scene{rtcNewScene(device)};

    void prepareInstances() {
        for (unsigned id = 0; id < meshes.size(); ++id)
            placements.push_back({scene, id});
        // World transforms are already composed by the GLB reader. The second
        // level partitions the TLAS without applying the parent transform twice.
        if constexpr (RTC_MAX_INSTANCE_LEVEL_COUNT >= 2) {
            for (const auto &members : v2.groups) {
                auto &group = groups.emplace_back(std::make_unique<Blas>(rtcNewScene(device)));
                for (unsigned i = 0; i < members.size(); ++i)
                    placements.at(members[i]) = {*group, i};
            }
        }
        if (!v2.groups.empty())
            std::cerr << "AGENT3D_INSTANCE_LEVELS: " << (groups.empty() ? 1 : 2) << "\n";
    }

    RTCGeometry instanceGeometry(unsigned id) const {
        auto slot = placements.at(id);
        return rtcGetGeometry(slot.parent, slot.slot);
    }

    void commitInstances(bool initial) {
        for (unsigned i = 0; i < groups.size(); ++i) {
            rtcCommitScene(*groups[i]);
            unsigned groupId = unsigned(meshes.size()) + 1 + i; // reserve curves
            if (initial) {
                RtcHandle<RTCGeometry, rtcReleaseGeometry> container{
                    rtcNewGeometry(device, RTC_GEOMETRY_TYPE_INSTANCE)};
                rtcSetGeometryInstancedScene(container, *groups[i]);
                mat4 identity(1.f);
                rtcSetGeometryTransform(container, 0, RTC_FORMAT_FLOAT4X4_COLUMN_MAJOR, &identity[0][0]);
                rtcCommitGeometry(container);
                rtcAttachGeometryByID(scene, container, groupId);
            } else {
                auto container = rtcGetGeometry(scene, groupId);
                rtcSetGeometryInstancedScene(container, *groups[i]);
                rtcCommitGeometry(container);
            }
        }
        rtcCommitScene(scene);
        if (rtcGetDeviceError(device) != RTC_ERROR_NONE)
            throw std::runtime_error("Embree scene error");
    }

    void bindPrototype(RTCGeometry instance, Mesh &m) {
        auto &pr = protos.at(m.protoId);
        m.proto = &pr;
        if (prototypes.empty()) prototypes.resize(protos.size());
        // Alpha filters depend on the instance material. Keep their geometry private.
        std::unique_ptr<Blas> masked;
        auto &blas = m.cutoff >= 0 ? masked : prototypes[m.protoId];
        if (!blas) {
            blas = std::make_unique<Blas>(rtcNewScene(device));
            RtcHandle<RTCGeometry, rtcReleaseGeometry> triangles{
                rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE)};
            rtcSetSharedGeometryBuffer(triangles, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
                                       pr.vertices.data(), 0, sizeof(vec3), pr.vertices.size() - 1);
            rtcSetSharedGeometryBuffer(triangles, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
                                       pr.faces.data(), 0, sizeof(uvec3), pr.faces.size());
            if (m.cutoff >= 0) {
                rtcSetGeometryUserData(triangles, &m);
                rtcSetGeometryIntersectFilterFunction(triangles, mask);
                rtcSetGeometryOccludedFilterFunction(triangles, mask);
            }
            rtcCommitGeometry(triangles);
            rtcAttachGeometryByID(*blas, triangles, 0);
            rtcCommitScene(*blas);
        }
        rtcSetGeometryInstancedScene(instance, *blas);
    }

    void setTransform(RTCGeometry geom, unsigned id) {
        const mat4 &world = meshes[id].world;
        auto delta = v2.motionBlurDelta.find(id);
        if (delta != v2.motionBlurDelta.end()) {
            rtcSetGeometryTimeStepCount(geom, 2);
            mat4 end = world;
            end[3] += vec4(delta->second, 0);
            rtcSetGeometryTransform(geom, 1, RTC_FORMAT_FLOAT4X4_COLUMN_MAJOR, &end[0][0]);
        }
        rtcSetGeometryTransform(geom, 0, RTC_FORMAT_FLOAT4X4_COLUMN_MAJOR, &world[0][0]);
    }
#endif

    Scene() {
        if (get<unsigned>()) {
            panorama.w = get<int>();
            panorama.h = get<int>();
            if (panorama.w <= 0 || panorama.h <= 0)
                throw std::runtime_error("Invalid panorama dimensions");
            panorama.pixels = readAsset<vec3>(size_t(panorama.w) * size_t(panorama.h));
            envSampler.build(panorama, sky.strength);
        }
        textures.resize(1 + get<unsigned>());
        for (size_t i = 1; i < textures.size(); i++) {
            auto &t = textures[i];
            t.w = get<int>();
            t.h = get<int>();
            if (t.w <= 0 || t.h <= 0)
                throw std::runtime_error("Invalid texture dimensions");
            t.pixels = readAsset<u8vec4>(size_t(t.w) * size_t(t.h));
        }
        // B01: Read deduplicated local prototype geometry table once.
        protos.resize(get<unsigned>());
        for (unsigned pid = 0; pid < protos.size(); pid++) {
            ProtoMesh &pr = protos[pid];
            unsigned count = get<unsigned>();
            pr.vertices.resize(count + 1);
            readBlock(pr.vertices.data(), count);
            if (get<unsigned>())
                pr.normals = readAsset<vec3>(count);
            if (get<unsigned>())
                pr.texcoords = readAsset<vec2>(count);
            unsigned tris = get<unsigned>();
            if (get<unsigned>() == 2) {
                auto small = readAsset<u16vec3>(tris);
                pr.faces.assign(small.begin(), small.end());
            } else
                pr.faces = readAsset<uvec3>(tris);
            for (auto f : pr.faces)
                if (max(f.x, max(f.y, f.z)) >= count)
                    throw std::runtime_error("Invalid GLB index");
            pr.version = 1;
        }
        const mat4 zupMat(
            vec4(1, 0, 0, 0),
            vec4(0, 0, 1, 0),
            vec4(0, -1, 0, 0),
            vec4(0, 0, 0, 1)
        );
        meshes.resize(get<unsigned>());
#ifndef AGENT3D_VULKAN
        prepareInstances();
#endif
        for (unsigned id = 0; id < meshes.size(); id++) {
            Mesh &m = meshes[id];
            m.protoId = get<unsigned>();
            m.logicalId = get<unsigned>();
            if (m.protoId >= protos.size())
                throw std::runtime_error("Invalid prototype id");
            mat4 gltfTransform = get<mat4>();
            m.world = zupMat * gltfTransform;
            float det = determinant(mat3(m.world));
            m.detSign = det < 0.f ? -1.f : 1.f;
            m.normalMat = std::abs(det) > 1e-12f ? transpose(inverse(mat3(m.world))) : mat3(1.f);
            m.tint = get<vec4>();
            m.cutoff = get<float>();
            m.rough = get<float>();
            m.metal = get<float>();
            m.normalScale = get<float>();
            m.ao = get<float>();
            m.transmission = get<float>();
            m.ior = get<float>();
            m.absorption = get<vec3>();
            m.ripple = get<float>();
            m.emission = get<vec3>();
            m.emission *= get<float>();
            m.layers = get<Layers>();
            m.hidden = get<unsigned>() != 0;
            m.base = &textures.at(get<unsigned>());
            m.normal = &textures.at(get<unsigned>());
            m.orm = &textures.at(get<unsigned>());
            m.occlusion = &textures.at(get<unsigned>());
            for (auto &slot : m.layerMaps) slot=&textures.at(get<unsigned>());
            m.viewExponent=get<unsigned>();
            hasGlass |= m.transmission > 0 || m.viewExponent;
#ifndef AGENT3D_VULKAN
            if (auto it = v2.stacks.find(id); it != v2.stacks.end()) m.stack = it->second;
            if (auto it = v2.priorities.find(id); it != v2.priorities.end()) m.priority = it->second;
            RtcHandle<RTCGeometry, rtcReleaseGeometry> geom{
                rtcNewGeometry(device, RTC_GEOMETRY_TYPE_INSTANCE)};
            bindPrototype(geom, m);
            setTransform(geom, id);
            if (m.hidden) rtcDisableGeometry(geom);
            rtcCommitGeometry(geom);
            rtcAttachGeometryByID(placements[id].parent, geom, placements[id].slot);
#endif
        }
        emissive.build(meshes, protos);
#ifndef AGENT3D_VULKAN
        if (v2.profile) {
            v2.objHits = vector<std::atomic<uint64_t>>(meshes.size());
            v2.objBounces = vector<std::atomic<uint64_t>>(meshes.size());
            for (size_t pi = 0; pi < meshes.size(); ++pi) {
                v2.objHits[pi].store(0);
                v2.objBounces[pi].store(0);
            }
        }
        if (!v2.curves.empty()) {
            const size_t nC = v2.curves.size();
            v2.curveIndicesTmp.resize(nC);
            RtcHandle<RTCGeometry, rtcReleaseGeometry> cgeom{
                rtcNewGeometry(device, RTC_GEOMETRY_TYPE_ROUND_LINEAR_CURVE)};
            vec4 *cbuf = static_cast<vec4 *>(rtcSetNewGeometryBuffer(
                cgeom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4, sizeof(vec4), nC * 2));
            for (size_t i = 0; i < nC; ++i) {
                const auto &c = v2.curves[i];
                cbuf[2*i] = vec4(c.p0, c.r0);
                cbuf[2*i+1] = vec4(c.p1, c.r1);
                v2.curveIndicesTmp[i] = unsigned(i * 2);
            }
            rtcSetSharedGeometryBuffer(cgeom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
                                       v2.curveIndicesTmp.data(), 0, sizeof(unsigned), nC);
            rtcCommitGeometry(cgeom);
            v2.curveGeomID = unsigned(meshes.size());
            rtcAttachGeometryByID(scene, cgeom, v2.curveGeomID);
        }
        commitInstances(true);
#endif
    }
};

RTCRay ray(vec3 p, vec3 d, float far, unsigned mask, float near = EPS) {
    return {p.x, p.y, p.z, near, d.x, d.y, d.z, 0, far, mask, 0, 0};
}

// Preserve the logical geometry ID used by shading, visibility and diagnostics.
void intersect(const Scene &scene, RTCRayHit &r) {
    r.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
    rtcIntersect1(scene.scene, &r);
    if (r.hit.geomID != RTC_INVALID_GEOMETRY_ID && r.hit.instID[0] != RTC_INVALID_GEOMETRY_ID)
        r.hit.geomID = r.hit.instID[0];
    if constexpr (RTC_MAX_INSTANCE_LEVEL_COUNT >= 2) {
        if (r.hit.geomID != RTC_INVALID_GEOMETRY_ID && r.hit.geomID > scene.meshes.size()) {
            unsigned group = r.hit.geomID - unsigned(scene.meshes.size()) - 1;
            r.hit.geomID = scene.v2.groups[group][r.hit.instID[1]];
        }
    }
}

struct Surface {
    vec3 color, n, ng;
    float rough, metal, transmission;
    Layers layers;
    bool entering;
    Surface(const Mesh &m, const RTCHit &hit, vec3 view) {
#ifdef AGENT3D_VULKAN
        (void)m; (void)hit; (void)view;
        color = vec3(0); n = ng = vec3(0, 0, 1); rough = 1; metal = transmission = 0; layers = {}; entering = true;
#else
        layers = m.layers;
        const auto &pr = *m.proto;
        auto f = pr.faces[hit.primID];
        unsigned a = f.x, b = f.y, c = f.z;
        vec3 w(1 - hit.u - hit.v, hit.u, hit.v);
        vec2 uv = m.uv({a, b, c}, w);
        ng = unit(m.normalMat * vec3(hit.Ng_x, hit.Ng_y, hit.Ng_z));
        n = pr.normals.empty() ? ng
                              : unit(m.normalMat * (w.x * pr.normals[a] + w.y * pr.normals[b] + w.z * pr.normals[c]), ng);
        if (dot(n, ng) < 0)
            n = -n;
        if (m.normal->w && !pr.texcoords.empty()) {
            vec2 u = pr.texcoords[b] - pr.texcoords[a], v = pr.texcoords[c] - pr.texcoords[a];
            float det = u.x * v.y - u.y * v.x;
            if (abs(det) > 1e-10f) {
                vec3 t =
                    ((pr.vertices[b] - pr.vertices[a]) * v.y - (pr.vertices[c] - pr.vertices[a]) * u.y) *
                    sign(det);
                t = mat3(m.world) * t;
                t = unit(t - dot(t, n) * n, tangent(n));
                vec3 map = vec3(m.normal->sample(uv)) * 2.f - 1.f;
                vec3 mapped = unit(n * map.z + t * map.x + cross(n, t) * (m.detSign * sign(det)) * map.y, n);
                n = unit(mix(n, mapped, m.normalScale), n);
            }
        }
        entering = dot(ng, view) >= 0;
        if (!entering) {
            ng = -ng;
            n = -n;
        }
        if (dot(n, view) < 0)
            n = ng;
        vec3 orm = m.orm->sample(uv);
        rough = clamp(m.rough * orm.g, .035f, 1.f);
        metal = m.metal * orm.b;
        vec3 rgb = m.base->sample(uv, true);
        // Match Blender's glTF importer: do not multiply baked raster AO into Base Color.
        color = vec3(m.tint) * rgb;
        auto map = [&](int i, bool srgb=false){return m.layerMaps[i]->sample(uv,srgb);};
        layers.coat *= map(0).r;
        layers.coatRoughness *= map(1).g;
        layers.anisotropy *= map(2).b;
        layers.sheen *= map(3,true).r;
        layers.film *= map(4).r;
        transmission = m.transmission * map(5).r;
        layers.subsurface *= map(6).r;
        if (m.viewExponent) {
            float t=pow(1.f-clamp(dot(view,n),0.f,1.f),float(m.viewExponent));
            color=mix(color,vec3(map(7,true)),t);
            vec3 surface=mix(vec3(metal,rough,transmission),vec3(map(8)),t);
            metal=surface.x; rough=max(.035f,surface.y); transmission=surface.z;
            vec3 coat=mix(vec3(layers.coat,layers.coatRoughness,layers.anisotropy),vec3(map(9)),t);
            layers.coat=coat.x; layers.coatRoughness=coat.y; layers.anisotropy=coat.z;
            vec3 fiber=mix(vec3(layers.sheen,layers.subsurface,layers.film),vec3(map(10)),t);
            layers.sheen=fiber.x; layers.subsurface=fiber.y; layers.film=fiber.z;
        }
#endif
    }
};

// Unpolarized dielectric Fresnel equations. The normal faces the incident ray.
// eta is n_incident / n_transmitted. A critical angle has no transmission.
float dielectric(float ci, float eta, float &ct) {
    ci = clamp(ci, 0.f, 1.f);
    if (eta == 1) {
        ct = ci;
        return 0;
    }
    float sin2 = eta * eta * (1 - ci * ci);
    if (sin2 >= 1) {
        ct = 0;
        return 1;
    }
    ct = sqrt(1 - sin2);
    float rs = (eta * ci - ct) / (eta * ci + ct);
    float rp = (ci - eta * ct) / (ci + eta * ct);
    return .5f * (rs * rs + rp * rp);
}
float dielectric(float ci, float eta) {
    float ct;
    return dielectric(ci, eta, ct);
}

// Ordered stochastic coverage. Each opaque lobe gets the fraction of light
// left by the layers above it. A clear interface only intercepts Fresnel energy.
// Keep the selected lobe fixed for NEE, path sampling and the MIS PDF.
float selectLayer(const Mesh &m, Surface &s, vec3 view, Sampler &rng) {
    for (const auto &l : m.stack) {
        float probability = l.coverage;
        if (l.coat) probability *= dielectric(dot(view, s.n), 1.f / l.ior);
        if (rng.next() >= probability) continue;
        s.layers = {};
        s.color = l.color;
        s.rough = max(.035f, l.roughness);
        s.metal = l.coat ? 1.f : l.metallic;
        s.transmission = 0;
        return l.ior;
    }
    return m.ior;
}

// Sort active media by priority. Equal priorities retain the usual nested
// last-entered rule. A reflected ray never mutates the active set.
struct Media {
    const Mesh *layers[MAX_DEPTH]{};
    int count = 0;
    int band = -1;

    const Mesh *current() const { return count ? layers[count - 1] : nullptr; }
    float index(const Mesh &m) const {
        return band < 0 ? m.ior : m.ior + (band-1)*.025f*(m.ior-1.f)*m.layers.dispersion;
    }
    int find(const Mesh &m) const {
        for (int i = count - 1; i >= 0; --i)
            if (layers[i] == &m) return i;
        return -1;
    }
    bool hidden(const Mesh &m, bool entering) const {
        if (!count) return false;
        return entering ? m.priority < current()->priority : current() != &m;
    }
    float ratio(const Mesh &m, bool entering) const {
        if (hidden(m, entering)) return 1.f;
        if (entering) return (count ? index(*current()) : 1.f) / index(m);
        return index(m) / (count > 1 ? index(*layers[count - 2]) : 1.f);
    }
    void crossBoundary(const Mesh &m, bool entering) {
        int i = find(m);
        if (entering) {
            if (i >= 0 || count == MAX_DEPTH) return;
            i = count++;
            while (i && layers[i-1]->priority > m.priority) {
                layers[i] = layers[i-1];
                --i;
            }
            layers[i] = &m;
        } else if (i >= 0) {
            for (; i+1 < count; ++i) layers[i] = layers[i+1];
            --count;
        }
    }
};

// Sample the GGX distribution of visible normals in the incident hemisphere.
vec3 glassNormal(vec3 n, vec3 view, float rough, Sampler &rng, float aspect=1.f) {
    float a = rough * rough;
    vec3 t = tangent(n), b = cross(n, t);
    vec3 v = unit({a * dot(t, view)/aspect, a * dot(b, view)*aspect, dot(n, view)});
    vec3 x = unit({-v.y, v.x, 0}, vec3(1, 0, 0)), y = cross(v, x);
    vec2 disk = rng.disk();
    disk.y = mix(sqrt(max(0.f, 1 - disk.x * disk.x)), disk.y, .5f * (1 + v.z));
    vec3 h = disk.x * x + disk.y * y + sqrt(max(0.f, 1 - dot(disk, disk))) * v;
    return unit(a * (t * (h.x/aspect) + b * (h.y*aspect)) + n * max(0.f, h.z), n);
}

bool scatterGlass(const Mesh &m, const Surface &s, Media &media, Sampler &rng, vec3 &p, vec3 &d,
                  vec3 &weight, bool radiance = true) {
    if (media.hidden(m, s.entering)) {
        media.crossBoundary(m, s.entering);
        p -= s.ng * EPS;
        return true;
    }
    if (m.layers.dispersion && media.band < 0) {
        media.band = min(2, int(3*rng.next()));
        vec3 selection(0);
        selection[media.band] = 3;
        weight *= selection;
    }
    float eta = media.ratio(m, s.entering);
    vec3 h = glassNormal(s.n, -d, s.rough, rng);
    float ci = clamp(-dot(d, h), 0.f, 1.f), ct;
    bool reflected = rng.next() < dielectric(ci, eta, ct);
    vec3 out = reflected ? reflect(d, h) : eta * d + (eta * ci - ct) * h;
    float side = reflected ? 1.f : -1.f;
    if (side * dot(out, s.ng) <= 0)
        return false;
    // Outgoing Smith masking term for the sampled visible microfacet.
    float cosOut = abs(dot(out, s.n)), a = s.rough * s.rough;
    weight *= 2 * cosOut / (cosOut + sqrt(a * a + (1 - a * a) * cosOut * cosOut));
    if (!reflected) {
        media.crossBoundary(m, s.entering);
        // The radiance Jacobian does not apply to photon flux.
        if (radiance)
            weight *= eta * eta;
        if (s.entering)
            weight *= s.color;
    }
    d = unit(out);
    p += side * s.ng * EPS;
    return true;
}

// Direct paths without a glass vertex are sampled from the receiver. All
// paths containing at least one glass vertex are sampled from the lights.
vec3 visibility(const Scene &scene, vec3 p, vec3 d, float dist, float near = EPS,
                unsigned lightIdx = ~0u) {
    if (scene.v2.enabled && (!scene.v2.rayVis.empty() || (!scene.v2.shadowLink.empty() && lightIdx < 64u))) {
        vec3 curP = p;
        float rem = dist - near;
        float curNear = near;
        for (int skip = 0; skip < 8 && rem > EPS; ++skip) {
            RTCRayHit sh{};
            sh.ray = ray(curP, d, rem, 1, curNear);
            sh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
            intersect(scene, sh);
            if (sh.hit.geomID == RTC_INVALID_GEOMETRY_ID)
                break;
            unsigned gid = sh.hit.geomID;
            if (gid < scene.meshes.size()) {
                bool castsShadow = (scene.v2.visMask(gid) & 16u) != 0u;
                bool linked = (lightIdx >= 64u) || ((scene.v2.shadowMask(gid) & (uint64_t(1) << lightIdx)) != 0u);
                if (!castsShadow || !linked) {
                    curP += d * (sh.ray.tfar + EPS);
                    rem -= (sh.ray.tfar + EPS);
                    curNear = EPS;
                    continue;
                }
            }
            return vec3(0);
        }
        float start;
        float tr = exp(-scene.sky.density * scene.sky.segment(p, d, dist, start));
        return vec3(tr);
    }
    auto shadow = ray(p, d, dist - near, 1, near);
    rtcOccluded1(scene.scene, &shadow);
    if (shadow.tfar < 0)
        return vec3(0);
    float start;
    return vec3(exp(-scene.sky.density * scene.sky.segment(p, d, dist, start)));
}

struct Photon {
    vec3 position, normal, incoming, flux;
    unsigned receiver = RTC_INVALID_GEOMETRY_ID;
};
constexpr unsigned VOLUME = RTC_INVALID_GEOMETRY_ID - 1;

struct Target {
    unsigned geometry, face, light;
    float area;
    double mass, cdf;
};

// Importance sample the solid angle covered by the glass. The CDF only
// chooses a triangle: the PDF in the flux calculation uses its exact area.
vector<Target> targets(const Scene &scene, float &area) {
    vector<Target> out;
    double sum = 0;
    for (unsigned id = 0; id < scene.meshes.size(); ++id) {
        const auto &m = scene.meshes[id];
        if (m.hidden || (m.transmission <= 0 && !m.viewExponent))
            continue;
        const auto &pr = scene.protos[m.protoId];
        for (unsigned i = 0; i < pr.faces.size(); ++i) {
            auto f = pr.faces[i];
            if (m.detSign < 0.f) std::swap(f.y, f.z);
            vec3 a = vec3(m.world * vec4(pr.vertices[f.x], 1.f));
            vec3 b = vec3(m.world * vec4(pr.vertices[f.y], 1.f));
            vec3 c = vec3(m.world * vec4(pr.vertices[f.z], 1.f));
            vec3 normal = cross(b - a, c - a);
            float surface = length(normal) * .5f;
            if (!(surface > 0))
                continue;
            area += surface;
            normal /= 2 * surface;
            for (unsigned j = 0; j < scene.lights.size(); ++j) {
                const auto &l = scene.lights[j];
                if (l.visibleTransmission == 0.f)
                    continue;
                vec3 delta = l.pos - (a + b + c) / 3.f;
                float r = l.size * .5f;
                float dist2 = dot(delta, delta) + r * r + surface;
                float projected = min(1.f, (abs(dot(normal, delta)) + r) * inversesqrt(dist2));
                double mass = l.power * surface * max(projected, .01f) / dist2;
                if (!(mass > 0))
                    continue;
                sum += mass;
                out.push_back({id, i, j, surface, mass, sum});
            }
        }
    }
    return out;
}

vec3 sampleLightPoint(const Light &l, vec3 axis, Sampler &rng) {
    vec3 t = tangent(axis);
    vec3 b = cross(axis, t);
    if (l.area == 1.f)
        return l.pos + t * ((rng.next() - .5f) * l.size) + b * ((rng.next() - .5f) * l.size);
    vec2 sample = rng.disk() * (l.size * .5f);
    return l.pos + t * sample.x + b * sample.y;
}

void emitPhoton(const Scene &scene, const Target &target, double normalization, Sampler &rng,
                Photon &photon) {
    const Mesh &glass = scene.meshes[target.geometry];
    const auto &gpr = scene.protos[glass.protoId];
    auto f = gpr.faces[target.face];
    if (glass.detSign < 0.f) std::swap(f.y, f.z);
    float u = sqrt(rng.next()), v = rng.next();
    vec3 goal = vec3(glass.world * vec4(
        (1 - u) * gpr.vertices[f.x] + u * ((1 - v) * gpr.vertices[f.y] + v * gpr.vertices[f.z]), 1.f));
    const Light &light = scene.lights[target.light];
    if (light.area == 2.f)
        return;
    vec3 axis = unit(light.area == 1.f ? light.look - light.pos : goal - light.pos);
    vec3 p = sampleLightPoint(light, axis, rng);
    vec3 d = unit(goal - p);
    float intensity = light.power * (light.area == 1.f ? max(0.f, dot(axis, d)) : .25f) / PI;
    if (intensity <= 0)
        return;
    vec3 flux = light.rgb * (intensity * target.area * float(normalization / target.mass));
    Media media;
    for (int depth = 0; depth < MAX_DEPTH; depth++) {
        RTCRayHit r{};
        r.ray = ray(p, d, 1e6f, 1);
        r.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        intersect(scene, r);
        if (!depth && (r.hit.geomID != target.geometry || r.hit.primID != target.face))
            return; // Hidden target, cutout or back side. Count the first interface only.
        if (auto inside = media.current()) {
            flux *= exp(-inside->absorption * r.ray.tfar);
        } else {
            float near;
            float len = scene.sky.segment(p, d, r.ray.tfar, near);
            if (!depth)
                flux *= exp(-scene.sky.density * len);
            else if (len > 0) {
                float flight = -log(1.f - rng.next()) / scene.sky.density;
                if (flight < len) {
                    // Camera paths already sample the scattering coefficient.
                    photon = {p + d * (near + flight), vec3(0), -d, flux / scene.sky.density, VOLUME};
                    return;
                }
            }
        }
        if (r.hit.geomID >= scene.meshes.size())
            return;
        const Mesh &m = scene.meshes[r.hit.geomID];
        Surface s(m, r.hit, -d);
        selectLayer(m, s, -d, rng);
        p += d * r.ray.tfar;
        if (!depth) {
            flux *= s.transmission * abs(dot(s.ng, d)) / (r.ray.tfar * r.ray.tfar);
        } else if (s.transmission <= 0 || (s.transmission < 1 && rng.next() >= s.transmission)) {
            // The camera independently selects the non-glass lobe at the receiver.
            photon = {p, s.ng, -d, flux / (1 - s.transmission), r.hit.geomID};
            return;
        }
        if (!scatterGlass(m, s, media, rng, p, d, flux, false))
            return;
    }
}

// One hash lookup per gather. A photon overlaps at most two cells per axis.
// Store indices only, and check coordinates and receiver after hashing.
struct Caustics {
    vector<Photon> photons;
    vector<unsigned> offsets, indices;
    float radius = 0;
    unsigned hash(ivec3 cell, unsigned receiver) const {
        uvec3 c(cell);
        return (c.x * 73856093u ^ c.y * 19349663u ^ c.z * 83492791u ^ receiver * 2654435761u) %
               (offsets.size() - 1);
    }
    float support(unsigned id) const { return id == VOLUME ? 6 * radius : radius; }

    template <typename Add> void indexPhotons(Add add) {
        for (unsigned i = 0; i < photons.size(); ++i) {
            auto &ph = photons[i];
            vec3 q = ph.position / (2 * support(ph.receiver));
            ivec3 base = floor(q - .5f);
            unsigned buckets[8];
            for (int k = 0; k < 8; k++) {
                ivec3 cell = base + ivec3(k & 1, (k >> 1) & 1, k >> 2);
                unsigned h = hash(cell, ph.receiver);
                if (std::find(buckets, buckets + k, h) == buckets + k)
                    add(h, i);
                buckets[k] = h;
            }
        }
    }
    Caustics() = default;
    Caustics(const Scene &scene, int spp) {
        if (!scene.hasGlass || scene.lights.empty())
            return;
        float area = 0;
        auto table = targets(scene, area);
        if (table.empty())
            return;
        int n = scene.photonCount ? scene.photonCount : clamp(spp * 24576, 262144, 1572864);
        radius =
            scene.photonRadius > 0 ? scene.photonRadius : clamp(sqrt(area * 60.f / n), .004f, .12f);
        photons.resize(n);
        double step = table.back().cdf / n;
#pragma omp parallel for schedule(dynamic, 1024)
        for (int i = 0; i < n; ++i) {
            Sampler rng{unsigned(i) ^ 0xf6312ae7u};
            double x = (i + double(rng.next())) * step;
            auto hit = std::lower_bound(table.begin(), table.end(), x,
                                        [](const Target &t, double val) { return t.cdf < val; });
            emitPhoton(scene, *hit, step, rng, photons[i]);
        }
        buildIndex();
    }

    void buildIndex() {
        photons.erase(
            std::remove_if(photons.begin(), photons.end(),
                           [](const Photon &ph) { return ph.receiver == RTC_INVALID_GEOMETRY_ID; }),
            photons.end());
        if (photons.empty())
            return;
        offsets.resize(photons.size() * 4 + 1024);
        indexPhotons([&](unsigned h, unsigned) { offsets[h + 1]++; });
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        indices.resize(offsets.back());
        auto cursor = offsets;
        indexPhotons([&](unsigned h, unsigned i) { indices[cursor[h]++] = i; });
    }
};

float phaseHG(float mu, float g) {
    float q = 1 + g * g - 2 * g * clamp(mu, -1.f, 1.f);
    return (1 - g * g) / (4 * PI * q * sqrt(q));
}

vec3 phaseDirection(vec3 d, float g, Sampler &rng) {
    float u = rng.next(), mu = 2 * u - 1;
    if (abs(g) > .001f) {
        float s = (1 - g * g) / (1 - g + 2 * g * u);
        mu = clamp((1 + g * g - s * s) / (2 * g), -1.f, 1.f);
    }
    float phi = 2 * PI * rng.next();
    vec3 t = tangent(d);
    return mu * d + sqrt(max(0.f, 1 - mu * mu)) * (cos(phi) * t + sin(phi) * cross(d, t));
}

float specularProb(const BrdfLut &brdfLut, const Surface &s, float ior, float nv) {
    if (s.metal >= .999f)
        return 1.f;
    float r0 = (ior - 1.f) / (ior + 1.f);
    vec2 lut = brdfLut.sample(nv, s.rough);
    float fCoat = clamp(r0 * r0 * lut.x + lut.y, 0.f, .999f);
    return clamp(mix(fCoat, 1.f, s.metal), .05f, .95f);
}

// Only enabled during the paired evaluation for diffuse/specular AOVs.
thread_local bool diffuseOnly = false;

// Anisotropic Trowbridge-Reitz distribution in the local tangent frame.
float aspectRatio(const Surface &s) { return sqrt(1.f-.9f*s.layers.anisotropy); }

float distribution(const Surface &s, vec3 h, float nh, float a) {
    if (!s.layers.anisotropy) return dGGX(nh,a);
    vec3 t=tangent(s.n);
    float aspect=aspectRatio(s);
    vec3 q(dot(h,t)*aspect/a,dot(h,cross(s.n,t))/(a*aspect),nh);
    float l=dot(q,q);
    return 1.f/(PI*a*a*l*l);
}

float smithLambda(const Surface &s, vec3 d, float nd, float a) {
    if (!s.layers.anisotropy) return lambdaGGX(nd,a);
    vec3 t=tangent(s.n);
    float aspect=aspectRatio(s);
    vec2 v(dot(d,t)/aspect,dot(d,cross(s.n,t))*aspect);
    return .5f*(sqrt(1.f+a*a*dot(v,v)/(nd*nd))-1.f);
}

vec3 response(const BrdfLut &brdfLut, const Surface &s, float ior, vec3 v, vec3 d, float nl,
              bool allowGlossy = true) {
    float nv = max(.001f, dot(s.n, v));
    float r0 = (ior - 1.f) / (ior + 1.f);
    vec2 lut = brdfLut.sample(nv, s.rough);
    float fCoat = clamp(r0 * r0 * lut.x + lut.y, 0.f, .999f);
    vec3 diff = (1.f - s.metal) * (1.f - fCoat) * s.color / PI;
    if (diffuseOnly || !allowGlossy)
        return diff;
    vec3 h = unit(d + v);
    float nh = max(0.f, dot(s.n, h));
    float vh = max(0.f, dot(v, h));
    float a = s.rough * s.rough;
    float fDiel = dielectric(vh, 1.f / ior);
    vec3 msMetal = vec3(1.f) + s.color * (1.f / max(lut.x + lut.y, .05f) - 1.f);
    vec3 fMetal = fresnel(s.color, vh) * msMetal;
    vec3 fSpec = mix(vec3(fDiel), fMetal, s.metal);
    const auto &layer=s.layers;
    if (layer.film) {
        // Two-interface interference sampled at three representative wavelengths in nm.
        float ct=sqrt(1.f-(1.f-vh*vh)/(1.3f*1.3f));
        vec3 phase=4.f*PI*1.3f*layer.thickness*ct/vec3(650,530,460);
        float r=dielectric(vh,1.f/1.3f);
        vec3 interference=2.f*sqrt(r*fSpec)*cos(phase);
        vec3 film=(r+fSpec+interference)/max(vec3(.0001f),1.f+r*fSpec+interference);
        fSpec=mix(fSpec,film,layer.film);
    }
    float denom=max(1e-7f,4.f*nl*nv);
    float g=1.f/(1.f+smithLambda(s,d,nl,a)+smithLambda(s,v,nv,a));
    vec3 base=diff+fSpec*distribution(s,h,nh,a)*g/denom;
    if (layer.sheen) {
        float grazing=pow(max(0.f,1.f-nh*nh),1.f);
        base+=layer.sheen*sqrt(s.color)*(.5f/PI)*grazing/max(.001f,nl+nv-nl*nv);
    }
    if (layer.coat) {
        float ac=max(.002f,layer.coatRoughness*layer.coatRoughness);
        float fc=layer.coat*dielectric(vh,1.f/1.5f);
        base=base*(1.f-fc)+fc*dGGX(nh,ac)*g2GGX(nl,nv,ac)/denom;
    }
    return base;
}

float bsdfPdf(const BrdfLut &brdfLut, const Surface &s, float ior, vec3 v, vec3 d) {
    float nl = dot(s.n, d);
    float nv = max(.001f, dot(s.n, v));
    if (nl <= 0.f)
        return 0.f;
    float pSpec = specularProb(brdfLut, s, ior, nv);
    vec3 h = unit(d + v);
    float nh = max(0.f, dot(s.n, h));
    float a = s.rough * s.rough;
    float pdfSpec = distribution(s,h,nh,a) / ((1.f+smithLambda(s,v,nv,a))*max(1e-7f,4.f*nv));
    if (s.layers.coat) {
        float ac=max(.002f,s.layers.coatRoughness*s.layers.coatRoughness);
        pdfSpec=mix(pdfSpec,dGGX(nh,ac)*g1GGX(nv,ac)/(4.f*nv),.5f*s.layers.coat);
    }
    float pdfDiff = nl / PI;
    return pSpec * pdfSpec + (1.f - pSpec) * pdfDiff;
}

// Normalized parabolic disk and ball kernels. Stratified subsampling caps
// the cost at dense foci without changing their expected energy.
vec3 gather(const Caustics &map, const BrdfLut &brdfLut, unsigned id, vec3 p, vec3 v,
            const Surface *s, float ior, float anisotropy, Sampler rng) {
    if (map.photons.empty())
        return vec3(0);
    float r = map.support(id);
    unsigned h = map.hash(ivec3(floor(p / (2 * r))), id);
    unsigned begin = map.offsets[h], count = map.offsets[h + 1] - begin;
    if (!count)
        return vec3(0);
    unsigned samples = min(32u, count);
    float stride = float(count) / samples;
    vec3 result(0);
    for (unsigned j = 0; j < samples; j++) {
        unsigned index = count == samples ? j : min(unsigned((j + rng.next()) * stride), count - 1);
        auto &ph = map.photons[map.indices[begin + index]];
        if (ph.receiver != id)
            continue;
        vec3 delta = ph.position - p;
        float kernel = 1 - dot(delta, delta) / (r * r);
        if (kernel <= 0)
            continue;
        if (s) {
            if (dot(s->ng, ph.normal) < .85f || abs(dot(delta, s->ng)) > .12f * r)
                continue;
            float nl = dot(s->n, ph.incoming);
            if (nl <= 0)
                continue;
            // Photon density already includes the geometric cosine.
            float correction = min(4.f, nl / max(.001f, dot(s->ng, ph.incoming)));
            result += ph.flux * (kernel * correction) *
                      response(brdfLut, *s, ior, v, ph.incoming, nl, true);
        } else {
            result += ph.flux * (kernel * phaseHG(dot(-v, ph.incoming), anisotropy));
        }
    }
    return result * (stride * (s ? 2.f : 15.f / (8 * r)) / (PI * r * r));
}

// Tangent-space Kajiya-Kay response with a normalized longitudinal lobe.
vec3 hairResponse(const V2CurveSeg &hair, vec3 view, vec3 light) {
    vec3 t = unit(hair.p1 - hair.p0);
    float tl = clamp(dot(t, light), -1.f, 1.f);
    float tv = clamp(dot(t, view), -1.f, 1.f);
    float sinL = sqrt(max(0.f, 1.f - tl * tl));
    float cone = max(0.f, sinL * sqrt(max(0.f, 1.f - tv * tv)) - tl * tv);
    float exponent = min(512.f, 2.f / max(.001f, hair.roughness * hair.roughness));
    float specular = sqrt(exponent / (2.f * PI)) * pow(cone, exponent);
    return sinL * (.94f * hair.color / PI + vec3(.06f * specular));
}

vec3 illuminate(const Scene &scene, const Light &l, vec3 p, vec3 v, const Surface *surface,
                float ior, Sampler &rng, unsigned lightIdx = ~0u, const V2CurveSeg *hair = nullptr) {
    vec3 d;
    float dist, intensity;
    vec3 axis(0, 0, -1);
    if (l.area == 2.f) {
        // Directional sun light: look - pos is light travel direction (or -pos if equal)
        vec3 dir = l.look - l.pos;
        if (dot(dir, dir) < 1e-8f)
            dir = -l.pos;
        axis = unit(dir, vec3(0, 0, -1));
        d = -axis;
        dist = 1e6f;
        intensity = l.power;
    } else if (l.area == 3.f) {
        // Spot light: point source with cone attenuation around unit(look - pos)
        axis = unit(l.look - l.pos, vec3(0, 0, -1));
        vec3 to = l.pos - p;
        float dist2 = dot(to, to);
        if (dist2 <= EPS * EPS)
            return vec3(0);
        dist = sqrt(dist2);
        d = to / dist;
        float cosTheta = dot(axis, -d);
        float halfAng = clamp(l.size > 0.f ? l.size : 0.6f, 0.05f, 1.5f);
        float cosOut = cos(halfAng);
        float cosIn = cos(halfAng * 0.72f);
        if (cosTheta <= cosOut)
            return vec3(0);
        float cone = clamp((cosTheta - cosOut) / max(1e-4f, cosIn - cosOut), 0.f, 1.f);
        intensity = l.power * cone * cone / (4.f * PI * dist2);
    } else if (l.area == 1.f) {
        axis = unit(l.look - l.pos);
        vec3 to = sampleLightPoint(l, axis, rng) - p;
        dist = length(to);
        if (dist <= EPS)
            return vec3(0);
        d = to / dist;
        intensity = l.power * max(0.f, -dot(axis, d)) / (PI * dist * dist);
    } else {
        // Uniform solid-angle sampling of the visible spherical emitter.
        // Rationalize 1-cos(theta) for small sources far from the receiver.
        vec3 to = l.pos - p;
        float dist2 = dot(to, to), radius = .5f * l.size;
        if (dist2 <= radius * radius || dist2 <= EPS * EPS)
            return vec3(0);
        float distance = sqrt(dist2);
        axis = to / distance;
        vec3 t = tangent(axis);
        float sin2Max = radius * radius / dist2;
        float cosMax = sqrt(max(0.f, 1.f - sin2Max));
        float u = rng.next() * sin2Max / (1.f + cosMax);
        float phi = rng.next() * 2.f * PI, sin2 = u * (2.f - u);
        d = (1.f - u) * axis + sqrt(sin2) * (cos(phi) * t + sin(phi) * cross(axis, t));
        dist = distance * (1.f - u) - sqrt(max(0.f, radius * radius - dist2 * sin2));
        if (dist <= EPS)
            return vec3(0);
        intensity = l.power / (2.f * PI * dist2 * (1.f + cosMax));
    }
    if (scene.v2.enabled && lightIdx != ~0u && !scene.v2.ies.empty())
        intensity *= scene.v2.evalIES(lightIdx, l.area == 0.f ? vec3(0, 0, -1) : axis, -d);
    float nl = surface ? dot(surface->n, d) : 1.f;
    if (surface && (nl <= 0 || dot(surface->ng, d) <= 0))
        return vec3(0);
    if (intensity <= 0.f)
        return vec3(0);
    vec3 incident = visibility(scene, p, d, dist, surface ? EPS : 0.f, lightIdx) * intensity * l.rgb;
    if (hair) return incident * hairResponse(*hair, v, d);
    if (!surface)
        return incident * phaseHG(dot(-v, d), scene.sky.anisotropy);
    return response(scene.brdfLut, *surface, ior, v, d, nl, l.visibleGlossy != 0.f) * incident * nl;
}

// Always sample soft area lights. Choose one local lamp by estimated irradiance.
vec3 direct(const Scene &scene, vec3 p, vec3 v, const Surface *surface, float ior, Sampler &rng,
            unsigned receiverId = RTC_INVALID_GEOMETRY_ID) {
    vec3 result(0);
    float sum = 0, selected = 0;
    const Light *lamp = nullptr;
    unsigned lampIdx = ~0u;
    uint64_t lmask = (scene.v2.enabled && receiverId < scene.meshes.size())
                         ? scene.v2.lightMask(receiverId)
                         : ~uint64_t(0);
    for (unsigned li = 0; li < unsigned(scene.lights.size()); ++li) {
        if (li < 64u && (lmask & (uint64_t(1) << li)) == 0u)
            continue;
        const auto &l = scene.lights[li];
        if (l.area > 0.f)
            result += illuminate(scene, l, p, v, surface, ior, rng, li);
        else {
            vec3 d = l.pos - p;
            float dist2 = .04f + dot(d, d);
            float w = l.power / dist2;
            if (surface)
                w *= max(0.f, dot(d, surface->n) + .5f * l.size) * inversesqrt(dist2);
            sum += w;
            if (w > 0 && rng.next() * sum < w) {
                lamp = &l;
                lampIdx = li;
                selected = w;
            }
        }
    }
    if (lamp)
        result += illuminate(scene, *lamp, p, v, surface, ior, rng, lampIdx) * (sum / selected);
    return result;
}

vec3 sampleEnvDirect(const Scene &scene, vec3 p, vec3 v, const Surface *surface, float ior,
                     bool useMis, Sampler &rng) {
    if (scene.v2.enabled && !scene.v2.portals.empty() && surface) {
        const auto &pt = scene.v2.portals[size_t(rng.next() * scene.v2.portals.size()) % scene.v2.portals.size()];
        vec3 target = pt.p + pt.u * rng.next() + pt.v * rng.next();
        vec3 to = target - p;
        float dist2 = dot(to, to);
        if (dist2 > 1e-6f) {
            float dist = sqrt(dist2);
            vec3 d = to / dist;
            float cosL = abs(dot(pt.n, -d));
            float nl = dot(surface->n, d);
            if (nl > 0.f && dot(surface->ng, d) > 0.f && cosL > 1e-4f) {
                float pPdf = dist2 / (max(1e-6f, pt.area) * cosL * float(scene.v2.portals.size()));
                vec3 vis = visibility(scene, p, d, 1e6f);
                if (vis.x > 0.f) {
                    vec3 rad = scene.environment(d);
                    float wMis = useMis ? misWeight(pPdf, bsdfPdf(scene.brdfLut, *surface, ior, v, d)) : 1.f;
                    vec3 f = response(scene.brdfLut, *surface, ior, v, d, nl, true);
                    return vis * rad * f * (nl * wMis / pPdf);
                }
            }
        }
    }
    if (!scene.envSampler.valid())
        return vec3(0);
    vec3 d, radiance;
    float envPdf = 0.f;
    if (!scene.envSampler.sample(scene.panorama, scene.sky.strength, rng, d, envPdf, radiance))
        return vec3(0);
    if (surface) {
        float nl = dot(surface->n, d);
        if (nl <= 0.f || dot(surface->ng, d) <= 0.f)
            return vec3(0);
        vec3 vis = visibility(scene, p, d, 1e6f);
        if (vis.x <= 0.f)
            return vec3(0);
        float wMis = useMis ? misWeight(envPdf, bsdfPdf(scene.brdfLut, *surface, ior, v, d)) : 1.f;
        vec3 f = response(scene.brdfLut, *surface, ior, v, d, nl, true);
        return vis * radiance * f * (nl * wMis / envPdf);
    }
    vec3 vis = visibility(scene, p, d, 1e6f, 0.f);
    if (vis.x <= 0.f)
        return vec3(0);
    float ph = phaseHG(dot(-v, d), scene.sky.anisotropy);
    float wMis = useMis ? misWeight(envPdf, ph) : 1.f;
    return vis * radiance * (ph * wMis / envPdf);
}

vec3 sampleEmissiveDirect(const Scene &scene, vec3 p, vec3 v, const Surface *surface, float ior,
                          bool useMis, Sampler &rng) {
    const auto &em = scene.emissive;
    if (!em.valid())
        return vec3(0);
    double pick = double(rng.next()) * em.totalWeight;
    auto it = std::upper_bound(em.cdf.begin(), em.cdf.end(), pick);
    size_t idx = size_t(clamp(int(it - em.cdf.begin()) - 1, 0, int(em.tris.size()) - 1));
    const auto &tri = em.tris[idx];
    if (tri.area <= 0.f)
        return vec3(0);
    const Mesh &m = scene.meshes[tri.geom];
    const auto &mpr = scene.protos[m.protoId];
    auto f = mpr.faces[tri.prim];
    if (m.detSign < 0.f) std::swap(f.y, f.z);
    float u = sqrt(rng.next()), wv = rng.next();
    vec3 goal = vec3(m.world * vec4(
        (1.f - u) * mpr.vertices[f.x] + u * ((1.f - wv) * mpr.vertices[f.y] + wv * mpr.vertices[f.z]), 1.f));
    vec3 to = goal - p;
    float dist = length(to);
    if (dist <= 2.f * EPS)
        return vec3(0);
    vec3 d = to / dist;
    float cosEmit = abs(dot(tri.ng, -d));
    if (cosEmit <= 1e-6f)
        return vec3(0);
    double triWeight = double(tri.area) * double(max(0.f, luminance(tri.emission)));
    if (triWeight <= 0.0)
        return vec3(0);
    float ePdf = float((triWeight / em.totalWeight) * (double(dist) * double(dist)) /
                       (double(tri.area) * double(cosEmit)));
    if (ePdf <= 0.f)
        return vec3(0);
    if (surface) {
        float nl = dot(surface->n, d);
        if (nl <= 0.f || dot(surface->ng, d) <= 0.f)
            return vec3(0);
        vec3 vis = visibility(scene, p, d, dist - EPS);
        if (vis.x <= 0.f)
            return vec3(0);
        float wMis = useMis ? misWeight(ePdf, bsdfPdf(scene.brdfLut, *surface, ior, v, d)) : 1.f;
        vec3 brdf = response(scene.brdfLut, *surface, ior, v, d, nl, true);
        return vis * tri.emission * brdf * (nl * wMis / ePdf);
    }
    vec3 vis = visibility(scene, p, d, dist - EPS, 0.f);
    if (vis.x <= 0.f)
        return vec3(0);
    float ph = phaseHG(dot(-v, d), scene.sky.anisotropy);
    float wMis = useMis ? misWeight(ePdf, ph) : 1.f;
    return vis * tri.emission * (ph * wMis / ePdf);
}

struct Passes {
    vec3 raw{}, direct{}, indirect{}, diffuse{}, specular{}, transmission{}, emission{}, volume{}, sky{};
    vec3 position{}, normal{}, albedo{};
    float depth{}, geometry{}, face{}, variance{};
};
static_assert(sizeof(Passes) == 40 * sizeof(float));

vec3 trace(const Scene &scene, const Caustics &map, vec3 p, vec3 d, Sampler &rng, vec3 &albedo,
           vec3 &normal, Passes *passes = nullptr, float *hitAlpha = nullptr,
           uint32_t *outObjId = nullptr, float *outDepth = nullptr, vec3 *outPos = nullptr,
           float *outShadow = nullptr) {
    vec3 L(0), weight(1);
    bool guide = true;
    bool lastSpecular = true;
    bool isIndirect = false;
    float prevBsdfPdf = 0.f;
    int diffuse = 0, glossCount = 0, transCount = 0;
    Media media;
    int scattering = 0;
    bool transmitted = false, inFog = false, glossy = false;
    float rayTime = rng.next();
    auto addRadiance = [&](vec3 c, vec3 *source = nullptr) {
        if (!isFiniteVec(c))
            return;
        c = max(c, vec3(0.f));
        if (isIndirect) c = min(c, vec3(10.f));
        L += c;
        if (passes) {
            (isIndirect ? passes->indirect : passes->direct) += c;
            if (source) *source += c;
            if (transmitted) passes->transmission += c;
            if (inFog) passes->volume += c;
            if (isIndirect && !inFog)
                (glossy ? passes->specular : passes->diffuse) += c;
        }
    };
    for (int depth = 0; depth < MAX_DEPTH; depth++) {
        uint32_t rayBit = (depth == 0) ? 1u : (transmitted ? 8u : (glossy ? 4u : 2u));
        RTCRayHit r{};
        vec3 curOrigin = p;
        float farDist = 1e6f;
        for (int skip = 0; skip < 8; ++skip) {
            r = RTCRayHit{};
            r.ray = ray(curOrigin, d, farDist, 1);
            r.ray.time = rayTime;
            r.hit.geomID = RTC_INVALID_GEOMETRY_ID;
            intersect(scene, r);
            if (scene.v2.enabled && r.hit.geomID < scene.meshes.size() &&
                (scene.v2.visMask(r.hit.geomID) & rayBit) == 0u) {
                curOrigin += d * (r.ray.tfar + EPS);
                farDist -= (r.ray.tfar + EPS);
                continue;
            }
            break;
        }
        float marchMax = r.ray.tfar;
        // Heterogeneous OpenVDB volume ray-marching (14.23, 14.24)
        if (scene.v2.enabled && !scene.v2.volumes.empty() && !media.current()) {
            for (const auto &vb : scene.v2.volumes) {
                float t0 = 0.f, t1 = 0.f;
                if (!vb.intersect(curOrigin, d, marchMax, t0, t1)) continue;
                const int steps = 24;
                float dt = (t1 - t0) / float(steps);
                float tr = 1.f;
                for (int si = 0; si < steps; ++si) {
                    float tMid = t0 + (float(si) + rng.next()) * dt;
                    vec3 sp = curOrigin + d * tMid;
                    float light = 0.f;
                    float dens = vb.sampleDensity(sp, &light);
                    float ext = dens * vb.sigmaT;
                    if (light > 0.f)
                        addRadiance(weight * tr * vb.emitted(light, ext, dt), passes ? &passes->emission : nullptr);
                    if (dens <= 1e-5f) continue;
                    float stepTr = exp(-ext * dt);
                    if (vb.albedo > 0.f) {
                        vec3 scatterL = direct(scene, sp, -d, nullptr, 1.f, rng);
                        addRadiance(weight * tr * (1.f - stepTr) * vb.albedo * scatterL);
                    }
                    tr *= stepTr;
                    if (tr < 0.01f) { tr = 0.f; break; }
                }
                weight *= tr;
                if (guide && tr < 0.85f) {
                    albedo += vec3(0.5f * (1.f - tr));
                    if (outDepth) *outDepth = t0;
                    if (outPos) *outPos = curOrigin + d * t0;
                    guide = false;
                }
            }
        }
        if (auto inside = media.current()) {
            weight *= exp(-inside->absorption * r.ray.tfar);
        } else {
            // Analog free-flight sampling accounts for extinction. A miss
            // reaches the surface without a second transmittance factor.
            float near;
            float length = scene.sky.segment(p, d, r.ray.tfar, near);
            if (length > 0) {
                float flight = -log(1.f - rng.next()) / scene.sky.density;
                if (flight < length) {
                    bool traceNext = !(scene.renderCfg.volumeBounces >= 0 &&
                                       scattering >= scene.renderCfg.volumeBounces) &&
                                     depth + 1 < MAX_DEPTH;
                    p += d * (near + flight);
                    inFog = true;
                    weight *= scene.sky.color;
                    addRadiance(weight * gather(map, scene.brdfLut, VOLUME, p, -d, nullptr, 1.f,
                                                scene.sky.anisotropy, rng));
                    addRadiance(weight * direct(scene, p, -d, nullptr, 1.f, rng));
                    addRadiance(
                        weight * sampleEnvDirect(scene, p, -d, nullptr, 1.f, traceNext, rng));
                    addRadiance(
                        weight * sampleEmissiveDirect(scene, p, -d, nullptr, 1.f, traceNext, rng));
                    if (guide) {
                        // A stochastic volume hit has no sharp surface feature.
                        albedo += vec3(.2f);
                        guide = false;
                    }
                    if (!traceNext)
                        break;
                    if (++scattering > 3) {
                        float survive = clamp(max(weight.x, max(weight.y, weight.z)), .05f, .95f);
                        if (rng.next() >= survive)
                            break;
                        weight /= survive;
                    }
                    vec3 nextD = phaseDirection(d, scene.sky.anisotropy, rng);
                    prevBsdfPdf = phaseHG(dot(d, nextD), scene.sky.anisotropy);
                    lastSpecular = false;
                    isIndirect = true;
                    d = nextD;
                    continue;
                }
            }
        }
        if (r.hit.geomID == RTC_INVALID_GEOMETRY_ID) {
            float wMis = (lastSpecular || !scene.envSampler.valid())
                             ? 1.f
                             : misWeight(prevBsdfPdf, scene.envSampler.pdf(d));
            addRadiance(weight * scene.environment(d) * wMis, passes ? &passes->sky : nullptr);
            if (guide)
                albedo += vec3(.2f);
            break;
        }
        if (depth == 0 && hitAlpha)
            *hitAlpha += 1.f;
        // Native Embree hair/curve hit without triangle tessellation (14.25)
        if (scene.v2.enabled && r.hit.geomID == scene.v2.curveGeomID) {
            const auto &cs = scene.v2.curves[min(size_t(r.hit.primID), scene.v2.curves.size() - 1)];
            p = curOrigin + d * r.ray.tfar;
            vec3 cn = unit({r.hit.Ng_x, r.hit.Ng_y, r.hit.Ng_z}, -d);
            if (dot(cn, -d) < 0.f) cn = -cn;
            if (depth == 0) {
                if (outObjId) *outObjId = 0xC0000000u ^ uint32_t(r.hit.primID);
                if (outDepth) *outDepth = r.ray.tfar;
                if (outPos) *outPos = p;
            }
            if (guide) {
                albedo += cs.color;
                normal += cn;
                guide = false;
            }
            vec3 lit = cs.color * (scene.environment(cn) * 0.35f + vec3(0.1f));
            if (cs.roughness > 0) {
                vec3 origin = p + cn * EPS;
                lit = cs.color * scene.environment(cn) * .35f;
                for (unsigned i = 0; i < scene.lights.size(); ++i)
                    lit += illuminate(scene, scene.lights[i], origin, -d, nullptr, 1.f, rng, i, &cs);
            }
            addRadiance(weight * lit);
            break;
        }
        auto &m = scene.meshes[r.hit.geomID];
        if (scene.v2.enabled && scene.v2.profile && r.hit.geomID < scene.v2.objHits.size()) {
            scene.v2.objHits[r.hit.geomID].fetch_add(1, std::memory_order_relaxed);
            if (depth > 0) scene.v2.objBounces[r.hit.geomID].fetch_add(1, std::memory_order_relaxed);
        }
        Surface s(m, r.hit, -d);
        p = curOrigin + d * r.ray.tfar;
        if (depth == 0) {
            if (outObjId) *outObjId = m.logicalId;
            if (outDepth) *outDepth = r.ray.tfar;
            if (outPos) *outPos = p;
        }
        // Wind waves finer than the triangles of the water surface.
        if (m.ripple > 0) {
            vec2 q(p);
            vec2 slope = vec2(0);
            for (int j = 0; j < 7; j++) {
                vec2 k = vec2(13 + 9 * j, 56 + 15 * j);
                slope += normalize(k) * cos(dot(k, q) + sin(q.x * 24.f)) / (1.f + .4f * j);
                q.x = -q.x;
            }
            s.n = unit(s.n + vec3(slope * m.ripple, 0));
        }
        float surfaceIor = selectLayer(m, s, -d, rng);
        if (max(m.emission.x, max(m.emission.y, m.emission.z)) > 0.f) {
            float wMis = (lastSpecular || m.cutoff >= 0.f || !scene.emissive.valid())
                             ? 1.f
                             : misWeight(prevBsdfPdf,
                                         scene.emissive.pdf(r.hit.geomID, r.hit.primID, r.ray.tfar,
                                                            abs(dot(s.ng, -d))));
            addRadiance(weight * m.emission * wMis, passes ? &passes->emission : nullptr);
        }
        if (s.transmission >= 1 || (s.transmission > 0 && rng.next() < s.transmission)) {
            if (scene.v2.enabled) {
                auto mb = scene.v2.matBounces.find(r.hit.geomID);
                if (mb != scene.v2.matBounces.end() && transCount >= mb->second.maxTrans)
                    break;
            }
            if (!scatterGlass(m, s, media, rng, p, d, weight))
                break;
            transCount++;
            transmitted |= dot(s.ng, d) < 0;
            lastSpecular = true;
            // Keep the guide behind transmitted panes. Reflected geometry
            // otherwise produces sparse, unrelated normals in smooth glazing.
            if (guide && dot(s.ng, d) > 0) {
                albedo += vec3(.1f);
                normal += s.n;
                guide = false;
            }
            continue;
        }
        if (guide) {
            albedo += s.color;
            normal += s.n;
            guide = false;
        }
        // Diffuse random walk inside a closed shell. Exit at the actual boundary.
        if (s.entering && s.layers.subsurface && rng.next()<s.layers.subsurface*(1-s.metal)) {
            vec3 q=p-s.ng*EPS, dir=rng.cosine(-s.ng);
            bool escaped=false;
            for (int step=0;step<48;++step) {
                float distance=-max(m.layers.radius,2*EPS)*log(max(1.e-7f,1.f-rng.next()));
                RTCRayHit walk{};
                walk.ray=ray(q,dir,distance,1,1.e-6f);
                walk.hit.geomID=RTC_INVALID_GEOMETRY_ID;
                intersect(scene, walk);
                if (walk.hit.geomID!=RTC_INVALID_GEOMETRY_ID) {
                    if (walk.hit.geomID!=r.hit.geomID) break;
                    p=q+dir*walk.ray.tfar;
                    s=Surface(m,walk.hit,dir);
                    d=-s.n;
                    escaped=true;
                    break;
                }
                q+=dir*distance;
                weight*=sqrt(s.color);
                dir=phaseDirection(dir,0,rng);
            }
            if (!escaped) break;
        }
        vec3 v = -d;
        bool traceNext = diffuse < 4 && depth + 1 < MAX_DEPTH;
        auto illuminateSurface = [&](Sampler &sequence) {
            vec3 q = p + s.ng * EPS;
            vec3 sum = gather(map, scene.brdfLut, r.hit.geomID, p, v, &s, surfaceIor, 0, sequence);
            vec3 lighting = direct(scene, q, v, &s, surfaceIor, sequence, r.hit.geomID);
            if (!isIndirect && scene.lights.size() > 1)
                lighting = .5f * (lighting + direct(scene, q, v, &s, surfaceIor, sequence, r.hit.geomID));
            sum += lighting;
            sum += sampleEnvDirect(scene, q, v, &s, surfaceIor, traceNext, sequence);
            sum += sampleEmissiveDirect(scene, q, v, &s, surfaceIor, traceNext, sequence);
            return weight * sum;
        };
        if (scene.v2.enabled && outShadow && depth == 0 && scene.v2.isShadowCatcher(r.hit.geomID)) {
            vec3 q = p + s.ng * EPS;
            float shSum = 0.f;
            int shCount = 0;
            for (unsigned li = 0; li < unsigned(scene.lights.size()); ++li) {
                const auto &l = scene.lights[li];
                vec3 ld = (l.area == 2.f) ? -unit(dot(l.look - l.pos, l.look - l.pos) < 1e-8f ? -l.pos : (l.look - l.pos))
                                          : unit(l.pos - q);
                float ldist = (l.area == 2.f) ? 1e6f : length(l.pos - q);
                shSum += visibility(scene, q, ld, ldist, EPS, li).x;
                shCount++;
            }
            *outShadow += (shCount > 0) ? (1.f - shSum / float(shCount)) : 0.f;
        }
        Sampler replay = rng;
        vec3 lit = illuminateSurface(rng);
        addRadiance(lit);
        if (passes && !isIndirect) {
            diffuseOnly = true;
            vec3 base = illuminateSurface(replay);
            diffuseOnly = false;
            passes->diffuse += base;
            passes->specular += max(lit - base, vec3(0));
        }
        p += s.ng * EPS;
        if (!traceNext)
            break;
        if (scene.v2.enabled) {
            auto mb = scene.v2.matBounces.find(r.hit.geomID);
            if (mb != scene.v2.matBounces.end()) {
                if (diffuse >= mb->second.maxDiff || glossCount >= mb->second.maxGloss || transCount >= mb->second.maxTrans)
                    break;
            }
        }
        float nv = max(.001f, dot(s.n, v));
        float r0 = (surfaceIor - 1.f) / (surfaceIor + 1.f);
        vec2 lut = scene.brdfLut.sample(nv, s.rough);
        float fCoat = clamp(r0 * r0 * lut.x + lut.y, 0.f, .999f);
        float pSpec = s.metal >= .999f ? 1.f : clamp(mix(fCoat, 1.f, s.metal), .05f, .95f);
        vec3 incomingWeight=weight;
        if (rng.next() < pSpec) {
            if (!isIndirect) glossy = true;
            glossCount++;
            float a = s.rough * s.rough;
            bool coat=s.layers.coat && rng.next()<.5f*s.layers.coat;
            vec3 h=glassNormal(s.n,v,coat ? max(.044722f,s.layers.coatRoughness) : s.rough,
                               rng,coat ? 1.f : aspectRatio(s));
            d = reflect(-v, h);
            float nl = dot(s.n, d);
            float vh = max(0.f, dot(v, h));
            if (nl <= 0.f || vh <= 0.f || dot(d, s.ng) <= 0.f)
                break;
            float fDiel = dielectric(vh, 1.f / surfaceIor);
            vec3 msMetal = vec3(1.f) + s.color * (1.f / max(lut.x + lut.y, .05f) - 1.f);
            vec3 fMetal = fresnel(s.color, vh) * msMetal;
            vec3 fSpec = mix(vec3(fDiel), fMetal, s.metal);
            float lamV = lambdaGGX(nv, a);
            float gRatio = (1.f + lamV) / (1.f + lamV + lambdaGGX(nl, a));
            weight *= fSpec * (gRatio / pSpec);
        } else {
            d = rng.cosine(s.n);
            if (dot(d, s.ng) < 0.f)
                break;
            weight *= (1.f - s.metal) * (1.f - fCoat) * s.color / (1.f - pSpec);
            diffuse++;
        }
        prevBsdfPdf = bsdfPdf(scene.brdfLut, s, surfaceIor, v, d);
        if (s.layers.layered())
            weight=incomingWeight*response(scene.brdfLut,s,surfaceIor,v,d,dot(s.n,d))*
                   (dot(s.n,d)/max(1e-12f,prevBsdfPdf));
        lastSpecular = false;
        isIndirect = true;
        if (depth >= 3) {
            float survive = clamp(max(weight.x, max(weight.y, weight.z)), .05f, .95f);
            if (rng.next() >= survive)
                break;
            weight /= survive;
        }
    }
    return L;
}

void denoise(vector<vec3> &color, vector<vec3> &albedo, vector<vec3> &normal, int w, int h) {
    auto device = oidn::newDevice(oidn::DeviceType::CPU);
    device.commit();
    auto filter = device.newFilter("RT");
    filter.setImage("color", color.data(), oidn::Format::Float3, w, h);
    filter.setImage("albedo", albedo.data(), oidn::Format::Float3, w, h);
    filter.setImage("normal", normal.data(), oidn::Format::Float3, w, h);
    filter.setImage("output", color.data(), oidn::Format::Float3, w, h);
    filter.set("hdr", true);
    filter.commit();
    filter.execute();
    const char *error = nullptr;
    if (device.getError(error) != oidn::Error::None)
        throw std::runtime_error(error);
}

vec3 agxLook(vec3 rgb, float contrast, float saturation) {
    if (abs(contrast - 1.f) < 1e-5f && abs(saturation - 1.f) < 1e-5f)
        return rgb;
    vec3 agxIn = mulRows({0.5448148f, 0.3737874f, 0.0813978f},
                         {0.1404169f, 0.7541375f, 0.1054454f},
                         {0.0888104f, 0.1788718f, 0.7323178f}, rgb);
    vec3 logv = (log2(max(agxIn, vec3(1e-10f))) + 12.47393f) / 25.0f;
    logv = (logv - 0.4f) * contrast + 0.4f;
    if (abs(saturation - 1.f) > 1e-5f) {
        float luma = luminance(logv);
        logv = mix(vec3(luma), logv, saturation);
    }
    vec3 lin = exp2(logv * 25.0f - 12.47393f);
    return max(mulRows({2.1144733f, -1.0273785f, -0.0870950f},
                       {-0.3705042f, 1.5529262f, -0.1824218f},
                       {-0.1659314f, -0.2547156f, 1.4206469f}, lin),
               vec3(0.f));
}

float agxSigmoid(float x) {
    constexpr float xp = 10.f / 16.5f;
    constexpr float slope = 2.4f;
    constexpr float toe = 1.5f;
    constexpr float shoulder = 1.5f;
    static const float yp = pow(0.18f, 1.f / 2.4f);
    static const float scLo =
        (slope * xp) / pow(pow((slope * xp) / yp, toe) - 1.f, 1.f / toe);
    static const float scHi =
        (slope * (1.f - xp)) /
        pow(pow((slope * (1.f - xp)) / (1.f - yp), shoulder) - 1.f, 1.f / shoulder);
    if (x < xp) {
        float t = slope * max(xp - x, 0.f) / scLo;
        return yp - scLo * (t / pow(1.f + pow(t, toe), 1.f / toe));
    }
    float t = slope * max(x - xp, 0.f) / scHi;
    return yp + scHi * (t / pow(1.f + pow(t, shoulder), 1.f / shoulder));
}

// Analytical fit to Blender 5.3 AgX_Base_sRGB.cube (MAE 0.91/255, neutral error 1e-6).
vec3 agxBase(vec3 rgb) {
    vec3 inset = mulRows({0.5950638f, 0.3167112f, 0.0882250f},
                         {0.1194990f, 0.7662847f, 0.1142163f},
                         {0.0916019f, 0.1832822f, 0.7251158f}, rgb);
    vec3 x = clamp((log2(max(inset, vec3(1e-10f))) + 12.47393f) / 16.5f, vec3(0.f), vec3(1.f));
    vec3 y(agxSigmoid(x.x), agxSigmoid(x.y), agxSigmoid(x.z));
    vec3 lin = clamp(mulRows({1.7329029f, -0.5951284f, -0.1377745f},
                             {-0.2091671f, 1.2510052f, -0.0418381f},
                             {-0.1727607f, -0.2562102f, 1.4289709f}, pow(max(y, vec3(0.f)), vec3(2.4f))),
                     vec3(0.f), vec3(1.f));
    return linearToSrgb(lin);
}

vec3 film(vec3 x, const RenderCfg &cfg) {
    x = max(x, vec3(0));
    unsigned tm = cfg.tonemap & 0xFFu;
    if (tm == 1)
        return agxBase(agxLook(x, cfg.lookContrast, cfg.lookSaturation));
    if (tm == 2)
        return agxBase(x);
    if (tm == 3)
        return linearToSrgb(clamp(x, vec3(0.f), vec3(1.f)));
    vec3 c = x * (2.51f * x + .03f) / (x * (2.43f * x + .59f) + .14f);
    return pow(clamp(c, 0.f, 1.f), vec3(1.f / 2.2f));
}

// Inverse CDF for the symmetric Blackman-Harris reconstruction filter.
// Sampling the filter keeps material guides and radiance on the same footprint.
struct PixelFilter {
    static constexpr int bins = 1024;
    std::array<float, bins + 1> offset{};
    PixelFilter() {
        std::array<double, bins + 1> cdf{};
        for (int i = 0; i < bins; ++i) {
            double x = 2 * pi<double>() * (i + .5) / bins;
            cdf[i + 1] = cdf[i] + .35875 - .48829 * cos(x) + .14128 * cos(2 * x) -
                         .01168 * cos(3 * x);
        }
        int j = 0;
        for (int i = 0; i <= bins; ++i) {
            double goal = cdf.back() * (double(i) / bins);
            while (j < bins - 1 && cdf[j + 1] < goal)
                ++j;
            double f = (goal - cdf[j]) / (cdf[j + 1] - cdf[j]);
            offset[i] = float(.5 + 3. * ((j + f) / bins - .5));
        }
    }
    float sample(float u) const {
        float x = u * bins;
        int i = min(int(x), bins - 1);
        return mix(offset[i], offset[i + 1], x - i);
    }
};

// A worker reads the scene once. Camera/light headers are small. Geometry
// and material edits use primitive indices from the original packed GLB.
bool updateScene(Scene &scene, bool &moved, bool &changed, bool &lightingChanged) {
#ifdef AGENT3D_VULKAN
    for (auto &mesh : scene.meshes) mesh.transformed = false;
#endif
    scene.camera = get<Camera>();
    scene.renderCfg = get<RenderCfg>();
    Sky previousSky = scene.sky;
    scene.sky = get<Sky>();
    auto lights = block<Light>(get<unsigned>());
    bool dirty = std::memcmp(&previousSky, &scene.sky, sizeof(Sky)) || lights.size() != scene.lights.size() ||
                 (!lights.empty() && std::memcmp(lights.data(), scene.lights.data(),
                                                 lights.size() * sizeof(Light)));
    lightingChanged = dirty;
    scene.lights = std::move(lights);
    bool emitters = false;
    for (unsigned n = get<unsigned>(); n; --n) {
        unsigned id = get<unsigned>(), flags = get<unsigned>();
        auto &m = scene.meshes.at(id);
        if (flags & 1) {
            mat4 delta = get<mat4>();
            m.world = delta * m.world;
            float det = determinant(mat3(m.world));
            m.detSign = det < 0.f ? -1.f : 1.f;
            m.normalMat = std::abs(det) > 1e-12f ? transpose(inverse(mat3(m.world))) : mat3(1.f);
#ifdef AGENT3D_VULKAN
            m.toPrevious = inverse(delta);
            m.transformed = true;
#else
            auto geom = scene.instanceGeometry(id);
            scene.setTransform(geom, id);
            rtcCommitGeometry(geom);
#endif
            moved = true;
            emitters |= any(greaterThan(m.emission, vec3(0)));
        }
        if (flags & 2) {
            changed = true;
            dirty |= m.transmission > 0 || m.viewExponent || m.cutoff >= 0;
            m.tint = get<vec4>();
            m.rough = get<float>();
            m.metal = get<float>();
            m.ior = get<float>();
            m.transmission = get<float>();
            auto emission = get<vec3>();
            emitters |= emission != m.emission;
            m.emission = emission;
            m.layers = get<Layers>();
            scene.hasGlass |= m.transmission > 0 || m.viewExponent;
            dirty |= m.transmission > 0;
        }
        if (flags & 4) {
            unsigned newProtoId = get<unsigned>();
            unsigned newHidden = get<unsigned>();
            if (newProtoId < scene.protos.size() && newProtoId != m.protoId) {
                m.protoId = newProtoId;
                moved = true;
                changed = true;
#ifndef AGENT3D_VULKAN
                auto geom = scene.instanceGeometry(id);
                scene.bindPrototype(geom, m);
                rtcCommitGeometry(geom);
#endif
            }
            bool wantHidden = newHidden != 0;
            if (wantHidden != m.hidden) {
                m.hidden = wantHidden;
                moved = true;
                changed = true;
#ifndef AGENT3D_VULKAN
                auto geom = scene.instanceGeometry(id);
                if (m.hidden) rtcDisableGeometry(geom);
                else rtcEnableGeometry(geom);
                rtcCommitGeometry(geom);
#endif
            }
        }
        if (flags & 8) {
            mat4 newWorld = get<mat4>();
            mat4 prevWorld = m.world;
            m.world = newWorld;
            float det = determinant(mat3(m.world));
            m.detSign = det < 0.f ? -1.f : 1.f;
            m.normalMat = std::abs(det) > 1e-12f ? transpose(inverse(mat3(m.world))) : mat3(1.f);
#ifdef AGENT3D_VULKAN
            m.toPrevious = prevWorld * inverse(newWorld);
            m.transformed = true;
#else
            auto geom = scene.instanceGeometry(id);
            scene.setTransform(geom, id);
            rtcCommitGeometry(geom);
#endif
            moved = true;
            emitters |= any(greaterThan(m.emission, vec3(0)));
        }
    }
#ifndef AGENT3D_VULKAN
    if (moved) scene.commitInstances(false);
#endif
    if (emitters) {
        lightingChanged = true;
        scene.emissive = {};
        scene.emissive.build(scene.meshes, scene.protos);
    }
    return dirty || moved;
}

void surfacePass(const Scene &scene, vec3 d, Passes &out) {
    RTCRayHit hit{};
    hit.ray = ray(scene.camera.eye, d, 1e6f, 1);
    hit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    intersect(scene, hit);
    if (hit.hit.geomID >= scene.meshes.size()) return;
    Surface s(scene.meshes[hit.hit.geomID], hit.hit, -d);
    out.geometry = float(hit.hit.geomID + 1);
    out.face = float(hit.hit.primID + 1);
    out.depth = hit.ray.tfar;
    out.position = scene.camera.eye + d * out.depth;
    out.normal = s.n;
    out.albedo = s.color;
}

#ifdef AGENT3D_VULKAN
#include "wavefront.hpp"
#endif

int main(int argc, char **argv) try {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
#ifdef AGENT3D_OCIO
    ocio::ConstCPUProcessorRcPtr display;
    if (argc == 6) {
        auto cfg = ocio::Config::CreateFromFile(argv[4]);
        auto group = ocio::GroupTransform::Create();
        auto look = ocio::LookTransform::Create();
        look->setSrc("scene_linear");
        look->setDst("scene_linear");
        look->setLooks(argv[5]);
        group->appendTransform(look);
        auto view = ocio::DisplayViewTransform::Create();
        view->setSrc("scene_linear");
        view->setDisplay("sRGB");
        view->setView("AgX");
        view->setLooksBypass(true);
        group->appendTransform(view);
        display = cfg->getProcessor(group)->getDefaultCPUProcessor();
    } else
#endif
    if (argc != 4)
        return 1;
    std::ios::sync_with_stdio(false);
    int w = std::stoi(argv[1]), h = std::stoi(argv[2]), spp = std::stoi(argv[3]);
    bool worker = !w && !h && !spp;
    Scene scene;
#ifdef AGENT3D_VULKAN
    std::unique_ptr<RayDevice> gpu;
#else
    std::unique_ptr<Caustics> cache;
#endif
    int previousSpp = 0;
    do {
        int width = w, height = h, left = 0, top = 0;
        bool lightingChanged = false, diagnostics = false, dirty = false, moved = false, changed = false;
        if (worker) {
            if (std::cin.peek() == EOF) break;
            width = get<int>(); height = get<int>(); spp = get<int>();
            left = get<int>(); top = get<int>(); w = get<int>(); h = get<int>();
            diagnostics = get<unsigned>() != 0;
            dirty = updateScene(scene, moved, changed, lightingChanged);
        }
        if (w <= 0 || h <= 0 || spp <= 0 || width < w || height < h)
            throw std::runtime_error("Invalid render dimensions or spp");
        if (!worker && scene.v2.tileSet) {
            left = clamp(scene.v2.tileX0, 0, width - 1);
            top = clamp(scene.v2.tileY0, 0, height - 1);
            int x1 = clamp(scene.v2.tileX1, left + 1, width);
            int y1 = clamp(scene.v2.tileY1, top + 1, height);
            w = x1 - left;
            h = y1 - top;
        }
#ifndef AGENT3D_VULKAN
        if (dirty || previousSpp != spp)
            cache = std::make_unique<Caustics>(scene, spp);
        const auto &map = *cache;
#else
        if (!gpu) {
            gpu = std::make_unique<RayDevice>(scene, (std::string(argv[0])+".spv").c_str());
        } else if (moved) gpu->refit(scene);
#endif

        const auto &cam = scene.camera;
        vec3 front = unit(cam.target - cam.eye), right = unit(cross(front, vec3(0, 0, 1)), vec3(1, 0, 0));
        vec3 up = cross(right, front);
        bool ortho = (scene.renderCfg.tonemap & (1u << 8)) != 0;
        bool transparent = (scene.renderCfg.tonemap & (1u << 9)) != 0;
        float distCam = max(1e-4f, length(cam.target - cam.eye));
        float scale = 2 * tan(radians(cam.fov) * .5f) / height;
        float orthoScale = scale * distCam;
        float focus = cam.focus > 0 ? cam.focus : distCam;
        size_t count = size_t(w) * size_t(h);
        vector<Passes> passes(diagnostics ? count : 0);
        size_t hostCount = count;
#ifdef AGENT3D_VULKAN
        if (gpu->post.resident) hostCount = 0;
#endif
        vector<vec3> color(hostCount), albedo(hostCount), normal(hostCount);
        vector<float> alpha(transparent ? hostCount : 0, 0.f);
        int baseSpp = 0;
        const bool wantV2Buf = scene.v2.enabled &&
            (!scene.v2.cryptomatteOut.empty() || !scene.v2.aovOut.empty() ||
             !scene.v2.deepOut.empty() || !scene.v2.shadowCatcherOut.empty());
        vector<int> pxSamples(hostCount, spp);
        vector<uint32_t> cryptoIds(wantV2Buf ? hostCount * 3 : 0, 0u);
        vector<float> cryptoCov(wantV2Buf ? hostCount * 3 : 0, 0.f);
        vector<float> aovDepth(wantV2Buf ? hostCount : 0, 0.f);
        vector<vec3> aovPos(wantV2Buf ? hostCount : 0, vec3(0));
        vector<uint32_t> aovObjId(wantV2Buf ? hostCount : 0, 0u);
        vector<float> shadowCatcher(wantV2Buf ? hostCount : 0, 0.f);
#ifndef AGENT3D_VULKAN
        if (scene.v2.enabled && !scene.v2.checkpointIn.empty()) {
            std::ifstream cf(scene.v2.checkpointIn, std::ios::binary);
            if (cf) {
                char magic[4] = {};
                int cw = 0, ch = 0, cspp = 0;
                cf.read(magic, 4);
                cf.read(reinterpret_cast<char *>(&cw), 4);
                cf.read(reinterpret_cast<char *>(&ch), 4);
                cf.read(reinterpret_cast<char *>(&cspp), 4);
                if (std::memcmp(magic, "A3DC", 4) == 0 && cw == w && ch == h && cspp > 0) {
                    cf.read(reinterpret_cast<char *>(color.data()), std::streamsize(count * sizeof(vec3)));
                    cf.read(reinterpret_cast<char *>(albedo.data()), std::streamsize(count * sizeof(vec3)));
                    cf.read(reinterpret_cast<char *>(normal.data()), std::streamsize(count * sizeof(vec3)));
                    if (transparent)
                        cf.read(reinterpret_cast<char *>(alpha.data()), std::streamsize(count * sizeof(float)));
                    baseSpp = cspp;
                }
            }
        }
#endif
#ifdef AGENT3D_VULKAN
        if (gpu->post.enabled)
            gpu->post.prepareDisplay(
#ifdef AGENT3D_OCIO
                display
#endif
            );
        gpu->post.beginFrame(width, height, left, top, w, h, spp, cam, ortho,
                             lightingChanged || changed, moved);
        gpu->render(scene, width, height, left, top, w, h, spp, front, right, up, scale,
                    orthoScale, focus, dirty || previousSpp != spp, changed, color, albedo, normal, alpha, passes);
#else
        const PixelFilter filter;
        struct Pixel { Sampler rng; vec2 origin, shift; Passes *out; };
        auto prepare = [&](int i) {
            int x = left + i % w, y = top + i / w;
            Sampler rng{(unsigned(y * width + x) + 1771u) ^ (scene.renderCfg.sampleSeed * 0x9e3779b9u)};
            Passes *out = diagnostics ? &passes[i] : nullptr;
            vec2 origin = vec2(x,y) - .5f * vec2(width,height);
            if (out) {
                vec2 center = (origin + .5f) * scale;
                surfacePass(scene, unit(front + right * center.x - up * center.y), *out);
            }
            vec2 shift(rng.next(), rng.next());
            return Pixel{rng, origin, shift, out};
        };
        auto sample = [&](int i, int j, Pixel &pixel, uint32_t *oid = nullptr, float *dp = nullptr, vec3 *wp = nullptr, float *shc = nullptr) {
            auto &[rng, origin, shift, out] = pixel;
                vec2 jitter = fract(shift + vec2(float(j + baseSpp) / float(spp + baseSpp), (j + baseSpp) * .61803399f));
                jitter = vec2(filter.sample(jitter.x), filter.sample(jitter.y));
                float *ha = transparent ? &alpha[i] : nullptr;
                if (ortho) {
                    vec2 boxJitter(rng.next(), rng.next());
                    vec2 xy = (origin + boxJitter) * orthoScale;
                    return trace(scene, map, cam.eye + right * xy.x - up * xy.y, front, rng, albedo[i], normal[i], out, ha, oid, dp, wp, shc);
                }
                vec2 xy = (origin + jitter) * scale;
                vec2 lens = rng.disk() * (cam.aperture * .5f);
                vec3 offset = right * lens.x + up * lens.y;
                vec3 d = unit(front + right * xy.x - up * xy.y - offset / focus);
                return trace(scene, map, cam.eye + offset, d, rng, albedo[i], normal[i], out, ha, oid, dp, wp, shc);
        };
        auto accumulate = [&](int i, Passes *out, vec3 value) {
            color[i] += value;
            if (out) out->variance += luminance(value) * luminance(value);
        };
        auto finish = [&](int i, Passes *out, int usedSpp) {
            float inv = 1.f / float(max(1, usedSpp));
            color[i] *= inv;
            if (out) {
                out->raw = color[i];
                float mean = luminance(out->raw);
                out->variance = usedSpp > 1 ? max(0.f, (out->variance - usedSpp * mean * mean)/(usedSpp - 1)) : 0.f;
                for (vec3 *channel : {&out->direct, &out->indirect, &out->diffuse, &out->specular,
                                      &out->transmission, &out->emission, &out->volume, &out->sky})
                    *channel *= inv;
            }
            albedo[i] *= inv;
            normal[i] *= inv;
        };
        std::atomic<uint64_t> totalSamplesTaken{0};
        const float adaptThr = scene.v2.enabled ? scene.v2.adaptiveThreshold : 0.f;
        const int adaptMin = scene.v2.enabled ? min(spp, scene.v2.adaptiveMinSpp) : spp;
#pragma omp parallel for schedule(dynamic, 32)
        for (int i=0; i<w*h; ++i) {
            auto pixel=prepare(i);
            int used = 0;
            double m1 = 0.0, m2 = 0.0;
            std::array<uint32_t, 8> ids{};
            std::array<uint16_t, 8> cnts{};
            int nIds = 0;
            for(int j=0;j<spp;++j) {
                uint32_t sOid = 0u;
                float sDp = 0.f, sSh = 0.f;
                vec3 sPos(0);
                vec3 val = sample(i, j, pixel,
                                  wantV2Buf ? &sOid : nullptr,
                                  wantV2Buf ? &sDp : nullptr,
                                  wantV2Buf ? &sPos : nullptr,
                                  wantV2Buf ? &sSh : nullptr);
                accumulate(i, pixel.out, val);
                used++;
                if (wantV2Buf) {
                    if (j == 0) {
                        aovObjId[i] = sOid;
                        aovDepth[i] = sDp;
                        aovPos[i] = sPos;
                    }
                    shadowCatcher[i] += sSh;
                    bool found = false;
                    for (int k = 0; k < nIds; ++k) {
                        if (ids[k] == sOid) { cnts[k]++; found = true; break; }
                    }
                    if (!found && nIds < 8) { ids[nIds] = sOid; cnts[nIds] = 1; nIds++; }
                }
                if (adaptThr > 0.f) {
                    double lum = double(luminance(val));
                    double delta = lum - m1;
                    m1 += delta / double(used);
                    double delta2 = lum - m1;
                    m2 += delta * delta2;
                    if (used >= adaptMin && used >= 2) {
                        double var = m2 / double(used - 1);
                        double relErr = sqrt(max(0.0, var) / double(used)) / max(1e-3, m1);
                        if (relErr <= double(adaptThr))
                            break;
                    }
                }
            }
            if (wantV2Buf) {
                // Sort top-3 Cryptomatte IDs by coverage descending
                for (int a = 0; a < nIds; ++a)
                    for (int b = a + 1; b < nIds; ++b)
                        if (cnts[b] > cnts[a]) { std::swap(cnts[a], cnts[b]); std::swap(ids[a], ids[b]); }
                for (int r = 0; r < 3 && r < nIds; ++r) {
                    cryptoIds[i * 3 + r] = ids[r];
                    cryptoCov[i * 3 + r] = float(cnts[r]) / float(max(1, used));
                }
                shadowCatcher[i] /= float(max(1, used));
            }
            pxSamples[i] = used + baseSpp;
            totalSamplesTaken.fetch_add(uint64_t(used), std::memory_order_relaxed);
            finish(i, pixel.out, used + baseSpp);
        }
        if (scene.v2.enabled && !scene.v2.checkpointOut.empty()) {
            std::ofstream cf(scene.v2.checkpointOut, std::ios::binary);
            if (cf) {
                int totSpp = spp + baseSpp;
                vector<vec3> rawCol(count), rawAlb(count), rawNrm(count);
                for (size_t i = 0; i < count; ++i) {
                    float mult = float(pxSamples[i]);
                    rawCol[i] = color[i] * mult;
                    rawAlb[i] = albedo[i] * mult;
                    rawNrm[i] = normal[i] * mult;
                }
                cf.write("A3DC", 4);
                cf.write(reinterpret_cast<const char *>(&w), 4);
                cf.write(reinterpret_cast<const char *>(&h), 4);
                cf.write(reinterpret_cast<const char *>(&totSpp), 4);
                cf.write(reinterpret_cast<const char *>(rawCol.data()), std::streamsize(count * sizeof(vec3)));
                cf.write(reinterpret_cast<const char *>(rawAlb.data()), std::streamsize(count * sizeof(vec3)));
                cf.write(reinterpret_cast<const char *>(rawNrm.data()), std::streamsize(count * sizeof(vec3)));
                if (transparent)
                    cf.write(reinterpret_cast<const char *>(alpha.data()), std::streamsize(count * sizeof(float)));
            }
        }
        if (scene.v2.enabled && adaptThr > 0.f) {
            uint64_t maxTot = uint64_t(count) * uint64_t(spp);
            uint64_t taken = totalSamplesTaken.load();
            double savedPct = maxTot > 0 ? (1.0 - double(taken) / double(maxTot)) * 100.0 : 0.0;
            std::cerr << "AGENT3D_CPU_ADAPTIVE: total_samples=" << taken
                      << " max_samples=" << maxTot
                      << " saved_pct=" << savedPct << "\n";
        }
        if (scene.v2.enabled && scene.v2.profile) {
            for (size_t pi = 0; pi < scene.v2.objHits.size(); ++pi) {
                uint64_t hits = scene.v2.objHits[pi].load();
                uint64_t bnc = scene.v2.objBounces[pi].load();
                if (hits > 0 || bnc > 0)
                    std::cerr << "AGENT3D_PROFILE_OBJ: idx=" << pi << " hits=" << hits << " bounces=" << bnc << "\n";
            }
        }
        if (scene.v2.enabled && !scene.v2.cryptomatteOut.empty()) {
            std::ofstream f(scene.v2.cryptomatteOut, std::ios::binary);
            if (f) {
                f.write("A3CR", 4);
                f.write(reinterpret_cast<const char *>(&w), 4);
                f.write(reinterpret_cast<const char *>(&h), 4);
                int ranks = 3;
                f.write(reinterpret_cast<const char *>(&ranks), 4);
                f.write(reinterpret_cast<const char *>(cryptoIds.data()), std::streamsize(count * 3 * sizeof(uint32_t)));
                f.write(reinterpret_cast<const char *>(cryptoCov.data()), std::streamsize(count * 3 * sizeof(float)));
            }
        }
        if (scene.v2.enabled && !scene.v2.aovOut.empty()) {
            std::ofstream f(scene.v2.aovOut, std::ios::binary);
            if (f) {
                f.write("A3AV", 4);
                f.write(reinterpret_cast<const char *>(&w), 4);
                f.write(reinterpret_cast<const char *>(&h), 4);
                int chans = 11;
                f.write(reinterpret_cast<const char *>(&chans), 4);
                vector<float> buf(count * 11);
                for (size_t i = 0; i < count; ++i) {
                    buf[i * 11 + 0] = aovDepth[i];
                    buf[i * 11 + 1] = aovPos[i].x;
                    buf[i * 11 + 2] = aovPos[i].y;
                    buf[i * 11 + 3] = aovPos[i].z;
                    buf[i * 11 + 4] = normal[i].x;
                    buf[i * 11 + 5] = normal[i].y;
                    buf[i * 11 + 6] = normal[i].z;
                    buf[i * 11 + 7] = albedo[i].x;
                    buf[i * 11 + 8] = albedo[i].y;
                    buf[i * 11 + 9] = albedo[i].z;
                    buf[i * 11 + 10] = float(aovObjId[i]);
                }
                f.write(reinterpret_cast<const char *>(buf.data()), std::streamsize(buf.size() * sizeof(float)));
            }
        }
        if (scene.v2.enabled && !scene.v2.shadowCatcherOut.empty()) {
            std::ofstream f(scene.v2.shadowCatcherOut, std::ios::binary);
            if (f) {
                f.write("A3SC", 4);
                f.write(reinterpret_cast<const char *>(&w), 4);
                f.write(reinterpret_cast<const char *>(&h), 4);
                f.write(reinterpret_cast<const char *>(shadowCatcher.data()), std::streamsize(count * sizeof(float)));
            }
        }
        if (scene.v2.enabled && !scene.v2.deepOut.empty()) {
            std::ofstream f(scene.v2.deepOut, std::ios::binary);
            if (f) {
                f.write("A3DP", 4);
                f.write(reinterpret_cast<const char *>(&w), 4);
                f.write(reinterpret_cast<const char *>(&h), 4);
                for (size_t i = 0; i < count; ++i) {
                    uint16_t ns = (aovDepth[i] > 0.f) ? 1 : 0;
                    f.write(reinterpret_cast<const char *>(&ns), 2);
                    if (ns > 0) {
                        float rec[5] = {aovDepth[i], color[i].x, color[i].y, color[i].z, 1.f};
                        f.write(reinterpret_cast<const char *>(rec), sizeof(rec));
                    }
                }
            }
        }
#endif
        previousSpp = spp;
#ifdef AGENT3D_VULKAN
        if (gpu->post.enabled) {
            if (!gpu->post.resident && !gpu->post.reduceNoise(color,albedo,normal,w,h))
                denoise(color,albedo,normal,w,h);
            std::cerr << "AGENT3D_POST: Vulkan + "
                      << (gpu->post.resident ? (gpu->post.svgf ? "SVGF" : gpu->post.filterFilm ? "A-Trous" : "unfiltered")
                                              : "OIDN " + gpu->post.denoiserName) << "\n";
            std::cerr << "AGENT3D_RESTIR: " << (gpu->post.restir ? "on" : "off") << "\n";
            std::cerr << "AGENT3D_ADAPTIVE: " << (gpu->post.adaptive ? "on" : "off") << "\n";
            std::cerr << "AGENT3D_WAVEFRONT: " << (gpu->post.usedWavefront ? "on" : "off") << "\n";
            std::cerr << "AGENT3D_RESTIR_GI: " << (gpu->post.usedRestirGi ? "on" : "off") << "\n";
            if (diagnostics && gpu->post.wavefront && !gpu->post.usedWavefront)
                std::cerr << "AGENT3D_MODE_FALLBACK: diagnostics_disables_wavefront\n";
            if (gpu->post.svgf)
                std::cerr << "AGENT3D_SVGF_FRAME: " << gpu->post.sequence << "\n";
            auto pixels = gpu->post.run(gpu->cmd,gpu->pl,gpu->queue,scene,color,alpha,w,h,spp,transparent,
                                        gpu->queryPool,gpu->timestampPeriod);
            if (gpu->post.profile.valid) {
                const auto &pr = gpu->post.profile;
                std::cerr << "AGENT3D_GPU_PROFILE: restir_di=" << pr.restirDiMs
                          << " wf_total=" << pr.wfTotalMs
                          << " wf_gen=" << pr.wfGenMs
                          << " wf_prep=" << pr.wfPrepMs
                          << " wf_trace=" << pr.wfTraceMs
                          << " wf_shade=" << pr.wfShadeMs
                          << " wf_fin=" << pr.wfFinMs
                          << " wf_unaccounted=" << pr.wfUnaccountedMs
                          << " restir_gi=" << pr.restirGiMs
                          << " post=" << pr.postMs
                          << " total=" << pr.totalMs << "\n";
                auto mb = [](VkDeviceSize b) { return double(b) / (1024.0 * 1024.0); };
                VkDeviceSize meshesBytes = gpu->triangles.size + gpu->nodes.size;
                VkDeviceSize blasBytes = gpu->rt.enabled ? gpu->rt.blasTotalBytes() : 0;
                VkDeviceSize tlasBytes = gpu->rt.enabled ? (gpu->rt.tlas.storage.size + gpu->rt.instance.size) : 0;
                VkDeviceSize texBytes = gpu->assets.size;
                VkDeviceSize svgfBytes = gpu->post.previous.size + gpu->post.current.size + gpu->post.reprojection.size;
                VkDeviceSize resBytes = gpu->post.restirA.size + gpu->post.restirB.size + gpu->post.restirDirect.size +
                                        gpu->post.giResA.size + gpu->post.giResB.size + gpu->post.giResInit.size;
                VkDeviceSize wfBytes = gpu->post.wfPaths.size + gpu->post.wfHits.size + gpu->post.wfQueues.size + gpu->post.wfControl.size;
                VkDeviceSize postBytes = gpu->post.source.size + gpu->post.ping.size + gpu->post.pong.size + gpu->post.packed.size + gpu->post.table.size;
                VkDeviceSize totalBytes = meshesBytes + blasBytes + tlasBytes + texBytes + svgfBytes + resBytes + wfBytes + postBytes + gpu->frame.size + gpu->output.size;
                std::cerr << "AGENT3D_GPU_MEM: meshes_mb=" << mb(meshesBytes)
                          << " blas_mb=" << mb(blasBytes)
                          << " tlas_mb=" << mb(tlasBytes)
                          << " proto_count=" << scene.protos.size()
                          << " inst_count=" << scene.meshes.size()
                          << " blas_count=" << (gpu->rt.enabled ? gpu->rt.blasCount() : 0)
                          << " blas_rebuilds=" << (gpu->rt.enabled ? gpu->rt.blasRebuilds : 0)
                          << " tlas_updates=" << (gpu->rt.enabled ? gpu->rt.tlasUpdates : 0)
                          << " textures_mb=" << mb(texBytes)
                          << " svgf_history_mb=" << mb(svgfBytes)
                          << " reservoirs_mb=" << mb(resBytes)
                          << " wavefront_mb=" << mb(wfBytes)
                          << " total_vram_alloc_mb=" << mb(totalBytes) << "\n";
                std::cerr << "AGENT3D_LIGHT_TREE: incremental=" << gpu->lightTreeIncrementalUpdates
                          << " full=" << gpu->lightTreeFullRebuilds << "\n";
                if (gpu->post.statsDump) {
                    uint64_t pix = uint64_t(w) * uint64_t(h);
                    uint64_t primary = gpu->post.lastSppTotal ? gpu->post.lastSppTotal : pix * uint64_t(spp);
                    uint64_t diVis = gpu->post.restir ? pix * (4u + 8u) : 0u;
                    uint64_t giVis = gpu->post.usedRestirGi ? pix * 8u : 0u;
                    std::cerr << "AGENT3D_SPP_HIST: min=" << gpu->post.lastSppMin
                              << " max=" << gpu->post.lastSppMax
                              << " mean=" << gpu->post.lastSppMean
                              << " total=" << gpu->post.lastSppTotal
                              << " zero=" << gpu->post.lastSppZero
                              << " nan=" << gpu->post.lastNanCount
                              << " inf=" << gpu->post.lastInfCount << "\n";
                    std::cerr << "AGENT3D_RAY_COUNTERS: primary=" << primary
                              << " di_vis=" << diVis
                              << " gi_vis=" << giVis
                              << " hw_ray_count=unavailable\n";
                }
            }
            std::cout.write(reinterpret_cast<const char *>(pixels.data()),pixels.size());
            if (diagnostics)
                std::cout.write(reinterpret_cast<const char *>(passes.data()),passes.size()*sizeof(Passes));
            std::cout.flush();
            continue;
        }
        std::cerr << "AGENT3D_POST: CPU\n";
#endif
        denoise(color, albedo, normal, w, h);
        if (cam.bloom > 0) {
            vector<vec3> glow(w * h), tmp(w * h);
            for (int i = 0; i < w * h; i++)
                glow[i] = max(color[i] - 1.f, vec3(0));
            // Separable repeated box blur, applied in linear light.
            int r = max(2, h / 130);
            for (int pass = 0; pass < 6; pass++) {
#pragma omp parallel for
                for (int i = 0; i < w * h; i++) {
                    vec3 sum(0);
                    for (int k = -r; k <= r; k++) {
                        int j = pass % 2 ? clamp(i / w + k, 0, h - 1) * w + i % w
                                         : i / w * w + clamp(i % w + k, 0, w - 1);
                        sum += glow[j];
                    }
                    tmp[i] = sum / float(2 * r + 1);
                }
                tmp.swap(glow);
            }
            for (int i = 0; i < w * h; i++)
                color[i] += cam.bloom * glow[i];
        }
        vector<u8vec3> pixels(w * h);
        float exposureScale = exp2(cam.exposure);
#ifdef AGENT3D_OCIO
        if (display) {
            for (auto &rgb : color)
                rgb = max(rgb * exposureScale, vec3(0));
            ocio::PackedImageDesc image(color.data(), w, h, 3);
            display->apply(image);
            for (size_t i = 0; i < count; ++i)
                pixels[i] = u8vec3(255.f * clamp(color[i], 0.f, 1.f) + .5f);
        } else
#endif
        {
            for (size_t i = 0; i < count; ++i)
                pixels[i] = u8vec3(255.f * film(color[i] * exposureScale, scene.renderCfg) + .5f);
        }
        if (transparent) {
            vector<unsigned char> rgba(count * 4);
            for (size_t i = 0; i < count; ++i) {
                rgba[i * 4 + 0] = pixels[i].x;
                rgba[i * 4 + 1] = pixels[i].y;
                rgba[i * 4 + 2] = pixels[i].z;
                rgba[i * 4 + 3] = (unsigned char)clamp(alpha[i] / float(spp) * 255.f + .5f, 0.f, 255.f);
            }
            std::cout.write(reinterpret_cast<const char *>(rgba.data()), rgba.size());
        } else {
            std::cout.write(reinterpret_cast<const char *>(pixels.data()), pixels.size() * 3);
        }
        if (diagnostics)
            std::cout.write(reinterpret_cast<const char *>(passes.data()), passes.size() * sizeof(Passes));
        std::cout.flush();
    } while (worker);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what();
    return 1;
}
