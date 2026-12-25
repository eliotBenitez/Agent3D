// Agent3D still renderer. Input is the packed scene from native_photo.py.
// Embree handles BVH traversal, including per-intersection opacity tests.
#include <OpenImageDenoise/oidn.hpp>
#include <embree4/rtcore.h>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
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

struct Texture {
    int w = 0, h = 0;
    vector<u8vec4> pixels;
    vec4 sample(vec2 uv) const {
        if (!w)
            return vec4(1);
        vec2 pos = fract(uv) * vec2(w, h) - .5f;
        if (any(isnan(pos)) || any(isinf(pos)))
            return vec4(0);
        vec2 f = fract(pos);
        ivec2 base = floor(pos);
        int a = (base.x + w) % w, b = (a + 1) % w;
        int y = (base.y + h) % h, z = (y + 1) % h;
        return mix(mix(vec4(pixels[y * w + a]), vec4(pixels[y * w + b]), f.x),
                   mix(vec4(pixels[z * w + a]), vec4(pixels[z * w + b]), f.x), f.y) /
               255.f;
    }
};

struct HdrImage {
    int w = 0, h = 0;
    vector<vec3> pixels;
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

struct Mesh {
    vec4 tint;
    float cutoff, rough, metal, normalScale, ao, transmission, ior, ripple;
    vec3 absorption, emission;
    const Texture *base, *normal, *orm, *occlusion;
    vector<vec3> vertices, normals;
    vector<vec2> texcoords;
    vector<uvec3> faces;
    vec2 uv(uvec3 f, vec3 weights) const {
        return texcoords.empty() ? vec2(0)
                                 : texcoords[f.x] * weights.x + texcoords[f.y] * weights.y +
                                       texcoords[f.z] * weights.z;
    }
};

void mask(const RTCFilterFunctionNArguments *args) {
    const auto &m = *static_cast<const Mesh *>(args->geometryUserPtr);
    for (unsigned i = 0; i < args->N; ++i) {
        if (!args->valid[i])
            continue;
        float u = RTCHitN_u(args->hit, args->N, i), v = RTCHitN_v(args->hit, args->N, i);
        auto f = m.faces[RTCHitN_primID(args->hit, args->N, i)];
        vec2 uv = m.uv(f, {1 - u - v, u, v});
        if (m.base->sample(uv).a * m.tint.a < m.cutoff)
            args->valid[i] = 0;
    }
}

struct Camera {
    vec3 eye, target;
    float fov, aperture, focus, exposure, bloom;
};
struct RenderCfg {
    unsigned tonemap;
    float lookContrast, lookSaturation;
    int volumeBounces;
};
static_assert(sizeof(RenderCfg) == 16);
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

    void build(const vector<Mesh> &meshes) {
        meshBase.assign(meshes.size(), -1);
        totalWeight = 0.0;
        cdf.push_back(0.0);
        for (unsigned id = 0; id < meshes.size(); ++id) {
            const Mesh &m = meshes[id];
            float peak = max(m.emission.x, max(m.emission.y, m.emission.z));
            if (!(peak > 0.f) || m.cutoff >= 0.f)
                continue;
            meshBase[id] = int(tris.size());
            for (unsigned i = 0; i < m.faces.size(); ++i) {
                auto f = m.faces[i];
                vec3 a = m.vertices[f.x], b = m.vertices[f.y], c = m.vertices[f.z];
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

struct Scene {
    Camera camera = get<Camera>();
    RenderCfg renderCfg = get<RenderCfg>();
    Sky sky = get<Sky>();
    vector<Light> lights = block<Light>(get<unsigned>());
    unsigned photonCount = get<unsigned>();
    float photonRadius = get<float>();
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
    vector<Mesh> meshes;
    bool hasGlass = false;
    RtcHandle<RTCDevice, rtcReleaseDevice> device{rtcNewDevice(nullptr)};
    RtcHandle<RTCScene, rtcReleaseScene> scene{rtcNewScene(device)};

    Scene() {
        if (get<unsigned>()) {
            panorama.w = get<int>();
            panorama.h = get<int>();
            if (panorama.w <= 0 || panorama.h <= 0)
                throw std::runtime_error("Invalid panorama dimensions");
            panorama.pixels = block<vec3>(size_t(panorama.w) * size_t(panorama.h));
            envSampler.build(panorama, sky.strength);
        }
        textures.resize(1 + get<unsigned>());
        for (size_t i = 1; i < textures.size(); i++) {
            auto &t = textures[i];
            t.w = get<int>();
            t.h = get<int>();
            if (t.w <= 0 || t.h <= 0)
                throw std::runtime_error("Invalid texture dimensions");
            t.pixels = block<u8vec4>(size_t(t.w) * size_t(t.h));
        }
        meshes.resize(get<unsigned>());
        for (unsigned id = 0; id < meshes.size(); id++) {
            Mesh &m = meshes[id];
            mat4 transform = get<mat4>();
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
            m.base = &textures.at(get<unsigned>());
            m.normal = &textures.at(get<unsigned>());
            m.orm = &textures.at(get<unsigned>());
            m.occlusion = &textures.at(get<unsigned>());
            unsigned count = get<unsigned>();
            // Embree may read 16 bytes at the last FLOAT3 vertex.
            m.vertices.resize(count + 1);
            readBlock(m.vertices.data(), count);
            for (unsigned i = 0; i < count; i++)
                m.vertices[i] = zup(transform * vec4(m.vertices[i], 1));
            if (get<unsigned>()) {
                mat3 normalTransform = transpose(inverse(mat3(transform)));
                m.normals = block<vec3>(count);
                for (auto &n : m.normals)
                    n = unit(zup(normalTransform * n), vec3(0));
            }
            if (get<unsigned>())
                m.texcoords = block<vec2>(count);
            unsigned tris = get<unsigned>();
            if (get<unsigned>() == 2) {
                auto small = block<u16vec3>(tris);
                m.faces.assign(small.begin(), small.end());
            } else
                m.faces = block<uvec3>(tris);
            if (determinant(mat3(transform)) < 0)
                for (auto &f : m.faces)
                    std::swap(f.y, f.z);
            for (auto f : m.faces)
                if (max(f.x, max(f.y, f.z)) >= count)
                    throw std::runtime_error("Invalid GLB index");
            RtcHandle<RTCGeometry, rtcReleaseGeometry> geom{
                rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE)};
            rtcSetSharedGeometryBuffer(geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
                                       m.vertices.data(), 0, sizeof(vec3), count);
            rtcSetSharedGeometryBuffer(geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, m.faces.data(),
                                       0, sizeof(uvec3), tris);
            if (m.cutoff >= 0) {
                rtcSetGeometryUserData(geom, &m);
                rtcSetGeometryIntersectFilterFunction(geom, mask);
                rtcSetGeometryOccludedFilterFunction(geom, mask);
            }
            hasGlass |= m.transmission > 0;
            rtcCommitGeometry(geom);
            rtcAttachGeometryByID(scene, geom, id);
        }
        emissive.build(meshes);
        rtcCommitScene(scene);
        if (rtcGetDeviceError(device) != RTC_ERROR_NONE)
            throw std::runtime_error("Embree scene error");
    }
};

RTCRay ray(vec3 p, vec3 d, float far, unsigned mask, float near = EPS) {
    return {p.x, p.y, p.z, near, d.x, d.y, d.z, 0, far, mask, 0, 0};
}

struct Surface {
    vec3 color, n, ng;
    float rough, metal;
    bool entering;
    Surface(const Mesh &m, const RTCHit &hit, vec3 view) {
        auto f = m.faces[hit.primID];
        unsigned a = f.x, b = f.y, c = f.z;
        vec3 w(1 - hit.u - hit.v, hit.u, hit.v);
        vec2 uv = m.uv({a, b, c}, w);
        ng = unit({hit.Ng_x, hit.Ng_y, hit.Ng_z});
        n = m.normals.empty() ? ng
                              : unit(w.x * m.normals[a] + w.y * m.normals[b] + w.z * m.normals[c], ng);
        if (dot(n, ng) < 0)
            n = -n;
        if (m.normal->w && !m.texcoords.empty()) {
            vec2 u = m.texcoords[b] - m.texcoords[a], v = m.texcoords[c] - m.texcoords[a];
            float det = u.x * v.y - u.y * v.x;
            if (abs(det) > 1e-10f) {
                vec3 t =
                    ((m.vertices[b] - m.vertices[a]) * v.y - (m.vertices[c] - m.vertices[a]) * u.y) *
                    sign(det);
                t = unit(t - dot(t, n) * n, tangent(n));
                vec3 map = vec3(m.normal->sample(uv)) * 2.f - 1.f;
                n = unit(n * map.z + (t * map.x + cross(n, t) * sign(det) * map.y) * m.normalScale, n);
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
        vec3 rgb = m.base->sample(uv);
        // Match Blender's glTF importer: do not multiply baked raster AO into Base Color.
        color = vec3(m.tint) * srgbToLinear(rgb);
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

// Nested, consistently wound dielectric shells. Reflection (including total
// internal reflection) leaves the stack unchanged.
struct Media {
    const Mesh *layers[MAX_DEPTH]; // At most one push per path vertex.
    int count = 0;

    const Mesh *current() const { return count ? layers[count - 1] : nullptr; }
    float ratio(const Mesh &m, bool entering) const {
        if (entering)
            return (count ? current()->ior : 1.f) / m.ior;
        return m.ior / (count > 1 ? layers[count - 2]->ior : 1.f);
    }
    void crossBoundary(const Mesh &m, bool entering) {
        if (entering)
            layers[count++] = &m;
        else if (count)
            --count;
    }
};

// Sample the GGX distribution of visible normals in the incident hemisphere.
vec3 glassNormal(vec3 n, vec3 view, float rough, Sampler &rng) {
    float a = rough * rough;
    vec3 t = tangent(n), b = cross(n, t);
    vec3 v = unit({a * dot(t, view), a * dot(b, view), dot(n, view)});
    vec3 x = unit({-v.y, v.x, 0}, vec3(1, 0, 0)), y = cross(v, x);
    vec2 disk = rng.disk();
    disk.y = mix(sqrt(max(0.f, 1 - disk.x * disk.x)), disk.y, .5f * (1 + v.z));
    vec3 h = disk.x * x + disk.y * y + sqrt(max(0.f, 1 - dot(disk, disk))) * v;
    return unit(a * (t * h.x + b * h.y) + n * max(0.f, h.z), n);
}

bool scatterGlass(const Mesh &m, const Surface &s, Media &media, Sampler &rng, vec3 &p, vec3 &d,
                  vec3 &weight, bool radiance = true) {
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
vec3 visibility(const Scene &scene, vec3 p, vec3 d, float dist, float near = EPS) {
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
        if (m.transmission <= 0)
            continue;
        for (unsigned i = 0; i < m.faces.size(); ++i) {
            auto f = m.faces[i];
            vec3 a = m.vertices[f.x], b = m.vertices[f.y], c = m.vertices[f.z];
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
    if (l.area != 0.f)
        return l.pos + t * ((rng.next() - .5f) * l.size) + b * ((rng.next() - .5f) * l.size);
    vec2 sample = rng.disk() * (l.size * .5f);
    return l.pos + t * sample.x + b * sample.y;
}

void emitPhoton(const Scene &scene, const Target &target, double normalization, Sampler &rng,
                Photon &photon) {
    const Mesh &glass = scene.meshes[target.geometry];
    auto f = glass.faces[target.face];
    float u = sqrt(rng.next()), v = rng.next();
    vec3 goal =
        (1 - u) * glass.vertices[f.x] + u * ((1 - v) * glass.vertices[f.y] + v * glass.vertices[f.z]);
    const Light &light = scene.lights[target.light];
    vec3 axis = unit(light.area ? light.look - light.pos : goal - light.pos);
    vec3 p = sampleLightPoint(light, axis, rng);
    vec3 d = unit(goal - p);
    float intensity = light.power * (light.area ? max(0.f, dot(axis, d)) : .25f) / PI;
    if (intensity <= 0)
        return;
    vec3 flux = light.rgb * (intensity * target.area * float(normalization / target.mass));
    Media media;
    for (int depth = 0; depth < MAX_DEPTH; depth++) {
        RTCRayHit r{};
        r.ray = ray(p, d, 1e6f, 1);
        r.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rtcIntersect1(scene.scene, &r);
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
        if (r.hit.geomID == RTC_INVALID_GEOMETRY_ID)
            return;
        const Mesh &m = scene.meshes[r.hit.geomID];
        Surface s(m, r.hit, -d);
        p += d * r.ray.tfar;
        if (!depth) {
            flux *= m.transmission * abs(dot(s.ng, d)) / (r.ray.tfar * r.ray.tfar);
        } else if (m.transmission <= 0 || (m.transmission < 1 && rng.next() >= m.transmission)) {
            // The camera independently selects the non-glass lobe at the receiver.
            photon = {p, s.ng, -d, flux / (1 - m.transmission), r.hit.geomID};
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

vec3 response(const BrdfLut &brdfLut, const Surface &s, float ior, vec3 v, vec3 d, float nl,
              bool allowGlossy = true) {
    float nv = max(.001f, dot(s.n, v));
    float r0 = (ior - 1.f) / (ior + 1.f);
    vec2 lut = brdfLut.sample(nv, s.rough);
    float fCoat = clamp(r0 * r0 * lut.x + lut.y, 0.f, .999f);
    vec3 diff = (1.f - s.metal) * (1.f - fCoat) * s.color / PI;
    if (!allowGlossy)
        return diff;
    vec3 h = unit(d + v);
    float nh = max(0.f, dot(s.n, h));
    float vh = max(0.f, dot(v, h));
    float a = s.rough * s.rough;
    float fDiel = dielectric(vh, 1.f / ior);
    vec3 msMetal = vec3(1.f) + s.color * (1.f / max(lut.x + lut.y, .05f) - 1.f);
    vec3 fMetal = fresnel(s.color, vh) * msMetal;
    vec3 fSpec = mix(vec3(fDiel), fMetal, s.metal);
    float spec = dGGX(nh, a) * g2GGX(nl, nv, a) / max(1e-7f, 4.f * nl * nv);
    return diff + fSpec * spec;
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
    float pdfSpec = dGGX(nh, a) * g1GGX(nv, a) / max(1e-7f, 4.f * nv);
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

vec3 illuminate(const Scene &scene, const Light &l, vec3 p, vec3 v, const Surface *surface,
                float ior, Sampler &rng) {
    vec3 axis = unit(l.area ? l.look - l.pos : p - l.pos);
    vec3 to = sampleLightPoint(l, axis, rng) - p;
    float dist = length(to);
    if (dist < EPS)
        return vec3(0);
    vec3 d = to / dist;
    float nl = surface ? dot(surface->n, d) : 1.f;
    if (surface && (nl <= 0 || dot(surface->ng, d) <= 0))
        return vec3(0);
    float intensity = l.power * (l.area ? max(0.f, -dot(axis, d)) : .25f) / (PI * dist * dist);
    if (intensity <= 0.f)
        return vec3(0);
    vec3 incident = visibility(scene, p, d, dist, surface ? EPS : 0.f) * intensity * l.rgb;
    if (!surface)
        return incident * phaseHG(dot(-v, d), scene.sky.anisotropy);
    return response(scene.brdfLut, *surface, ior, v, d, nl, l.visibleGlossy != 0.f) * incident * nl;
}

// Always sample soft area lights. Choose one local lamp by estimated irradiance.
vec3 direct(const Scene &scene, vec3 p, vec3 v, const Surface *surface, float ior, Sampler &rng) {
    vec3 result(0);
    float sum = 0, selected = 0;
    const Light *lamp = nullptr;
    for (const auto &l : scene.lights) {
        if (l.area)
            result += illuminate(scene, l, p, v, surface, ior, rng);
        else {
            vec3 d = l.pos - p;
            float dist2 = .04f + dot(d, d);
            float w = l.power / dist2;
            if (surface)
                w *= max(0.f, dot(d, surface->n)) * inversesqrt(dist2);
            sum += w;
            if (w > 0 && rng.next() * sum < w) {
                lamp = &l;
                selected = w;
            }
        }
    }
    if (lamp)
        result += illuminate(scene, *lamp, p, v, surface, ior, rng) * (sum / selected);
    return result;
}

vec3 sampleEnvDirect(const Scene &scene, vec3 p, vec3 v, const Surface *surface, float ior,
                     bool useMis, Sampler &rng) {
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
    auto f = m.faces[tri.prim];
    float u = sqrt(rng.next()), wv = rng.next();
    vec3 goal =
        (1.f - u) * m.vertices[f.x] + u * ((1.f - wv) * m.vertices[f.y] + wv * m.vertices[f.z]);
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

vec3 trace(const Scene &scene, const Caustics &map, vec3 p, vec3 d, Sampler &rng, vec3 &albedo,
           vec3 &normal) {
    vec3 L(0), weight(1);
    bool guide = true;
    bool lastSpecular = true;
    bool isIndirect = false;
    float prevBsdfPdf = 0.f;
    int diffuse = 0;
    Media media;
    int scattering = 0;
    auto addRadiance = [&](vec3 c) {
        if (!isFiniteVec(c))
            return;
        c = max(c, vec3(0.f));
        L += isIndirect ? min(c, vec3(10.f)) : c;
    };
    for (int depth = 0; depth < MAX_DEPTH; depth++) {
        RTCRayHit r{};
        r.ray = ray(p, d, 1e6f, 1);
        r.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rtcIntersect1(scene.scene, &r);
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
            addRadiance(weight * scene.environment(d) * wMis);
            if (guide)
                albedo += vec3(.2f);
            break;
        }
        auto &m = scene.meshes[r.hit.geomID];
        Surface s(m, r.hit, -d);
        p += d * r.ray.tfar;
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
        if (max(m.emission.x, max(m.emission.y, m.emission.z)) > 0.f) {
            float wMis = (lastSpecular || m.cutoff >= 0.f || !scene.emissive.valid())
                             ? 1.f
                             : misWeight(prevBsdfPdf,
                                         scene.emissive.pdf(r.hit.geomID, r.hit.primID, r.ray.tfar,
                                                            abs(dot(s.ng, -d))));
            addRadiance(weight * m.emission * wMis);
        }
        if (m.transmission >= 1 || (m.transmission > 0 && rng.next() < m.transmission)) {
            if (!scatterGlass(m, s, media, rng, p, d, weight))
                break;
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
        vec3 v = -d;
        addRadiance(weight *
                    gather(map, scene.brdfLut, r.hit.geomID, p, v, &s, m.ior, 0, rng));
        p += s.ng * EPS;
        bool traceNext = diffuse < 4 && depth + 1 < MAX_DEPTH;
        addRadiance(weight * direct(scene, p, v, &s, m.ior, rng));
        addRadiance(weight * sampleEnvDirect(scene, p, v, &s, m.ior, traceNext, rng));
        addRadiance(weight * sampleEmissiveDirect(scene, p, v, &s, m.ior, traceNext, rng));
        if (!traceNext)
            break;
        float nv = max(.001f, dot(s.n, v));
        float r0 = (m.ior - 1.f) / (m.ior + 1.f);
        vec2 lut = scene.brdfLut.sample(nv, s.rough);
        float fCoat = clamp(r0 * r0 * lut.x + lut.y, 0.f, .999f);
        float pSpec = s.metal >= .999f ? 1.f : clamp(mix(fCoat, 1.f, s.metal), .05f, .95f);
        if (rng.next() < pSpec) {
            float a = s.rough * s.rough;
            vec3 h = glassNormal(s.n, v, s.rough, rng);
            d = reflect(-v, h);
            float nl = dot(s.n, d);
            float vh = max(0.f, dot(v, h));
            if (nl <= 0.f || vh <= 0.f || dot(d, s.ng) <= 0.f)
                break;
            float fDiel = dielectric(vh, 1.f / m.ior);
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
        prevBsdfPdf = bsdfPdf(scene.brdfLut, s, m.ior, v, d);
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
    if (cfg.tonemap == 1)
        return agxBase(agxLook(x, cfg.lookContrast, cfg.lookSaturation));
    if (cfg.tonemap == 2)
        return agxBase(x);
    if (cfg.tonemap == 3)
        return linearToSrgb(clamp(x, vec3(0.f), vec3(1.f)));
    vec3 c = x * (2.51f * x + .03f) / (x * (2.43f * x + .59f) + .14f);
    return pow(clamp(c, 0.f, 1.f), vec3(1.f / 2.2f));
}

int main(int argc, char **argv) try {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (argc != 4)
        return 1;
    std::ios::sync_with_stdio(false);
    int w = std::stoi(argv[1]), h = std::stoi(argv[2]), spp = std::stoi(argv[3]);
    if (w <= 0 || h <= 0 || spp <= 0)
        throw std::runtime_error("Invalid render dimensions or spp");
    Scene scene;
    const Caustics map(scene, spp);
    const auto &cam = scene.camera;
    vec3 front = unit(cam.target - cam.eye), right = unit(cross(front, vec3(0, 0, 1)), vec3(1, 0, 0));
    vec3 up = cross(right, front);
    float scale = 2 * tan(radians(cam.fov) * .5f) / h;
    float focus = cam.focus > 0 ? cam.focus : length(cam.target - cam.eye);
    size_t count = size_t(w) * size_t(h);
    vector<vec3> color(count), albedo(count), normal(count);
#pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < w * h; i++) {
        Sampler rng{unsigned(i) + 1771u};
        vec2 shift(rng.next(), rng.next());
        for (int j = 0; j < spp; j++) {
            vec2 jitter = fract(shift + vec2(float(j) / spp, j * .61803399f));
            vec2 xy = (vec2(i % w, i / w) + jitter - .5f * vec2(w, h)) * scale;
            vec2 lens = rng.disk() * (cam.aperture * .5f);
            vec3 offset = right * lens.x + up * lens.y;
            vec3 d = unit(front + right * xy.x - up * xy.y - offset / focus);
            color[i] += trace(scene, map, cam.eye + offset, d, rng, albedo[i], normal[i]);
        }
        color[i] /= float(spp);
        albedo[i] /= float(spp);
        normal[i] /= float(spp);
    }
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
    for (int i = 0; i < w * h; i++)
        pixels[i] = u8vec3(255.f * film(color[i] * exposureScale, scene.renderCfg) + .5f);
    std::cout.write(reinterpret_cast<const char *>(pixels.data()), pixels.size() * 3);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what();
    return 1;
}
