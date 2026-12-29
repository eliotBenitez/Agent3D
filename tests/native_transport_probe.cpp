// Unit probe only: exercise scene loading, individual rays and material sampling.
#define main agent3d_photo_entry
#include "native_photo.cpp"
#undef main
#include <cassert>

int main() {
    Scene scene;
    assert(scene.meshes.size() == 2 && scene.protos.size() == 1);
    assert(scene.v2.groups.size() == 1);
    assert(scene.groups.size() == (RTC_MAX_INSTANCE_LEVEL_COUNT > 1 ? 1u : 0u));
    assert(scene.prototypes.size() == 1 && scene.prototypes[0]);
    auto &a = scene.meshes[0];
    auto &b = scene.meshes[1];
    assert(a.priority == 2 && b.priority == 8);
    assert(a.proto == b.proto);
    assert(a.stack.size() == 2);
    auto probe = [&](unsigned id, float offset) {
        RTCRayHit hit{};
        hit.ray = ray({offset + .2f, .2f, 4.f}, {0, 0, -1}, 10.f, 1);
        hit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        intersect(scene, hit);
        assert(hit.hit.geomID == id && hit.hit.instID[0] != RTC_INVALID_GEOMETRY_ID);
        assert(std::abs(hit.ray.tfar - 4.f) < 1e-5f);
        Surface surface(scene.meshes[id], hit.hit, {0,0,1});
        assert(surface.ng.z > .999f && surface.entering);
        return surface;
    };
    Surface base = probe(0, 0);
    probe(1, 2);
    b.world[3].x = 5.f;
    auto geom = scene.instanceGeometry(1);
    scene.setTransform(geom, 1);
    rtcCommitGeometry(geom);
    scene.commitInstances(false);
    probe(1, 5);
    Sampler rng{5};
    int red = 0;
    for (int i = 0; i < 10000; ++i) {
        auto s = base;
        float ior = selectLayer(a, s, {0,0,1}, rng);
        if (s.color.r == 1.f) {
            assert(ior == 1.4f);
            ++red;
        } else assert(s.color.b == 1.f && ior == 1.6f);
    }
    assert(red > 2300 && red < 2700);
    // Verify arbitrary depth, ordering and the Fresnel-dependent coat branch.
    auto blue = a.stack[1];
    auto clear = a.stack[0];
    clear.coverage = 0.f;
    a.stack.assign(80, clear);
    a.stack.push_back(blue);
    auto s = base;
    selectLayer(a, s, {0,0,1}, rng);
    auto diffuse = response(scene.brdfLut, s, 1.6f, s.n, s.n, 1.f, false);
    assert(diffuse.b > 0 && diffuse.r == 0.f);
    clear.coverage = 1.f;
    clear.coat = true;
    a.stack.insert(a.stack.begin(), clear);
    s = base;
    selectLayer(a, s, {1,0,0}, rng);
    assert(s.metal == 1.f && s.color.r == 1.f);
    a.ior = 1.3f;
    b.ior = 1.7f;
    Media media;
    media.crossBoundary(b, true);
    assert(media.hidden(a, true) && media.ratio(a, true) == 1.f);
    vec3 pos(0), dir(0,0,-1), weight(1);
    assert(scatterGlass(a, base, media, rng, pos, dir, weight));
    assert(dir == vec3(0,0,-1) && weight == vec3(1) && pos.z < 0.f);
    assert(media.current() == &b);
    assert(std::abs(media.ratio(b, false) - 1.7f / 1.3f) < 1e-6f);
    media.crossBoundary(a, false);
    assert(media.current() == &b && media.count == 1);
    media.crossBoundary(b, false);
    assert(!media.current());
    media.crossBoundary(a, true);
    media.crossBoundary(b, true);
    media.crossBoundary(b, false);
    assert(media.current() == &a);
    // Total internal reflection must leave the stack unchanged.
    s = base;
    s.rough = 0.f;
    s.entering = false;
    dir = normalize(vec3(1,0,-.05f));
    assert(scatterGlass(a, s, media, rng, pos, dir, weight));
    assert(dir.z > 0.f && media.current() == &a);
    b.priority = a.priority;
    media.crossBoundary(b, true);
    assert(media.current() == &b);
    media.crossBoundary(a, false);
    assert(media.current() == &b && media.count == 1);
#ifdef __linux__
    if (std::getenv("AGENT3D_PAGE_BYTES")) {
        assert(PagedAllocator<vec3>::paged(sizeof(vec3)));
        // Force eviction and fault both a texture and geometry back in.
        Texture texture;
        texture.w = texture.h = 128;
        texture.pixels.resize(128*128, u8vec4(0,255,0,255));
        auto drop = [](auto &array) {
            size_t bytes = array.size() * sizeof(array[0]);
            assert(msync(array.data(), bytes, MS_SYNC) == 0);
            assert(madvise(array.data(), bytes, MADV_DONTNEED) == 0);
        };
        drop(texture.pixels);
        drop(scene.protos[0].vertices);
        drop(scene.protos[0].faces);
        assert(texture.sample({.2f,.4f}).g == 1.f);
        probe(1, 5);
    }
#endif
}
