#define main agent3d_photo_entry
#include "native_photo.cpp"
#undef main
#include <cassert>

int main() {
    auto cfg = V2Config::loadFromEnv();
    assert(cfg.volumes.size() == 1);
    auto &v = cfg.volumes.front();
    assert(v.nx == 8 && v.ny == 9 && v.nz == 10);
    float light = 0.f;
    float density = v.sampleDensity(vec3(-.75f,.75f,1.25f), &light);
    assert(density == 2.f && light == 3.f);
    auto L = v.emitted(light, density * v.sigmaT, .25f);
    assert(std::abs(L.x - 6.f * (1.f - std::exp(-1.f)) / 4.f) < 1e-6f);
    assert(L.y == .5f * L.x && L.z == 0.f);
    assert(v.emitted(light, 0.f, .25f).x == 1.5f);
    assert(v.sampleDensity(vec3(-.75f, .75f, .25f)) == 0.f);
}
