#define main agent3d_photo_entry
#include "native_photo.cpp"
#undef main
#include <cassert>

int main(int argc, char **argv) {
    Scene scene;
    assert(argc == 2 && scene.v2.curves.size() == std::stoull(argv[1]));
    const auto &c = scene.v2.curves[0];
    assert(c.r0 > c.r1 && c.r1 > 0 && c.roughness > 0);
    vec3 along = unit(c.p1 - c.p0), side = tangent(along);
    auto normal = hairResponse(c, side, side);
    assert(isFiniteVec(normal) && normal.r > normal.b);
    assert(normal.r > hairResponse(c, side, along).r);
    RTCRayHit hit{};
    hit.ray = ray((c.p0 + c.p1) * .5f + side * (.01f + c.r0), -side, .1f, 1);
    hit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    intersect(scene, hit);
    assert(hit.hit.geomID == scene.v2.curveGeomID);
    assert(hit.hit.primID < scene.v2.curves.size());
}
