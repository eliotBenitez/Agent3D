#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

// Binary Light BVH over analytic lights with power > 0.
// Enables O(log N) importance sampling with exact traversal PMF for MIS & ReSTIR DI.
// Handles 0 lights, zero-power lights, single light, and fast O(log N) refit.
struct LightNode {
    float bmin[3];
    uint32_t leftOrLight; // internal: right child index; leaf: light index in scene.lights
    float bmax[3];
    uint32_t flags;       // LEAF_FLAG | count (1 for single light leaf)
    float power;          // total flux/power in subtree
    float axis[3];        // average/dominant emission axis (for cones/spots)
    float cosThetaO;      // cone half-angle cos (1 = narrow, -1 = full sphere)
    float cosThetaE;      // emission spread cos (-1 = omnidirectional)
    uint32_t pad[2];
};
static_assert(sizeof(LightNode) == 64);

struct LightTree {
    static constexpr uint32_t LEAF_FLAG = 0x80000000u;
    std::vector<LightNode> nodes;
    std::vector<int> parent;
    std::unordered_map<uint32_t, uint32_t> lightToNode;
    std::vector<uint32_t> activeLights; // indices into scene.lights with power > 0

    static void mergeBounds(LightNode &dst, const LightNode &a, const LightNode &b) {
        for (int k = 0; k < 3; ++k) {
            dst.bmin[k] = std::min(a.bmin[k], b.bmin[k]);
            dst.bmax[k] = std::max(a.bmax[k], b.bmax[k]);
        }
        float pa = std::max(0.f, a.power);
        float pb = std::max(0.f, b.power);
        dst.power = pa + pb;
        // Blend axes by power; keep conservative full-sphere cone when combining mixed emitters
        float ax = a.axis[0] * pa + b.axis[0] * pb;
        float ay = a.axis[1] * pa + b.axis[1] * pb;
        float az = a.axis[2] * pa + b.axis[2] * pb;
        float len = std::sqrt(ax * ax + ay * ay + az * az);
        if (len > 1e-6f) {
            dst.axis[0] = ax / len;
            dst.axis[1] = ay / len;
            dst.axis[2] = az / len;
        } else {
            dst.axis[0] = 0.f; dst.axis[1] = 0.f; dst.axis[2] = 1.f;
        }
        dst.cosThetaO = -1.f;
        dst.cosThetaE = std::min(a.cosThetaE, b.cosThetaE);
    }

    template <class LightT>
    void build(const std::vector<LightT> &lights) {
        nodes.clear();
        parent.clear();
        lightToNode.clear();
        activeLights.clear();
        for (uint32_t i = 0; i < uint32_t(lights.size()); ++i) {
            if (lights[i].power > 0.f)
                activeLights.push_back(i);
        }
        if (activeLights.empty()) return;
        std::vector<uint32_t> order = activeLights;
        nodes.reserve(order.size() * 2);
        parent.reserve(order.size() * 2);
        buildRange(lights, order, 0, order.size(), -1);
    }

    template <class LightT>
    uint32_t buildRange(const std::vector<LightT> &lights, std::vector<uint32_t> &order,
                        size_t begin, size_t end, int parentIdx) {
        uint32_t idx = uint32_t(nodes.size());
        nodes.push_back({});
        parent.push_back(parentIdx);
        if (end - begin == 1) {
            uint32_t li = order[begin];
            lightToNode[li] = idx;
            const auto &lt = lights[li];
            LightNode &n = nodes[idx];
            float r = (lt.area == 2.f) ? 1000.f : std::max(0.05f, lt.size * 0.5f);
            n.bmin[0] = lt.pos.x - r; n.bmin[1] = lt.pos.y - r; n.bmin[2] = lt.pos.z - r;
            n.bmax[0] = lt.pos.x + r; n.bmax[1] = lt.pos.y + r; n.bmax[2] = lt.pos.z + r;
            n.leftOrLight = li;
            n.flags = LEAF_FLAG | 1u;
            n.power = std::max(0.f, lt.power);
            float dx = lt.look.x - lt.pos.x, dy = lt.look.y - lt.pos.y, dz = lt.look.z - lt.pos.z;
            float dl = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (dl > 1e-6f) { n.axis[0] = dx / dl; n.axis[1] = dy / dl; n.axis[2] = dz / dl; }
            else { n.axis[0] = 0.f; n.axis[1] = 0.f; n.axis[2] = -1.f; }
            n.cosThetaO = 1.f;
            n.cosThetaE = (lt.area == 3.f) ? std::cos(std::clamp(lt.size > 0.f ? lt.size : 0.6f, 0.05f, 1.5f)) : -1.f;
            return idx;
        }
        float bmin[3] = {1e30f, 1e30f, 1e30f};
        float bmax[3] = {-1e30f, -1e30f, -1e30f};
        for (size_t i = begin; i < end; ++i) {
            const auto &p = lights[order[i]].pos;
            bmin[0] = std::min(bmin[0], p.x); bmax[0] = std::max(bmax[0], p.x);
            bmin[1] = std::min(bmin[1], p.y); bmax[1] = std::max(bmax[1], p.y);
            bmin[2] = std::min(bmin[2], p.z); bmax[2] = std::max(bmax[2], p.z);
        }
        int axis = 0;
        float ex = bmax[0] - bmin[0], ey = bmax[1] - bmin[1], ez = bmax[2] - bmin[2];
        if (ey > ex && ey >= ez) axis = 1;
        else if (ez > ex && ez > ey) axis = 2;
        size_t mid = begin + (end - begin) / 2;
        std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end,
                         [&](uint32_t a, uint32_t b) {
                             return lights[a].pos[axis] < lights[b].pos[axis];
                         });
        uint32_t leftIdx = buildRange(lights, order, begin, mid, int(idx));
        uint32_t rightIdx = buildRange(lights, order, mid, end, int(idx));
        nodes[idx].leftOrLight = rightIdx; // left child is always idx + 1
        nodes[idx].flags = 0u;
        mergeBounds(nodes[idx], nodes[leftIdx], nodes[rightIdx]);
        return idx;
    }

    // C02: Incremental O(log N) ancestor-chain refit when one light changes position/power.
    template <class LightT>
    uint32_t updateLight(uint32_t lightIdx, const std::vector<LightT> &lights) {
        auto it = lightToNode.find(lightIdx);
        if (it == lightToNode.end()) return 0u;
        uint32_t idx = it->second;
        const auto &lt = lights[lightIdx];
        LightNode &n = nodes[idx];
        float r = (lt.area == 2.f) ? 1000.f : std::max(0.05f, lt.size * 0.5f);
        n.bmin[0] = lt.pos.x - r; n.bmin[1] = lt.pos.y - r; n.bmin[2] = lt.pos.z - r;
        n.bmax[0] = lt.pos.x + r; n.bmax[1] = lt.pos.y + r; n.bmax[2] = lt.pos.z + r;
        n.power = std::max(0.f, lt.power);
        uint32_t updated = 1u;
        int p = parent[idx];
        while (p >= 0) {
            mergeBounds(nodes[size_t(p)], nodes[size_t(p) + 1], nodes[nodes[size_t(p)].leftOrLight]);
            updated++;
            p = parent[size_t(p)];
        }
        return updated;
    }

    template <class LightT>
    void refit(const std::vector<LightT> &lights) {
        for (size_t i = nodes.size(); i-- > 0;) {
            LightNode &n = nodes[i];
            if (n.flags & LEAF_FLAG) {
                const auto &lt = lights[n.leftOrLight];
                float r = (lt.area == 2.f) ? 1000.f : std::max(0.05f, lt.size * 0.5f);
                n.bmin[0] = lt.pos.x - r; n.bmin[1] = lt.pos.y - r; n.bmin[2] = lt.pos.z - r;
                n.bmax[0] = lt.pos.x + r; n.bmax[1] = lt.pos.y + r; n.bmax[2] = lt.pos.z + r;
                n.power = std::max(0.f, lt.power);
            } else {
                mergeBounds(n, nodes[i + 1], nodes[n.leftOrLight]);
            }
        }
    }
};
