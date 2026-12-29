#include "vulkan_common.hpp"
namespace {
template <typename T>
void read_raw(T *p, size_t count = 1) {
    if (count == 0) return;
    if (!std::cin.read(reinterpret_cast<char *>(p), sizeof(T) * count)) {
        throw std::runtime_error("Truncated GPU scene stream");
    }
}

struct alignas(16) GpuParams {
    float cam_pos_fov[4];
    float cam_fwd_exp[4];
    float cam_right_tm[4];
    float cam_up_look[4];
    float world_rgb_str[4];
    uint32_t dims_spp_bounces[4];
    uint32_t counts_batch[4];
};

struct alignas(16) GpuTri {
    float v0[3];
    uint32_t mat_idx;
    float e1[4];
    float e2[4];
    float n0[4];
    float n1[4];
    float n2[4];
};

struct alignas(16) GpuMat {
    float base_rough[4];
    float emit_metal[4];
    float trans_ior_pad[4];
};

struct alignas(16) GpuLight {
    float pos_kind[4];
    float color_power[4];
    float radius_pad[4];
};

using TriBuild = TriangleBuild<GpuTri>;

float linear_to_srgb(float x) {
    x = std::max(0.f, std::min(1.f, x));
    return x <= 0.0031308f ? x * 12.92f : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f;
}

float tonemap_chan(float x, int mode, float look) {
    x = std::max(0.f, x);
    if (mode == 3) return x; // none
    if (mode == 0) {         // ACES
        return std::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.f, 1.f);
    }
    if (mode == 2) { // Filmic
        return std::clamp(x / (1.f + x), 0.f, 1.f);
    }
    // AgX approximation with look contrast
    float m = std::log2(std::max(1e-6f, x));
    float t = std::clamp((m + 12.47393f) / (4.026069f + 12.47393f), 0.f, 1.f);
    float y = t * t * (3.f - 2.f * t);
    return std::clamp(std::pow(std::max(0.f, y), look), 0.f, 1.f);
}

} // namespace

int main(int argc, char **argv) try {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (argc != 5) throw std::runtime_error("Usage: gpu_photo <spv_path> <width> <height> <spp>");
    const char *spv_path = argv[1];
    uint32_t width = uint32_t(std::stoi(argv[2]));
    uint32_t height = uint32_t(std::stoi(argv[3]));
    uint32_t total_spp = uint32_t(std::stoi(argv[4]));

    char magic[4];
    read_raw(magic, 4);
    uint32_t version = 0;
    read_raw(&version);
    if (std::memcmp(magic, "A3DG", 4) != 0 || version != 1) {
        throw std::runtime_error("Invalid GPU scene header");
    }

    float cam_at[3], cam_look[3], fov, exposure, look_contrast;
    int32_t tonemap_id;
    float world_rgb[3], world_strength;
    read_raw(cam_at, 3);
    read_raw(cam_look, 3);
    read_raw(&fov);
    read_raw(&exposure);
    read_raw(&tonemap_id);
    read_raw(&look_contrast);
    read_raw(world_rgb, 3);
    read_raw(&world_strength);

    uint32_t num_mats = 0, num_lights = 0, num_tris = 0;
    read_raw(&num_mats);
    read_raw(&num_lights);
    read_raw(&num_tris);

    std::vector<GpuMat> mats(std::max(1u, num_mats));
    for (uint32_t i = 0; i < num_mats; ++i) {
        float base[3], rough, metal, trans, ior, emit[3];
        read_raw(base, 3);
        read_raw(&rough);
        read_raw(&metal);
        read_raw(&trans);
        read_raw(&ior);
        read_raw(emit, 3);
        mats[i] = {{base[0], base[1], base[2], rough}, {emit[0], emit[1], emit[2], metal}, {trans, ior, 0.f, 0.f}};
    }

    std::vector<GpuLight> lights(std::max(1u, num_lights));
    for (uint32_t i = 0; i < num_lights; ++i) {
        float kind, pos[3], col[3], power, radius;
        read_raw(&kind);
        read_raw(pos, 3);
        read_raw(col, 3);
        read_raw(&power);
        read_raw(&radius);
        lights[i] = {{pos[0], pos[1], pos[2], kind}, {col[0], col[1], col[2], power}, {radius, 0.f, 0.f, 0.f}};
    }

    std::vector<TriBuild> tri_builds(num_tris);
    for (uint32_t i = 0; i < num_tris; ++i) {
        float v0[3], v1[3], v2[3], n0[3], n1[3], n2[3];
        uint32_t mi = 0;
        read_raw(v0, 3);
        read_raw(v1, 3);
        read_raw(v2, 3);
        read_raw(n0, 3);
        read_raw(n1, 3);
        read_raw(n2, 3);
        read_raw(&mi);
        Vec3 p0{v0[0], v0[1], v0[2]}, p1{v1[0], v1[1], v1[2]}, p2{v2[0], v2[1], v2[2]};
        Vec3 e1 = p1 - p0, e2 = p2 - p0;
        GpuTri gt{};
        gt.v0[0] = p0.x; gt.v0[1] = p0.y; gt.v0[2] = p0.z; gt.mat_idx = mi;
        gt.e1[0] = e1.x; gt.e1[1] = e1.y; gt.e1[2] = e1.z;
        gt.e2[0] = e2.x; gt.e2[1] = e2.y; gt.e2[2] = e2.z;
        gt.n0[0] = n0[0]; gt.n0[1] = n0[1]; gt.n0[2] = n0[2];
        gt.n1[0] = n1[0]; gt.n1[1] = n1[1]; gt.n1[2] = n1[2];
        gt.n2[0] = n2[0]; gt.n2[1] = n2[1]; gt.n2[2] = n2[2];
        Vec3 bmin{std::min({p0.x, p1.x, p2.x}), std::min({p0.y, p1.y, p2.y}), std::min({p0.z, p1.z, p2.z})};
        Vec3 bmax{std::max({p0.x, p1.x, p2.x}), std::max({p0.y, p1.y, p2.y}), std::max({p0.z, p1.z, p2.z})};
        tri_builds[i] = {gt, bmin, bmax, (bmin + bmax) * 0.5f};
    }

    std::vector<BVHNode> bvh_nodes;
    std::vector<GpuTri> ordered_tris;
    if (num_tris > 0) {
        build_bvh(bvh_nodes, tri_builds, ordered_tris, 0, num_tris);
    } else {
        bvh_nodes.push_back({});
        ordered_tris.push_back({});
    }

    auto [instance, phys, device, q_fam, queue] = create_compute_context();

    GpuParams params{};
    auto updateCamera = [&]() {
        // Camera basis (Z-up)
        Vec3 at{cam_at[0], cam_at[1], cam_at[2]};
        Vec3 look{cam_look[0], cam_look[1], cam_look[2]};
        Vec3 fwd = vnorm(look - at, {0.f, 1.f, 0.f});
        Vec3 world_up = std::abs(fwd.z) < 0.99f ? Vec3{0.f, 0.f, 1.f} : Vec3{0.f, 1.f, 0.f};
        Vec3 right = vnorm(vcross(fwd, world_up), {1.f, 0.f, 0.f});
        Vec3 up = vnorm(vcross(right, fwd), {0.f, 0.f, 1.f});


        params.cam_pos_fov[0] = at.x; params.cam_pos_fov[1] = at.y; params.cam_pos_fov[2] = at.z; params.cam_pos_fov[3] = fov;
        params.cam_fwd_exp[0] = fwd.x; params.cam_fwd_exp[1] = fwd.y; params.cam_fwd_exp[2] = fwd.z; params.cam_fwd_exp[3] = exposure;
        params.cam_right_tm[0] = right.x; params.cam_right_tm[1] = right.y; params.cam_right_tm[2] = right.z;
        params.cam_up_look[0] = up.x; params.cam_up_look[1] = up.y; params.cam_up_look[2] = up.z;
    };
    updateCamera();
    params.world_rgb_str[0] = world_rgb[0]; params.world_rgb_str[1] = world_rgb[1]; params.world_rgb_str[2] = world_rgb[2]; params.world_rgb_str[3] = world_strength;
    params.dims_spp_bounces[0] = width; params.dims_spp_bounces[1] = height; params.dims_spp_bounces[3] = 8u;
    params.counts_batch[0] = num_tris; params.counts_batch[1] = uint32_t(mats.size()); params.counts_batch[2] = num_lights;

    size_t num_px = size_t(width) * size_t(height);
    BufferObj b_params = make_ssbo(device, phys, sizeof(GpuParams), &params);
    BufferObj b_bvh = make_ssbo(device, phys, bvh_nodes.size() * sizeof(BVHNode), bvh_nodes.data());
    BufferObj b_tris = make_ssbo(device, phys, ordered_tris.size() * sizeof(GpuTri), ordered_tris.data());
    BufferObj b_mats = make_ssbo(device, phys, mats.size() * sizeof(GpuMat), mats.data());
    BufferObj b_lights = make_ssbo(device, phys, lights.size() * sizeof(GpuLight), lights.data());
    BufferObj b_accum = make_ssbo(device, phys, num_px * sizeof(float) * 4, nullptr);

    // Descriptors & pipeline
    VkDescriptorSetLayoutBinding bindings[6]{};
    for (uint32_t i = 0; i < 6; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 6;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl), "vkCreateDescriptorSetLayout");

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    vk_check(vkCreatePipelineLayout(device, &plci, nullptr, &pl), "vkCreatePipelineLayout");

    auto spv = load_file(spv_path);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size();
    smci.pCode = reinterpret_cast<const uint32_t *>(spv.data());
    VkShaderModule sm = VK_NULL_HANDLE;
    vk_check(vkCreateShaderModule(device, &smci, nullptr, &sm), "vkCreateShaderModule");

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipeline = VK_NULL_HANDLE;
    vk_check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline), "vkCreateComputePipelines");

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    vk_check(vkCreateDescriptorPool(device, &dpci, nullptr, &dp), "vkCreateDescriptorPool");

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    vk_check(vkAllocateDescriptorSets(device, &dsai, &ds), "vkAllocateDescriptorSets");

    rebalance_scene(device, phys, {&b_tris, &b_bvh, &b_mats, &b_lights},
                    (b_accum.local ? b_accum.size : 0) + (b_params.local ? b_params.size : 0));
    VkDescriptorBufferInfo dbis[6] = {
        {b_params.buf, 0, b_params.size}, {b_bvh.buf, 0, b_bvh.size},
        {b_tris.buf, 0, b_tris.size},     {b_mats.buf, 0, b_mats.size},
        {b_lights.buf, 0, b_lights.size}, {b_accum.buf, 0, b_accum.size},
    };
    VkWriteDescriptorSet writes[6]{};
    for (uint32_t i = 0; i < 6; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(device, 6, writes, 0, nullptr);

    VkCommandPoolCreateInfo cmd_pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cmd_pci.queueFamilyIndex = q_fam;
    cmd_pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    vk_check(vkCreateCommandPool(device, &cmd_pci, nullptr, &cmd_pool), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_check(vkAllocateCommandBuffers(device, &cbai, &cmd), "vkAllocateCommandBuffers");

    // A zero initial sample count selects the persistent preview protocol.
    // The scene and Vulkan pipeline remain resident until EOF. Each update
    // carries camera/light state and only changed primitive materials.
    const bool resident = total_spp == 0;
    do {
        if (resident) {
            if (std::cin.peek() == EOF) break;
            read_raw(&total_spp);
            read_raw(cam_at, 3);
            read_raw(cam_look, 3);
            read_raw(&fov);
            read_raw(&exposure);
            updateCamera();
            if (num_lights) {
                read_raw(lights.data(), num_lights);
                write_ssbo(device, b_lights, lights.data(), b_lights.size);
            }
            uint32_t count;
            read_raw(&count);
            for (uint32_t j = 0; j < count; ++j) {
                uint32_t id;
                read_raw(&id);
                read_raw(&mats.at(id));
            }
            if (count) write_ssbo(device, b_mats, mats.data(), b_mats.size);
            read_raw(&count);
            if (count) {
                std::vector<std::array<float, 21>> transforms(mats.size());
                std::vector<bool> changed(mats.size());
                for (uint32_t j = 0; j < count; ++j) {
                    uint32_t id;
                    read_raw(&id);
                    read_raw(transforms.at(id).data(), 21);
                    changed.at(id) = true;
                }
                for (auto &tri : ordered_tris) {
                    if (!changed.at(tri.mat_idx)) continue;
                    auto &m = transforms[tri.mat_idx];
                    auto apply = [&](float *v, bool point, bool normal) {
                        auto *r = m.data() + (normal ? 12 : 0);
                        auto row = [&](int i) {
                            return r[3*i]*v[0] + r[3*i+1]*v[1] + r[3*i+2]*v[2] +
                                   (point ? m[9+i] : 0.f);
                        };
                        Vec3 u{row(0), row(1), row(2)};
                        if (normal) u = vnorm(u);
                        v[0] = u.x; v[1] = u.y; v[2] = u.z;
                    };
                    apply(tri.v0, true, false);
                    apply(tri.e1, false, false);
                    apply(tri.e2, false, false);
                    for (auto *n : {tri.n0, tri.n1, tri.n2}) apply(n, false, true);
                }
                // Children follow parents in build_bvh, so bounds refit bottom-up.
                for (auto it = bvh_nodes.rbegin(); it != bvh_nodes.rend(); ++it) {
                    auto &node = *it;
                    for (int k = 0; k < 3; ++k) {
                        if (node.flags_or_right & LEAF_FLAG) {
                            float lo = 1e30f, hi = -1e30f;
                            for (uint32_t j = 0; j < (node.flags_or_right & ~LEAF_FLAG); ++j) {
                                auto &t = ordered_tris[node.left_or_first + j];
                                float x = t.v0[k];
                                lo = std::min({lo, x, x + t.e1[k], x + t.e2[k]});
                                hi = std::max({hi, x, x + t.e1[k], x + t.e2[k]});
                            }
                            node.bmin[k] = lo;
                            node.bmax[k] = hi;
                        } else {
                            auto &l = bvh_nodes[node.left_or_first], &r = bvh_nodes[node.flags_or_right];
                            node.bmin[k] = std::min(l.bmin[k], r.bmin[k]);
                            node.bmax[k] = std::max(l.bmax[k], r.bmax[k]);
                        }
                    }
                }
                write_ssbo(device, b_tris, ordered_tris.data(), b_tris.size);
                write_ssbo(device, b_bvh, bvh_nodes.data(), b_bvh.size);
            }
        }
        // Progressive SPP chunks prevent TDR timeouts on large renders.
        uint32_t gx = (width + 15u) / 16u;
        uint32_t gy = (height + 15u) / 16u;
        for (uint32_t done = 0; done < total_spp;) {
            uint32_t batch = std::min(16u, total_spp - done);
            params.dims_spp_bounces[2] = batch;
            params.counts_batch[3] = done;
            write_ssbo(device, b_params, &params, sizeof(GpuParams));

            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vk_check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            vkCmdDispatch(cmd, gx, gy, 1);
            vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
            vk_check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
            done += batch;
        }

        // Readback & tonemap to 8-bit RGB
        std::vector<uint8_t> pixels(num_px * 3);
        void *mapped = nullptr;
        vk_check(vkMapMemory(device, b_accum.mem, 0, num_px * sizeof(float) * 4, 0, &mapped), "vkMapMemory readback");
        const float *acc = reinterpret_cast<const float *>(mapped);
        float exp_mul = std::pow(2.f, exposure);
        for (size_t i = 0; i < num_px; ++i) {
            float inv_n = acc[i * 4 + 3] > 0.f ? (1.f / acc[i * 4 + 3]) : 0.f;
            for (int c = 0; c < 3; ++c) {
                float v = acc[i * 4 + c] * inv_n * exp_mul;
                v = tonemap_chan(v, tonemap_id, look_contrast);
                pixels[i * 3 + c] = uint8_t(std::clamp(std::lround(linear_to_srgb(v) * 255.f), 0l, 255l));
            }
        }
        vkUnmapMemory(device, b_accum.mem);

        std::cout.write(reinterpret_cast<const char *>(pixels.data()), pixels.size());
        std::cout.flush();
    } while (resident);
    destroy_ssbo(device, b_params);
    destroy_ssbo(device, b_bvh);
    destroy_ssbo(device, b_tris);
    destroy_ssbo(device, b_mats);
    destroy_ssbo(device, b_lights);
    destroy_ssbo(device, b_accum);
    vkDestroyCommandPool(device, cmd_pool, nullptr);
    vkDestroyDescriptorPool(device, dp, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, sm, nullptr);
    vkDestroyPipelineLayout(device, pl, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
