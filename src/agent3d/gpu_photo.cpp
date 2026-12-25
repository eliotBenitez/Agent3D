// Headless Vulkan 1.1 Compute path tracer host for Agent3D (render.engine = "agent3d_gpu").
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

void vk_check(VkResult res, const char *msg) {
    if (res != VK_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (VkResult=" + std::to_string(int(res)) + ")");
    }
}

template <typename T>
void read_raw(T *p, size_t count = 1) {
    if (count == 0) return;
    if (!std::cin.read(reinterpret_cast<char *>(p), sizeof(T) * count)) {
        throw std::runtime_error("Truncated GPU scene stream");
    }
}

struct Vec3 {
    float x, y, z;
};

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
Vec3 vcross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 vnorm(Vec3 a, Vec3 fallback = {0.f, 0.f, 1.f}) {
    float ln = std::sqrt(vdot(a, a));
    return ln > 1e-12f ? a * (1.f / ln) : fallback;
}
float vcomp(Vec3 a, int ax) { return ax == 0 ? a.x : (ax == 1 ? a.y : a.z); }

struct alignas(16) GpuParams {
    float cam_pos_fov[4];
    float cam_fwd_exp[4];
    float cam_right_tm[4];
    float cam_up_look[4];
    float world_rgb_str[4];
    uint32_t dims_spp_bounces[4];
    uint32_t counts_batch[4];
};

struct alignas(16) BVHNode {
    float bmin[3];
    uint32_t left_or_first;
    float bmax[3];
    uint32_t flags_or_right;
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

struct TriBuild {
    GpuTri tri;
    Vec3 bmin, bmax, ctr;
};

constexpr uint32_t LEAF_FLAG = 0x80000000u;

uint32_t build_bvh(std::vector<BVHNode> &nodes, std::vector<TriBuild> &tris,
                   std::vector<GpuTri> &out_tris, uint32_t start, uint32_t end) {
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    Vec3 cmin{1e30f, 1e30f, 1e30f}, cmax{-1e30f, -1e30f, -1e30f};
    for (uint32_t i = start; i < end; ++i) {
        bmin = {std::min(bmin.x, tris[i].bmin.x), std::min(bmin.y, tris[i].bmin.y), std::min(bmin.z, tris[i].bmin.z)};
        bmax = {std::max(bmax.x, tris[i].bmax.x), std::max(bmax.y, tris[i].bmax.y), std::max(bmax.z, tris[i].bmax.z)};
        cmin = {std::min(cmin.x, tris[i].ctr.x), std::min(cmin.y, tris[i].ctr.y), std::min(cmin.z, tris[i].ctr.z)};
        cmax = {std::max(cmax.x, tris[i].ctr.x), std::max(cmax.y, tris[i].ctr.y), std::max(cmax.z, tris[i].ctr.z)};
    }
    uint32_t node_idx = uint32_t(nodes.size());
    nodes.push_back({});
    uint32_t count = end - start;
    if (count <= 4) {
        uint32_t first = uint32_t(out_tris.size());
        for (uint32_t i = start; i < end; ++i) out_tris.push_back(tris[i].tri);
        nodes[node_idx] = {{bmin.x, bmin.y, bmin.z}, first, {bmax.x, bmax.y, bmax.z}, LEAF_FLAG | count};
        return node_idx;
    }
    Vec3 ext = cmax - cmin;
    int ax = (ext.y > ext.x) ? (ext.z > ext.y ? 2 : 1) : (ext.z > ext.x ? 2 : 0);
    uint32_t mid = (start + end) / 2;
    std::nth_element(tris.begin() + start, tris.begin() + mid, tris.begin() + end,
                     [ax](const TriBuild &a, const TriBuild &b) { return vcomp(a.ctr, ax) < vcomp(b.ctr, ax); });
    uint32_t left = build_bvh(nodes, tris, out_tris, start, mid);
    uint32_t right = build_bvh(nodes, tris, out_tris, mid, end);
    nodes[node_idx] = {{bmin.x, bmin.y, bmin.z}, left, {bmax.x, bmax.y, bmax.z}, right};
    return node_idx;
}

struct BufferObj {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t mask, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((mask & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
    }
    throw std::runtime_error("No suitable Vulkan memory type");
}

BufferObj make_ssbo(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize bytes, const void *src) {
    BufferObj out;
    out.size = std::max<VkDeviceSize>(16, bytes);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = out.size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(dev, &bi, nullptr, &out.buf), "vkCreateBuffer");

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, out.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mem_type(
        phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    vk_check(vkAllocateMemory(dev, &ai, nullptr, &out.mem), "vkAllocateMemory");
    vk_check(vkBindBufferMemory(dev, out.buf, out.mem, 0), "vkBindBufferMemory");

    void *mapped = nullptr;
    vk_check(vkMapMemory(dev, out.mem, 0, out.size, 0, &mapped), "vkMapMemory");
    if (src && bytes > 0) {
        std::memcpy(mapped, src, size_t(bytes));
    } else {
        std::memset(mapped, 0, size_t(out.size));
    }
    vkUnmapMemory(dev, out.mem);
    return out;
}

void write_ssbo(VkDevice dev, const BufferObj &b, const void *src, VkDeviceSize bytes) {
    void *mapped = nullptr;
    vk_check(vkMapMemory(dev, b.mem, 0, bytes, 0, &mapped), "vkMapMemory write");
    std::memcpy(mapped, src, size_t(bytes));
    vkUnmapMemory(dev, b.mem);
}

void destroy_ssbo(VkDevice dev, BufferObj &b) {
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
}

std::vector<char> load_file(const char *path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error(std::string("Cannot open SPIR-V shader: ") + path);
    auto sz = ifs.tellg();
    ifs.seekg(0);
    std::vector<char> data(static_cast<size_t>(sz));
    ifs.read(data.data(), sz);
    return data;
}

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

    // Vulkan initialization
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Agent3D-GPU";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    vk_check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

    uint32_t dev_count = 0;
    vk_check(vkEnumeratePhysicalDevices(instance, &dev_count, nullptr), "vkEnumeratePhysicalDevices");
    if (dev_count == 0) throw std::runtime_error("No Vulkan physical device found");
    std::vector<VkPhysicalDevice> phys_devs(dev_count);
    vk_check(vkEnumeratePhysicalDevices(instance, &dev_count, phys_devs.data()), "vkEnumeratePhysicalDevices list");

    auto score_type = [](VkPhysicalDeviceType t) {
        if (t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 4;
        if (t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return 3;
        if (t == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) return 2;
        return 1;
    };
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t q_fam = 0;
    int best_score = -1;
    std::string dev_name;
    for (auto pd : phys_devs) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);
        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                int sc = score_type(props.deviceType);
                if (sc > best_score) {
                    best_score = sc;
                    phys = pd;
                    q_fam = i;
                    dev_name = props.deviceName;
                }
                break;
            }
        }
    }
    if (phys == VK_NULL_HANDLE) throw std::runtime_error("No Vulkan compute queue available");
    std::cerr << "AGENT3D_GPU_DEVICE: " << dev_name << "\n";

    float q_prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = q_fam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device = VK_NULL_HANDLE;
    vk_check(vkCreateDevice(phys, &dci, nullptr, &device), "vkCreateDevice");

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, q_fam, 0, &queue);

    // Camera basis (Z-up)
    Vec3 at{cam_at[0], cam_at[1], cam_at[2]};
    Vec3 look{cam_look[0], cam_look[1], cam_look[2]};
    Vec3 fwd = vnorm(look - at, {0.f, 1.f, 0.f});
    Vec3 world_up = std::abs(fwd.z) < 0.99f ? Vec3{0.f, 0.f, 1.f} : Vec3{0.f, 1.f, 0.f};
    Vec3 right = vnorm(vcross(fwd, world_up), {1.f, 0.f, 0.f});
    Vec3 up = vnorm(vcross(right, fwd), {0.f, 0.f, 1.f});

    GpuParams params{};
    params.cam_pos_fov[0] = at.x; params.cam_pos_fov[1] = at.y; params.cam_pos_fov[2] = at.z; params.cam_pos_fov[3] = fov;
    params.cam_fwd_exp[0] = fwd.x; params.cam_fwd_exp[1] = fwd.y; params.cam_fwd_exp[2] = fwd.z; params.cam_fwd_exp[3] = exposure;
    params.cam_right_tm[0] = right.x; params.cam_right_tm[1] = right.y; params.cam_right_tm[2] = right.z;
    params.cam_up_look[0] = up.x; params.cam_up_look[1] = up.y; params.cam_up_look[2] = up.z;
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

    std::cout.write(reinterpret_cast<const char *>(pixels.data()), pixels.size());
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
