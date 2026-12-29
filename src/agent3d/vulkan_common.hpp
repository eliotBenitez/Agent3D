#pragma once
#include <array>
// Headless Vulkan 1.1 Compute path tracer host for Agent3D (render.engine = "agent3d_gpu").
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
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

struct alignas(16) BVHNode {
    float bmin[3];
    uint32_t left_or_first;
    float bmax[3];
    uint32_t flags_or_right;
};

template <class GpuTri> struct TriangleBuild {
    GpuTri tri;
    Vec3 bmin, bmax, ctr;
};

constexpr uint32_t LEAF_FLAG = 0x80000000u;

template <class GpuTri>
uint32_t build_bvh(std::vector<BVHNode> &nodes, std::vector<TriangleBuild<GpuTri>> &tris,
                   std::vector<GpuTri> &out_tris, uint32_t start, uint32_t end) {
    Vec3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
    Vec3 cmin{1e30f, 1e30f, 1e30f}, cmax{-1e30f, -1e30f, -1e30f};
    for (uint32_t i = start; i < end; ++i) {
        bmin = {std::min(bmin.x, tris[i].bmin.x), std::min(bmin.y, tris[i].bmin.y),
                std::min(bmin.z, tris[i].bmin.z)};
        bmax = {std::max(bmax.x, tris[i].bmax.x), std::max(bmax.y, tris[i].bmax.y),
                std::max(bmax.z, tris[i].bmax.z)};
        cmin = {std::min(cmin.x, tris[i].ctr.x), std::min(cmin.y, tris[i].ctr.y),
                std::min(cmin.z, tris[i].ctr.z)};
        cmax = {std::max(cmax.x, tris[i].ctr.x), std::max(cmax.y, tris[i].ctr.y),
                std::max(cmax.z, tris[i].ctr.z)};
    }
    uint32_t node_idx = uint32_t(nodes.size());
    nodes.push_back({});
    uint32_t count = end - start;
    if (count <= 4) {
        uint32_t first = uint32_t(out_tris.size());
        for (uint32_t i = start; i < end; ++i)
            out_tris.push_back(tris[i].tri);
        nodes[node_idx] = {
            {bmin.x, bmin.y, bmin.z}, first, {bmax.x, bmax.y, bmax.z}, LEAF_FLAG | count};
        return node_idx;
    }
    Vec3 ext = cmax - cmin;
    int ax = (ext.y > ext.x) ? (ext.z > ext.y ? 2 : 1) : (ext.z > ext.x ? 2 : 0);
    uint32_t mid = (start + end) / 2;
    std::nth_element(tris.begin() + start, tris.begin() + mid, tris.begin() + end,
                     [ax](const TriangleBuild<GpuTri> &a, const TriangleBuild<GpuTri> &b) {
                         return vcomp(a.ctr, ax) < vcomp(b.ctr, ax);
                     });
    uint32_t left = build_bvh(nodes, tris, out_tris, start, mid);
    uint32_t right = build_bvh(nodes, tris, out_tris, mid, end);
    nodes[node_idx] = {{bmin.x, bmin.y, bmin.z}, left, {bmax.x, bmax.y, bmax.z}, right};
    return node_idx;
}

// Explicit indices refer to the unfiltered vkEnumeratePhysicalDevices order.
bool selected_device(uint32_t index, VkPhysicalDeviceType type) {
    const char *selected = std::getenv("AGENT3D_GPU_INDEX");
    if (!selected) return true;
    return index == std::stoul(selected) &&
           (type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
}

void report_device_uuid(VkPhysicalDevice phys) {
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &id;
    vkGetPhysicalDeviceProperties2(phys, &props);
    constexpr char digits[] = "0123456789abcdef";
    std::cerr << "AGENT3D_GPU_UUID: ";
    for (auto v : id.deviceUUID) std::cerr << digits[v >> 4] << digits[v & 15];
    std::cerr << "\n";
}

struct ComputeContext {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    uint32_t family;
    VkQueue queue;
};

ComputeContext create_compute_context(bool hardwareOnly = false) {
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
    for (uint32_t index = 0; index < dev_count; ++index) {
        auto pd = phys_devs[index];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);
        if (hardwareOnly && props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) continue;
        if (!selected_device(index, props.deviceType)) continue;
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
    report_device_uuid(phys);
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

    return {instance, phys, device, q_fam, queue};
}

struct BufferObj {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    bool local = false;
};

uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t mask, VkMemoryPropertyFlags props,
                       VkMemoryPropertyFlags preferred = 0) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t fallback = mp.memoryTypeCount;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        auto flags = mp.memoryTypes[i].propertyFlags;
        if (!(mask & (1u << i)) || (flags & props) != props)
            continue;
        if ((flags & preferred) == preferred)
            return i;
        if (fallback == mp.memoryTypeCount)
            fallback = i;
    }
    if (fallback != mp.memoryTypeCount)
        return fallback;
    throw std::runtime_error("No suitable Vulkan memory type");
}

BufferObj make_ssbo(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize bytes, const void *src,
                    VkMemoryPropertyFlags preferred = 0, bool deviceOnly = false,
                    VkBufferUsageFlags extraUsage = 0, bool hostOnly = false) {
    BufferObj out;
    out.size = std::max<VkDeviceSize>(16, bytes);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = out.size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extraUsage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vk_check(vkCreateBuffer(dev, &bi, nullptr, &out.buf), "vkCreateBuffer");

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, out.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    const auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t hostMask = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const auto &type = mp.memoryTypes[i];
        if (!(mp.memoryHeaps[type.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
            hostMask |= 1u << i;
    }
    try {
        ai.memoryTypeIndex = find_mem_type(phys, mr.memoryTypeBits & (hostOnly ? hostMask : ~0u),
            deviceOnly ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : host, preferred);
        VkResult res = vkAllocateMemory(dev, &ai, nullptr, &out.mem);
        if (!hostOnly && res == VK_ERROR_OUT_OF_DEVICE_MEMORY && (mr.memoryTypeBits & hostMask)) {
            ai.memoryTypeIndex = find_mem_type(phys, mr.memoryTypeBits & hostMask, host);
            res = vkAllocateMemory(dev, &ai, nullptr, &out.mem);
        }
        vk_check(res, "vkAllocateMemory");
        const auto &type = mp.memoryTypes[ai.memoryTypeIndex];
        out.local = (mp.memoryHeaps[type.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        vk_check(vkBindBufferMemory(dev, out.buf, out.mem, 0), "vkBindBufferMemory");
        if (deviceOnly) return out;
        void *mapped = nullptr;
        vk_check(vkMapMemory(dev, out.mem, 0, out.size, 0, &mapped), "vkMapMemory");
        if (src && bytes > 0) std::memcpy(mapped, src, size_t(bytes));
        else std::memset(mapped, 0, size_t(out.size));
        vkUnmapMemory(dev, out.mem);
    } catch (...) {
        vkDestroyBuffer(dev, out.buf, nullptr);
        if (out.mem) vkFreeMemory(dev, out.mem, nullptr);
        throw;
    }
    return out;
}

void write_ssbo(VkDevice dev, const BufferObj &b, const void *src, VkDeviceSize bytes, VkDeviceSize offset = 0) {
    void *mapped = nullptr;
    vk_check(vkMapMemory(dev, b.mem, 0, b.size, 0, &mapped), "vkMapMemory write");
    std::memcpy(static_cast<char *>(mapped) + size_t(offset), src, size_t(bytes));
    vkUnmapMemory(dev, b.mem);
}

void destroy_ssbo(VkDevice dev, BufferObj &b) {
    if (b.buf)
        vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem)
        vkFreeMemory(dev, b.mem, nullptr);
}

// Called only at idle descriptor-update boundaries. Move cold, mappable
// scene buffers to a separate host heap before sacrificing working buffers.
bool rebalance_scene(VkDevice dev, VkPhysicalDevice phys,
                     std::initializer_list<BufferObj *> cold, VkDeviceSize working) {
    uint32_t n = 0;
    vk_check(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr), "Vulkan extensions");
    std::vector<VkExtensionProperties> exts(n);
    vk_check(vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, exts.data()), "Vulkan extensions");
    bool hasBudget = std::any_of(exts.begin(), exts.end(), [](const auto &ext) {
        return !std::strcmp(ext.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    });
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    if (hasBudget) props.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(phys, &props);
    VkDeviceSize capacity = 0, headroom = 0, used = 0;
    bool separate = false;
    const auto &mp = props.memoryProperties;
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        if (mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            capacity += mp.memoryHeaps[i].size;
            if (hasBudget) {
                headroom += budget.heapBudget[i] * 9 / 10;
                used += budget.heapUsage[i];
            }
        } else separate = true;
    }
    if (!separate) return false; // UMA has no distinct spill heap.
    VkDeviceSize limit = capacity * 8 / 10;
    if (const char *mb = std::getenv("AGENT3D_VRAM_MB"))
        limit = std::min<VkDeviceSize>(limit, std::stoull(mb) << 20);
    VkDeviceSize resident = working;
    for (auto *b : cold) if (b->local) resident += b->size;
    VkDeviceSize excess = resident > limit ? resident - limit : 0;
    if (hasBudget && used > headroom) excess = std::max(excess, used - headroom);
    VkDeviceSize moved = 0;
    for (auto *b : cold) {
        if (moved >= excess) break;
        if (!b->local) continue;
        void *ptr = nullptr;
        vk_check(vkMapMemory(dev, b->mem, 0, b->size, 0, &ptr), "map for eviction");
        BufferObj replacement;
        try {
            replacement = make_ssbo(dev, phys, b->size, ptr, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false, 0, true);
        } catch (...) {
            vkUnmapMemory(dev, b->mem);
            throw;
        }
        vkUnmapMemory(dev, b->mem);
        moved += b->size;
        destroy_ssbo(dev, *b);
        *b = replacement;
    }
    if (moved) std::cerr << "AGENT3D_EVICTED_BYTES: " << moved << "\n";
    return moved != 0;
}

std::vector<char> load_file(const char *path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs)
        throw std::runtime_error(std::string("Cannot open SPIR-V shader: ") + path);
    auto sz = ifs.tellg();
    ifs.seekg(0);
    std::vector<char> data(static_cast<size_t>(sz));
    ifs.read(data.data(), sz);
    return data;
}
} // namespace
