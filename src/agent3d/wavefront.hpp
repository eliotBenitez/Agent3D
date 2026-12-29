#pragma once
#include <chrono>
#include <unordered_map>
#include "vulkan_common.hpp"
#include "ray_query.hpp"
#include "gpu_post.hpp"
#include "light_tree.hpp"

// Offset-addressed scalar storage avoids std430 padding of packed vec3 arrays.
// All offsets and strides in the shader are in 32-bit words.
struct GpuData {
    vector<unsigned> words;
    unsigned offset() const { return unsigned(words.size()); }
    template <class T> unsigned append(const T *data, size_t count) {
        static_assert(sizeof(T) % 4 == 0);
        if (count > (UINT32_MAX - words.size()) / (sizeof(T) / 4))
            throw std::runtime_error("Vulkan word offset overflow");
        unsigned start = offset();
        if (count) {
            words.resize(start + count * (sizeof(T) / 4));
            std::memcpy(words.data() + start, data, count * sizeof(T));
        }
        return start;
    }
    template <class T> unsigned add(const T &v) { return append(&v, 1); }
    template <class T> unsigned add(const vector<T> &v) { return append(v.data(), v.size()); }
    unsigned cdf(const vector<double> &values) {
        unsigned start = offset();
        for (double v : values)
            add(float(v));
        return start;
    }
};

struct RayDevice {
    RayQuery rt;
    GpuPost post;
    std::array<unsigned, 14> previousCamera{};
    struct Dispatch {
        unsigned first, count, param0, param1;
    };
    static constexpr unsigned tile = 65536;
    unsigned rayBudget = tile;
    unsigned *completion = nullptr;
    std::array<unsigned, 32> header{};
    struct Triangle {
        vec3 p;
        unsigned object;
        vec3 e;
        unsigned face;
        vec4 f;
    };
    static_assert(sizeof(Triangle) == 48 && sizeof(Photon) == 52);
    static_assert(sizeof(Sky) == 84 && sizeof(vec3) == 12 && sizeof(uvec3) == 12);
    BufferObj nodes, triangles, assets, frame, output;
    unsigned limit;
    vector<unsigned> texOffsets;
    vector<unsigned> protoTriBase;
    vector<uint64_t> builtProtoVersions;
    vector<unsigned> matOffsets;
    unsigned instDataOffset = 0;
    unsigned emissiveObjOffset = 0;
    vector<vector<unsigned>> triangleIds;
    Caustics caustics;
    unsigned hdr, marginal, conditional, lut, filter, linear;
    vector<BVHNode> bvh;
    vector<Triangle> ordered;
    VkInstance instance{};
    VkPhysicalDevice phys{};
    VkDevice device{};
    VkQueue queue{};
    VkDescriptorSetLayout dsl{};
    VkPipelineLayout pl{};
    VkShaderModule sm{};
    struct Variant {
        VkPipeline pipeline{};
        unsigned key = ~0u;
    };
    Variant variants[12]; // 0:beauty 1:diag 2:photon 3:diT 4:diS 5:wfGen 6:wfPrep 7:wfTrace 8:wfShade 9:wfFin 10:giT 11:giS
    enum Feature : unsigned {
        PhotonPass = 1,
        Diagnostic = 2,
        Masked = 4,
        Glass = 8,
        Mist = 16,
        Subsurface = 32,
        Coatings = 64,
        NormalMap = 128,
        Panorama = 256,
        CausticMap = 512,
        Emission = 1024,
        Svgf = 2048,
        RestirTemporal = 4096,
        RestirSpatial = 8192,
        RestirEnabled = 16384,
        AdaptiveEnabled = 32768,
        WfGen = 65536,
        WfPrepare = 131072,
        WfTrace = 262144,
        WfShade = 524288,
        WfFinalize = 1048576,
        RestirGiTemporal = 2097152,
        RestirGiSpatial = 4194304,
        RestirGiEnabled = 8388608
    };
    unsigned features = 0;
    VkDescriptorPool dp{};
    VkDescriptorSet ds{}, dsSpatial{};
    VkCommandPool cmd_pool{};
    VkCommandBuffer cmd{};
    VkQueryPool queryPool{};
    uint32_t queryPoolCount = 0;
    float timestampPeriod = 0.f;
    unsigned analyticCdf = 0;
    float analyticPower = 0.f;
    LightTree lightTree;
    unsigned lightTreeOffset = 0;
    unsigned lightTreeCount = 0;
    vector<Light> prevLights;
    unsigned lightTreeIncrementalUpdates = 0;
    unsigned lightTreeFullRebuilds = 0;

    RayDevice(const Scene &scene, const char *spv_path) {
        // Vulkan initialization
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Agent3D-GPU";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        vk_check(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");

        uint32_t dev_count = 0;
        vk_check(vkEnumeratePhysicalDevices(instance, &dev_count, nullptr),
                 "vkEnumeratePhysicalDevices");
        if (dev_count == 0)
            throw std::runtime_error("No Vulkan physical device found");
        std::vector<VkPhysicalDevice> phys_devs(dev_count);
        vk_check(vkEnumeratePhysicalDevices(instance, &dev_count, phys_devs.data()),
                 "vkEnumeratePhysicalDevices list");

        auto score_type = [](VkPhysicalDeviceType t) {
            if (t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
                return 4;
            if (t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
                return 3;
            if (t == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)
                return 2;
            return 1;
        };
        uint32_t q_fam = 0;
        int best_score = -1;
        std::string dev_name;
        for (uint32_t index = 0; index < dev_count; ++index) {
            auto pd = phys_devs[index];
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(pd, &props);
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
        if (phys == VK_NULL_HANDLE)
            throw std::runtime_error("No Vulkan compute queue available");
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
        rt.configure(phys, dci);
        std::cerr << "AGENT3D_TRAVERSAL: " << (rt.enabled ? "VK_KHR_ray_query" : "compute BVH") << "\n";
        vk_check(vkCreateDevice(phys, &dci, nullptr, &device), "vkCreateDevice");

        vkGetDeviceQueue(device, q_fam, 0, &queue);

        vector<TriangleBuild<Triangle>> build;
        size_t faceCount = 0;
        if (rt.enabled) {
            for (const auto &pr : scene.protos)
                faceCount += pr.faces.size();
        } else {
            for (const auto &mesh : scene.meshes)
                if (!mesh.hidden)
                    faceCount += scene.protos[mesh.protoId].faces.size();
        }
        if (!rt.enabled)
            build.reserve(faceCount);
        ordered.reserve(faceCount);
        if (!rt.enabled)
            bvh.reserve(faceCount);
        auto xyz = [](vec3 a) { return Vec3{a.x, a.y, a.z}; };
        if (rt.enabled) {
            // B02: Store each unique local prototype triangle ONCE in triangles[].
            protoTriBase.assign(scene.protos.size(), 0u);
            triangleIds.assign(scene.protos.size(), {});
            for (unsigned pid = 0; pid < scene.protos.size(); ++pid) {
                const auto &pr = scene.protos[pid];
                protoTriBase[pid] = unsigned(ordered.size());
                triangleIds[pid].resize(pr.faces.size());
                for (unsigned j = 0; j < pr.faces.size(); ++j) {
                    auto f = pr.faces[j];
                    vec3 a = pr.vertices[f.x], b = pr.vertices[f.y], c = pr.vertices[f.z];
                    triangleIds[pid][j] = unsigned(ordered.size());
                    ordered.push_back({a, pid, b - a, j, vec4(c - a, 0)});
                }
            }
        } else {
            triangleIds.assign(scene.meshes.size(), {});
            for (unsigned id = 0; id < scene.meshes.size(); ++id) {
                const auto &m = scene.meshes[id];
                if (m.hidden)
                    continue;
                const auto &pr = scene.protos[m.protoId];
                for (unsigned j = 0; j < pr.faces.size(); ++j) {
                    auto f = pr.faces[j];
                    if (m.detSign < 0.f) std::swap(f.y, f.z);
                    vec3 a = vec3(m.world * vec4(pr.vertices[f.x], 1.f));
                    vec3 b = vec3(m.world * vec4(pr.vertices[f.y], 1.f));
                    vec3 c = vec3(m.world * vec4(pr.vertices[f.z], 1.f));
                    vec3 lo = min(a, min(b, c)), hi = max(a, max(b, c));
                    build.push_back({{a, id, b - a, j, vec4(c - a, 0)},
                                     xyz(lo - 1e-6f),
                                     xyz(hi + 1e-6f),
                                     xyz(.5f * (lo + hi))});
                }
            }
        }
        if (!faceCount)
            throw std::runtime_error("Empty GPU scene");

        if (!rt.enabled)
            build_bvh(bvh, build, ordered, 0, build.size());
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(phys, &props);
        timestampPeriod = props.limits.timestampPeriod;
        {
            uint32_t qf_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
            std::vector<VkQueueFamilyProperties> qfs(qf_count);
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
            if (q_fam < qf_count && qfs[q_fam].timestampValidBits > 0 && timestampPeriod > 0.f) {
                VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qpci.queryCount = 2048;
                if (vkCreateQueryPool(device, &qpci, nullptr, &queryPool) == VK_SUCCESS) {
                    queryPoolCount = 2048;
                } else {
                    qpci.queryCount = 32;
                    if (vkCreateQueryPool(device, &qpci, nullptr, &queryPool) == VK_SUCCESS)
                        queryPoolCount = 32;
                    else
                        queryPool = VK_NULL_HANDLE;
                }
            }
        }
        if (ordered.size() * sizeof(Triangle) > props.limits.maxStorageBufferRange ||
            bvh.size() * sizeof(BVHNode) > props.limits.maxStorageBufferRange)
            throw std::runtime_error("GPU scene exceeds storage buffer range");
        // Preorder traversal: children are contiguous. Store the index past
        // each subtree instead of keeping a private stack for every GPU lane.
        nodes = make_ssbo(device, phys, bvh.size() * sizeof(BVHNode), nullptr);
        if (!rt.enabled)
            uploadNodes();
        triangles = make_ssbo(device, phys, ordered.size() * sizeof(Triangle), ordered.data());
        limit = props.limits.maxStorageBufferRange;
        if (props.limits.maxPerStageDescriptorStorageBuffers < 8)
            throw std::runtime_error("Vulkan path tracing needs eight storage buffers");
        if (!rt.enabled) {
            triangleIds.resize(scene.meshes.size());
            for (unsigned i = 0; i < scene.meshes.size(); ++i)
                triangleIds[i].resize(scene.protos[scene.meshes[i].protoId].faces.size());
            for (unsigned i = 0; i < ordered.size(); ++i)
                triangleIds[ordered[i].object][ordered[i].face] = i;
        }

        GpuData data;
        size_t assetWords = 3400 + scene.panorama.pixels.size() * 3 + scene.envSampler.margCdf.size() +
                            scene.envSampler.condCdf.size();
        for (const auto &texture : scene.textures)
            assetWords += 2 + texture.pixels.size();
        checkSize(assetWords * 4);
        data.words.reserve(assetWords);
        lut = data.append(scene.brdfLut.data, 1024);
        PixelFilter pixelFilter;
        filter = data.append(pixelFilter.offset.data(), pixelFilter.offset.size());
        linear = data.offset();
        for (int i = 0; i < 256; ++i)
            data.add(srgbToLinear(i / 255.f));
        hdr = data.add(scene.panorama.pixels);
        marginal = data.cdf(scene.envSampler.margCdf);
        conditional = data.cdf(scene.envSampler.condCdf);
        for (const auto &t : scene.textures) {
            if (!t.w || !t.h) {
                texOffsets.push_back(0);
                continue;
            }
            // P1.3: Build mipmap pyramid with alpha-coverage preservation for cutout foliage
            unsigned maxDim = std::max<unsigned>(t.w, t.h);
            unsigned numLevels = 1u;
            while ((maxDim >> numLevels) >= 1u && numLevels < 12u)
                ++numLevels;
            bool hasAlphaCutout = false;
            size_t cutCount = 0;
            for (const auto &px : t.pixels) {
                if (px.w < 250) hasAlphaCutout = true;
                if (px.w >= 128) ++cutCount;
            }
            float baseCoverage = t.pixels.empty() ? 1.f : float(cutCount) / float(t.pixels.size());
            vector<vector<u8vec4>> mips(numLevels);
            mips[0] = t.pixels;
            unsigned mw = t.w, mh = t.h;
            for (unsigned lvl = 1; lvl < numLevels; ++lvl) {
                unsigned nw = std::max(1u, mw >> 1u);
                unsigned nh = std::max(1u, mh >> 1u);
                const auto &src = mips[lvl - 1];
                auto &dst = mips[lvl];
                dst.resize(size_t(nw) * size_t(nh));
                for (unsigned y = 0; y < nh; ++y) {
                    for (unsigned x = 0; x < nw; ++x) {
                        unsigned sx0 = std::min(mw - 1u, x * 2u), sx1 = std::min(mw - 1u, x * 2u + 1u);
                        unsigned sy0 = std::min(mh - 1u, y * 2u), sy1 = std::min(mh - 1u, y * 2u + 1u);
                        const u8vec4 p00 = src[size_t(sy0) * mw + sx0];
                        const u8vec4 p10 = src[size_t(sy0) * mw + sx1];
                        const u8vec4 p01 = src[size_t(sy1) * mw + sx0];
                        const u8vec4 p11 = src[size_t(sy1) * mw + sx1];
                        dst[size_t(y) * nw + x] = u8vec4(
                            uint8_t((unsigned(p00.x) + p10.x + p01.x + p11.x + 2u) >> 2u),
                            uint8_t((unsigned(p00.y) + p10.y + p01.y + p11.y + 2u) >> 2u),
                            uint8_t((unsigned(p00.z) + p10.z + p01.z + p11.z + 2u) >> 2u),
                            uint8_t((unsigned(p00.w) + p10.w + p01.w + p11.w + 2u) >> 2u));
                    }
                }
                if (hasAlphaCutout && baseCoverage > 0.02f && baseCoverage < 0.98f) {
                    // Rescale mip alpha softly to preserve foliage cutout coverage
                    float lo = 0.5f, hi = 2.0f;
                    for (int it = 0; it < 6; ++it) {
                        float mid = 0.5f * (lo + hi);
                        size_t pass = 0;
                        for (const auto &px : dst)
                            if (float(px.w) * mid >= 128.f) ++pass;
                        float cov = float(pass) / float(std::max<size_t>(1, dst.size()));
                        if (cov < baseCoverage) lo = mid; else hi = mid;
                    }
                    float scale = 0.5f * (lo + hi);
                    for (auto &px : dst)
                        px.w = uint8_t(clamp(px.w * scale, 0.f, 255.f) + 0.5f);
                }
                mw = nw;
                mh = nh;
            }
            texOffsets.push_back(data.offset());
            data.add(unsigned(t.w));
            data.add(unsigned(t.h));
            data.add(numLevels);
            unsigned offTable = data.offset();
            for (unsigned lvl = 0; lvl < numLevels; ++lvl)
                data.add(0u);
            for (unsigned lvl = 0; lvl < numLevels; ++lvl) {
                data.words[offTable + lvl] = data.offset();
                data.add(mips[lvl]);
            }
        }
        checkSize(data.words.size() * 4);
        assets = make_ssbo(device, phys, data.words.size() * 4, data.words.data());
        output = make_ssbo(device, phys, tile * 51 * 4, nullptr, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        void *mapped;
        vk_check(vkMapMemory(device, output.mem, 0, output.size, 0, &mapped), "Map output");
        completion = static_cast<unsigned *>(mapped);
        VkDescriptorSetLayoutBinding bindings[19]{};
        for (uint32_t i = 0; i < 19; ++i) {
            if (i == 8) {
                bindings[i] = {8, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
                               VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
                continue;
            }
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        if (rt.enabled) {
            dslci.bindingCount = 19;
            dslci.pBindings = bindings;
        } else {
            for (uint32_t i = 8; i < 18; ++i)
                bindings[i] = bindings[i + 1];
            dslci.bindingCount = 18;
            dslci.pBindings = bindings;
        }
        vk_check(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl),
                 "vkCreateDescriptorSetLayout");

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GpuPost::Settings)};
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &range;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        vk_check(vkCreatePipelineLayout(device, &plci, nullptr, &pl), "vkCreatePipelineLayout");

        auto spv = load_file(rt.enabled ? (std::string(spv_path) + ".rt").c_str() : spv_path);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size();
        smci.pCode = reinterpret_cast<const uint32_t *>(spv.data());
        vk_check(vkCreateShaderModule(device, &smci, nullptr, &sm), "vkCreateShaderModule");

        VkDescriptorPoolSize dps[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 80},
                                      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 4;
        dpci.poolSizeCount = rt.enabled ? 2 : 1;
        dpci.pPoolSizes = dps;
        vk_check(vkCreateDescriptorPool(device, &dpci, nullptr, &dp), "vkCreateDescriptorPool");

        VkDescriptorSetLayout layouts[2] = {dsl, dsl};
        VkDescriptorSet sets[2]{};
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dp;
        dsai.descriptorSetCount = 2;
        dsai.pSetLayouts = layouts;
        vk_check(vkAllocateDescriptorSets(device, &dsai, sets), "vkAllocateDescriptorSets");
        ds = sets[0];
        dsSpatial = sets[1];

        VkCommandPoolCreateInfo cmd_pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cmd_pci.queueFamilyIndex = q_fam;
        cmd_pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        vk_check(vkCreateCommandPool(device, &cmd_pci, nullptr, &cmd_pool), "vkCreateCommandPool");

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(device, &cbai, &cmd), "vkAllocateCommandBuffers");
        if (rt.enabled) {
            rt.init(device);
            updateRT(scene);
            VkWriteDescriptorSetAccelerationStructureKHR as{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            as.accelerationStructureCount = 1;
            as.pAccelerationStructures = &rt.tlas.handle;
            VkWriteDescriptorSet writes[2]{};
            for (int k = 0; k < 2; ++k) {
                writes[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as};
                writes[k].dstSet = k ? dsSpatial : ds;
                writes[k].dstBinding = 8;
                writes[k].descriptorCount = 1;
                writes[k].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            }
            vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        }
        post.init(device, phys, dp, dsl, pl, spv_path);
        if (props.limits.maxPerStageDescriptorStorageBuffers < 18) {
            post.wavefront = false;
            post.restirGi = false;
        }
        if (props.limits.maxPerStageDescriptorStorageBuffers < 11) {
            post.restir = false;
            post.adaptive = false;
        }
    }
    void updateRT(const Scene &scene, bool forceTopology = true) {
        // B01/B02: True Multi-BLAS/TLAS directly from deduplicated local ProtoMeshes.
        // ZERO heuristic hashing, FULL 3x4 world transform in TLAS, and TLAS-only
        // updates when only instance transforms or visibility masks change.
        bool versionChanged = (builtProtoVersions.size() != scene.protos.size());
        if (!versionChanged) {
            for (size_t pid = 0; pid < scene.protos.size(); ++pid) {
                if (builtProtoVersions[pid] != scene.protos[pid].version) {
                    versionChanged = true;
                    break;
                }
            }
        }
        bool topoChanged = forceTopology || versionChanged || (rt.protoBlases.size() != scene.protos.size());

        vector<vector<vec3>> protoPoints;
        if (topoChanged) {
            protoPoints.resize(scene.protos.size());
            for (size_t pid = 0; pid < scene.protos.size(); ++pid) {
                const auto &pr = scene.protos[pid];
                auto &pts = protoPoints[pid];
                pts.reserve(pr.faces.size() * 3);
                for (const auto &f : pr.faces) {
                    pts.push_back(pr.vertices[f.x]);
                    pts.push_back(pr.vertices[f.y]);
                    pts.push_back(pr.vertices[f.z]);
                }
            }
            builtProtoVersions.resize(scene.protos.size());
            for (size_t pid = 0; pid < scene.protos.size(); ++pid)
                builtProtoVersions[pid] = scene.protos[pid].version;
        }

        vector<VkAccelerationStructureInstanceKHR> tlasInsts;
        tlasInsts.reserve(scene.meshes.size());
        for (unsigned id = 0; id < scene.meshes.size(); ++id) {
            const auto &m = scene.meshes[id];
            VkAccelerationStructureInstanceKHR inst{};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 4; ++c)
                    inst.transform.matrix[r][c] = m.world[c][r];
            inst.instanceCustomIndex = id;
            inst.mask = m.hidden ? 0x00u : 0xffu;
            inst.instanceShaderBindingTableRecordOffset = m.protoId;
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            tlasInsts.push_back(inst);
        }
        rt.updateInstanced(cmd, queue, topoChanged ? protoPoints : vector<vector<vec3>>(scene.protos.size()),
                           tlasInsts, topoChanged);
    }
    // Topology and primitive IDs are stable across resident transform edits.
    void refit(const Scene &scene) {
        if (rt.enabled) {
            updateRT(scene, false);
            return;
        }
        for (auto &t : ordered) {
            const auto &m = scene.meshes[t.object];
            const auto &pr = scene.protos[m.protoId];
            auto face = pr.faces[t.face];
            if (m.detSign < 0.f) std::swap(face.y, face.z);
            t.p = vec3(m.world * vec4(pr.vertices[face.x], 1.f));
            t.e = vec3(m.world * vec4(pr.vertices[face.y], 1.f)) - t.p;
            t.f = vec4(vec3(m.world * vec4(pr.vertices[face.z], 1.f)) - t.p, 0);
        }
        for (auto it = bvh.rbegin(); it != bvh.rend(); ++it) {
            auto &n = *it;
            if (n.flags_or_right & LEAF_FLAG) {
                vec3 lo(1e30f), hi(-1e30f);
                for (unsigned j = 0; j < (n.flags_or_right & ~LEAF_FLAG); ++j) {
                    auto &t = ordered[n.left_or_first + j];
                    lo = min(lo, t.p + min(vec3(0), min(t.e, vec3(t.f))));
                    hi = max(hi, t.p + max(vec3(0), max(t.e, vec3(t.f))));
                }
                for (int k = 0; k < 3; ++k) {
                    n.bmin[k] = lo[k] - 1e-6f;
                    n.bmax[k] = hi[k] + 1e-6f;
                }
            } else {
                auto &a = bvh[n.left_or_first], &b = bvh[n.flags_or_right];
                for (int k = 0; k < 3; ++k) {
                    n.bmin[k] = min(a.bmin[k], b.bmin[k]);
                    n.bmax[k] = max(a.bmax[k], b.bmax[k]);
                }
            }
        }
        if (!rt.enabled)
            uploadNodes();
        write_ssbo(device, triangles, ordered.data(), triangles.size);
    }

    void uploadNodes() {
        auto threaded = bvh;
        for (size_t i = threaded.size(); i-- > 0;) {
            auto &node = threaded[i];
            if (node.flags_or_right & LEAF_FLAG)
                continue;
            unsigned right = node.flags_or_right;
            auto &child = threaded[right];
            node.left_or_first = child.flags_or_right & LEAF_FLAG ? right + 1 : child.left_or_first;
        }
        write_ssbo(device, nodes, threaded.data(), nodes.size);
    }

    void checkSize(size_t bytes) const {
        if (bytes > limit)
            throw std::runtime_error("Scene exceeds Vulkan storage buffer range");
    }

    void upload(const GpuData &data) {
        size_t bytes = data.words.size() * 4;
        checkSize(bytes);
        bool resized = frame.size < bytes;
        if (resized) {
            destroy_ssbo(device, frame);
            frame = {};
            frame = make_ssbo(device, phys, bytes, data.words.data());
        } else {
            write_ssbo(device, frame, data.words.data(), bytes);
        }
        bool migrated = rebalance_scene(device, phys, {&assets, &triangles, &nodes},
            (frame.local ? frame.size : 0) + (output.local ? output.size : 0));
        if (!resized && !migrated) return;
        VkDescriptorBufferInfo dbis[5] = {{nodes.buf, 0, nodes.size},
                                          {triangles.buf, 0, triangles.size},
                                          {assets.buf, 0, assets.size},
                                          {frame.buf, 0, frame.size},
                                          {output.buf, 0, output.size}};
        VkWriteDescriptorSet writes[10]{};
        for (uint32_t k = 0; k < 2; ++k) {
            for (uint32_t i = 0; i < 5; ++i) {
                auto &wr = writes[k * 5 + i];
                wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wr.dstSet = k ? dsSpatial : ds;
                wr.dstBinding = i;
                wr.descriptorCount = 1;
                wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                wr.pBufferInfo = &dbis[i];
            }
        }
        vkUpdateDescriptorSets(device, 10, writes, 0, nullptr);
    }

    VkPipeline pipelineFor(unsigned slot, bool photon, bool diagnostics) {
        auto &variant = variants[slot];
        unsigned key = features;
        unsigned common = (post.svgf ? Svgf : 0) | (post.restir ? RestirEnabled : 0) |
                          (post.adaptive ? AdaptiveEnabled : 0) |
                          (post.restirGi ? RestirGiEnabled : 0);
        if (photon)
            key |= PhotonPass;
        else if (slot == 3)
            key |= RestirTemporal | common;
        else if (slot == 4)
            key |= RestirSpatial | common;
        else if (slot == 5)
            key |= WfGen | common;
        else if (slot == 6)
            key |= WfPrepare | common;
        else if (slot == 7)
            key |= WfTrace | common;
        else if (slot == 8)
            key |= WfShade | common;
        else if (slot == 9)
            key |= WfFinalize | common;
        else if (slot == 10)
            key |= RestirGiTemporal | common;
        else if (slot == 11)
            key |= RestirGiSpatial | common;
        else
            key |= (diagnostics ? Diagnostic : 0) | common;
        if (variant.key == key)
            return variant.pipeline;
        VkSpecializationMapEntry entry{0, 0, sizeof(key)};
        VkSpecializationInfo spec{1, &entry, sizeof(key), &key};
        VkPipeline pipeline{};
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.stage.pSpecializationInfo = &spec;
        cpci.layout = pl;
        vk_check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline),
                 "vkCreateComputePipelines");

        vkDestroyPipeline(device, variant.pipeline, nullptr);
        variant = {pipeline, key};
        return pipeline;
    }

    VkPipeline pipelineFor(bool photon, bool diagnostics) {
        return pipelineFor(photon ? 2 : diagnostics ? 1 : 0, photon, diagnostics);
    }

    template <class Consume> void run(unsigned count, bool photon, bool diagnostics, Consume consume) {
        VkPipeline pipeline = pipelineFor(photon, diagnostics);
        unsigned chunk = photon ? tile : rayBudget;
        for (unsigned start = 0; start < count;) {
            Dispatch args{start, min(chunk, count - start), 0u, 0u};
            std::fill_n(completion, args.count, 0u);
            vk_check(vkResetCommandBuffer(cmd, 0), "Reset dispatch");
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vk_check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);
            vkCmdDispatch(cmd, (args.count + 63) / 64, 1, 1);
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 1, &barrier, 0, nullptr, 0, nullptr);
            vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
            vk_check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");

            // Never interpret an unfinished tile as pixels (or photon records).
            // Coherent mapping plus the compute-to-host barrier makes this a
            // single sequential check. Retry with less work per dispatch.
            if (std::find(completion, completion + args.count, 0u) != completion + args.count) {
                if (chunk <= 64)
                    throw std::runtime_error("Incomplete Vulkan compute dispatch");
                chunk = max(64u, (chunk / 2) & ~63u);
                continue;
            }
            consume(start, args.count, reinterpret_cast<const float *>(completion + tile));
            start += args.count;
        }
    }

    void updateFrameDescriptors(size_t pixelCountSz, bool useWf, bool useGi) {
        if (post.resident) {
            checkSize(pixelCountSz * 32);
            post.resize(post.source, pixelCountSz * 32, true, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
        if (post.enabled) {
            bool needMotion = post.svgf || post.restir || post.adaptive || useWf;
            post.resize(post.reprojection, needMotion ? pixelCountSz * 32 : 16, true);
            post.resize(post.previous, post.svgf ? pixelCountSz * 32 : 16, true);
            size_t restirBytes = (post.svgf || post.restir || post.adaptive) ? pixelCountSz * 32 : 16;
            post.resize(post.restirA, (post.restir || post.adaptive) ? pixelCountSz * 48 : 16, true);
            post.resize(post.restirB, (post.restir || post.adaptive) ? pixelCountSz * 48 : 16, true);
            post.resize(post.restirDirect, restirBytes, true, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            if (useWf) {
                checkSize(pixelCountSz * 160);
                post.resize(post.wfPaths, pixelCountSz * 160, true);
                post.resize(post.wfHits, pixelCountSz * 32, true);
                post.resize(post.wfQueues, pixelCountSz * 12, true);
            } else {
                post.resize(post.wfPaths, 16, true);
                post.resize(post.wfHits, 16, true);
                post.resize(post.wfQueues, 16, true);
            }
            post.resize(post.wfControl, 64, true, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
            size_t giBytes = useGi ? pixelCountSz * 64 : 16;
            post.resize(post.giResA, giBytes, true);
            post.resize(post.giResB, giBytes, true);
            post.resize(post.giResInit, giBytes, true);
        }
        auto &target = post.resident ? post.source : output;
        auto &motion = post.enabled ? post.reprojection : output;
        auto &direct = (post.enabled && (post.svgf || post.restir || post.adaptive)) ? post.restirDirect : output;
        auto &resPrev = (post.enabled && post.restir) ? post.restirB : output;
        auto &resCurr = (post.enabled && post.restir) ? post.restirA : output;
        auto &prevHist = (post.enabled && post.svgf) ? post.previous : output;
        auto &wfP = post.enabled ? post.wfPaths : output;
        auto &wfH = post.enabled ? post.wfHits : output;
        auto &wfQ = post.enabled ? post.wfQueues : output;
        auto &wfC = post.enabled ? post.wfControl : output;
        auto &giPrev = post.enabled ? post.giResB : output;
        auto &giCurr = post.enabled ? post.giResA : output;
        auto &giInit = post.enabled ? post.giResInit : output;
        const uint32_t extBindings[13] = {5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
        VkDescriptorBufferInfo dsInfos[13] = {
            {target.buf, 0, target.size},
            {motion.buf, 0, motion.size},
            {direct.buf, 0, direct.size},
            {resPrev.buf, 0, resPrev.size},
            {resCurr.buf, 0, resCurr.size},
            {prevHist.buf, 0, prevHist.size},
            {wfP.buf, 0, wfP.size},
            {wfH.buf, 0, wfH.size},
            {wfQ.buf, 0, wfQ.size},
            {wfC.buf, 0, wfC.size},
            {giPrev.buf, 0, giPrev.size},
            {giCurr.buf, 0, giCurr.size},
            {giInit.buf, 0, giInit.size},
        };
        VkWriteDescriptorSet dsWrites[13]{};
        for (int k = 0; k < 13; ++k) {
            dsWrites[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            dsWrites[k].dstSet = ds;
            dsWrites[k].dstBinding = extBindings[k];
            dsWrites[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            dsWrites[k].descriptorCount = 1;
            dsWrites[k].pBufferInfo = &dsInfos[k];
        }
        vkUpdateDescriptorSets(device, 13, dsWrites, 0, nullptr);
        if (post.svgf || post.restir || post.adaptive || useGi) {
            VkDescriptorBufferInfo spInfos[13];
            std::copy_n(dsInfos, 13, spInfos);
            spInfos[3] = {resCurr.buf, 0, resCurr.size}; // binding 9 = Pass 1 output (restirA)
            spInfos[4] = {resPrev.buf, 0, resPrev.size}; // binding 10 = Pass 2 output (restirB)
            spInfos[10] = {giCurr.buf, 0, giCurr.size};  // binding 16 = GI Pass 1 output (giResA)
            spInfos[11] = {giPrev.buf, 0, giPrev.size};  // binding 17 = GI Pass 2 output (giResB)
            VkWriteDescriptorSet spWrites[13]{};
            for (int k = 0; k < 13; ++k) {
                spWrites[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                spWrites[k].dstSet = dsSpatial;
                spWrites[k].dstBinding = extBindings[k];
                spWrites[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                spWrites[k].descriptorCount = 1;
                spWrites[k].pBufferInfo = &spInfos[k];
            }
            vkUpdateDescriptorSets(device, 13, spWrites, 0, nullptr);
        }
    }

    void renderWavefront(const Scene &scene, int w, int h, int spp, bool useGi) {
        unsigned pixelCount = unsigned(w) * unsigned(h);
        // Single command buffer for the entire frame: zero intermediate vkQueueWaitIdle.
        post.preparePost(scene, w, h);
        VkPipeline pDiT = (post.svgf || post.restir || post.adaptive) ? pipelineFor(3, false, false) : VK_NULL_HANDLE;
        VkPipeline pDiS = post.restir ? pipelineFor(4, false, false) : VK_NULL_HANDLE;
        VkPipeline pWfGen = pipelineFor(5, false, false);
        VkPipeline pWfPrep = pipelineFor(6, false, false);
        VkPipeline pWfTrace = pipelineFor(7, false, false);
        VkPipeline pWfShade = pipelineFor(8, false, false);
        VkPipeline pWfFin = pipelineFor(9, false, false);
        VkPipeline pGiT = useGi ? pipelineFor(10, false, false) : VK_NULL_HANDLE;
        VkPipeline pGiS = useGi ? pipelineFor(11, false, false) : VK_NULL_HANDLE;

        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        VkMemoryBarrier indirectBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        indirectBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        indirectBarrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        vk_check(vkResetCommandBuffer(cmd, 0), "Reset wavefront frame");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk_check(vkBeginCommandBuffer(cmd, &bi), "Begin wavefront frame");
        if (queryPool)
            vkCmdResetQueryPool(cmd, queryPool, 0, queryPoolCount);

        uint32_t nextQ = 8;
        auto allocPair = [&]() -> uint32_t {
            if (!queryPool || nextQ + 2 > queryPoolCount) return 0u;
            uint32_t q = nextQ;
            nextQ += 2;
            return q;
        };
        struct Span { uint32_t q; int kind; }; // 0=gen 1=prep 2=trace 3=shade 4=fin
        vector<Span> wfSpans;
        wfSpans.reserve(size_t(spp) * 24 + 4);

        auto writeTs = [&](uint32_t slot, VkPipelineStageFlagBits stage) {
            if (queryPool && slot < queryPoolCount)
                vkCmdWriteTimestamp(cmd, stage, queryPool, slot);
        };
        auto cBarrier = [&]() {
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0,
                                 nullptr, 0, nullptr);
        };
        auto indBarrier = [&]() {
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &indirectBarrier, 0, nullptr, 0, nullptr);
        };

        // 1. ReSTIR DI / primary G-buffer & motion vector pass
        writeTs(0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        if (pDiT) {
            Dispatch args{0, pixelCount, 0, 0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDiT);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);
            vkCmdDispatch(cmd, (pixelCount + 63u) / 64u, 1, 1);
            cBarrier();
            if (pDiS) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pDiS);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsSpatial, 0, nullptr);
                vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);
                vkCmdDispatch(cmd, (pixelCount + 63u) / 64u, 1, 1);
                cBarrier();
            }
        }
        writeTs(1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

        // 2. Wavefront Path Tracing (indirect dispatch + 2-sided material bucketing)
        writeTs(2, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        unsigned maxBounces = (features & Glass) ? 10u : 6u;
        unsigned groupsPix = (pixelCount + 63u) / 64u;
        for (unsigned sIdx = 0; sIdx < unsigned(spp); ++sIdx) {
            uint32_t qGen = allocPair();
            if (qGen) writeTs(qGen, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            Dispatch genArgs{0, pixelCount, sIdx, unsigned(spp)};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWfGen);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(genArgs), &genArgs);
            vkCmdDispatch(cmd, groupsPix, 1, 1);
            cBarrier();
            if (qGen) { writeTs(qGen + 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); wfSpans.push_back({qGen, 0}); }

            uint32_t qP0 = allocPair();
            if (qP0) writeTs(qP0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
            Dispatch prep0{0, pixelCount, 0, 0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWfPrep);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prep0), &prep0);
            vkCmdDispatch(cmd, 1, 1, 1);
            indBarrier();
            if (qP0) { writeTs(qP0 + 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); wfSpans.push_back({qP0, 1}); }

            for (unsigned b = 0; b < maxBounces; ++b) {
                uint32_t qTr = allocPair();
                if (qTr) writeTs(qTr, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                Dispatch tArgs{0, pixelCount, b & 1u, sIdx};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWfTrace);
                vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tArgs), &tArgs);
                vkCmdDispatchIndirect(cmd, post.wfControl.buf, 0);
                cBarrier();
                if (qTr) { writeTs(qTr + 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); wfSpans.push_back({qTr, 2}); }

                uint32_t qP1 = allocPair();
                if (qP1) writeTs(qP1, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                Dispatch prep1{0, pixelCount, 1, 0};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWfPrep);
                vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prep1), &prep1);
                vkCmdDispatch(cmd, 1, 1, 1);
                indBarrier();
                if (qP1) { writeTs(qP1 + 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); wfSpans.push_back({qP1, 1}); }

                uint32_t qSh = allocPair();
                if (qSh) writeTs(qSh, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                Dispatch sArgs{0, pixelCount, b & 1u, sIdx};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWfShade);
                vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sArgs), &sArgs);
                vkCmdDispatchIndirect(cmd, post.wfControl.buf, 0);
                cBarrier();
                if (qSh) { writeTs(qSh + 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); wfSpans.push_back({qSh, 3}); }

                uint32_t qP2 = allocPair();
                if (qP2) writeTs(qP2, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWfPrep);
                vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prep0), &prep0);
                vkCmdDispatch(cmd, 1, 1, 1);
                indBarrier();
                if (qP2) { writeTs(qP2 + 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); wfSpans.push_back({qP2, 1}); }
            }
        }
        uint32_t qFin = allocPair();
        if (qFin) writeTs(qFin, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        Dispatch finArgs{0, pixelCount, unsigned(spp), 0};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pWfFin);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(finArgs), &finArgs);
        vkCmdDispatch(cmd, groupsPix, 1, 1);
        cBarrier();
        if (qFin) { writeTs(qFin + 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); wfSpans.push_back({qFin, 4}); }
        writeTs(3, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

        // 3. ReSTIR GI (temporal + spatial)
        writeTs(4, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
        if (useGi) {
            Dispatch giArgs{0, pixelCount, 0, 0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pGiT);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(giArgs), &giArgs);
            vkCmdDispatch(cmd, groupsPix, 1, 1);
            cBarrier();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pGiS);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsSpatial, 0, nullptr);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(giArgs), &giArgs);
            vkCmdDispatch(cmd, groupsPix, 1, 1);
            cBarrier();
        }
        writeTs(5, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);

        // 4. Postprocess (SVGF / bloom / tonemap) in the same submission
        if (post.rawHdrDump || post.statsDump) {
            // Optional diagnostic dump reads raw linear HDR & spp BEFORE SVGF/tonemap without disabling Wavefront!
            vk_check(vkEndCommandBuffer(cmd), "End wavefront frame (pre-post)");
            VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si0.commandBufferCount = 1;
            si0.pCommandBuffers = &cmd;
            vk_check(vkQueueSubmit(queue, 1, &si0, VK_NULL_HANDLE), "Submit wavefront frame (pre-post)");
            vk_check(vkQueueWaitIdle(queue), "Wait wavefront frame (pre-post)");
            post.dumpWavefrontDiagnostics(cmd, queue, w, h, spp);
            vk_check(vkResetCommandBuffer(cmd, 0), "Reset post frame");
            VkCommandBufferBeginInfo biPost{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vk_check(vkBeginCommandBuffer(cmd, &biPost), "Begin post frame");
            post.recordPost(cmd, pl, scene, w, h, spp, queryPool, 6, false);
            vk_check(vkEndCommandBuffer(cmd), "End post frame");
            VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si1.commandBufferCount = 1;
            si1.pCommandBuffers = &cmd;
            vk_check(vkQueueSubmit(queue, 1, &si1, VK_NULL_HANDLE), "Submit post frame");
            vk_check(vkQueueWaitIdle(queue), "Wait post frame");
        } else {
            post.recordPost(cmd, pl, scene, w, h, spp, queryPool, 6, false);
            vk_check(vkEndCommandBuffer(cmd), "End wavefront frame");
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "Submit wavefront frame");
            vk_check(vkQueueWaitIdle(queue), "Wait wavefront frame");
        }
        post.postRecorded = true;
        if (queryPool && timestampPeriod > 0.f) {
            vector<uint64_t> ts(nextQ, 0);
            if (vkGetQueryPoolResults(device, queryPool, 0, nextQ, ts.size() * sizeof(uint64_t),
                                      ts.data(), sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                double toMs = double(timestampPeriod) * 1e-6;
                post.profile.restirDiMs = float(double(ts[1] - ts[0]) * toMs);
                float wfTotal = float(double(ts[3] - ts[2]) * toMs);
                post.profile.wfTotalMs = wfTotal;
                double acc[5]{};
                for (const auto &sp : wfSpans) {
                    if (ts[sp.q + 1] > ts[sp.q])
                        acc[sp.kind] += double(ts[sp.q + 1] - ts[sp.q]) * toMs;
                }
                post.profile.wfGenMs = float(acc[0]);
                post.profile.wfPrepMs = float(acc[1]);
                post.profile.wfTraceMs = float(acc[2]);
                post.profile.wfShadeMs = float(acc[3]);
                post.profile.wfFinMs = float(acc[4]);
                double accounted = acc[0] + acc[1] + acc[2] + acc[3] + acc[4];
                post.profile.wfUnaccountedMs = float(std::max(0.0, double(wfTotal) - accounted));
                post.profile.restirGiMs = float(double(ts[5] - ts[4]) * toMs);
                post.profile.postMs = float(double(ts[7] - ts[6]) * toMs);
                post.profile.totalMs = post.profile.restirDiMs + wfTotal +
                                       post.profile.restirGiMs + post.profile.postMs;
                post.profile.valid = true;
            }
        }
    }

    void render(const Scene &scene, int width, int height, int left, int top, int w, int h, int spp,
                vec3 front, vec3 right, vec3 up, float scale, float orthoScale, float focus, bool dirty,
                bool changed, vector<vec3> &color, vector<vec3> &albedo, vector<vec3> &normal,
                vector<float> &alpha, vector<Passes> &passes) {
        GpuData data;
        // Header shared with rays.comp. Fields 0..31 are frame parameters and offsets.
        data.words.assign(header.begin(), header.end());
        auto &u = data.words;
        u[0] = width;
        u[1] = height;
        u[2] = left;
        u[3] = top;
        u[4] = w;
        u[5] = spp;
        u[29] = bvh.size();
        u[30] = post.resident;
        u[31] = post.svgf ? post.sequence - 1 : 0;
        size_t pixelCountSz = size_t(w) * size_t(h);
        bool useWf = post.wavefront && post.resident && passes.empty();
        bool useGi = useWf && post.restirGi;
        post.usedWavefront = useWf;
        post.usedRestirGi = useGi;
        updateFrameDescriptors(pixelCountSz, useWf, useGi);
        // Bound worst-case dispatch duration even on high-spp renders.
        rayBudget = clamp((131072u / unsigned(spp)) & ~63u, 64u, tile);
        u[6] = scene.renderCfg.tonemap;
        u[7] = scene.renderCfg.volumeBounces;
        u[8] = lut;
        u[9] = filter;
        u[10] = linear;
        u[11] = hdr;
        u[12] = marginal;
        u[13] = conditional;
        u[14] = scene.envSampler.w;
        u[15] = scene.envSampler.h;
        data.add(scene.camera.eye);
        data.add(front);
        data.add(right);
        data.add(up); // 32..43
        data.add(scale);
        data.add(orthoScale);
        data.add(focus);
        data.add(scene.camera.aperture);
        data.add(scene.sky);                           // 48..68
        data.add(float(scene.envSampler.totalWeight)); // 69
        data.add(float(scene.emissive.totalWeight));
        // Words 71..84 hold the previous eye, basis and projection scales.
        if (post.sequence <= 1)
            std::copy_n(u.begin() + 32, 14, previousCamera.begin());
        data.append(previousCamera.data(), previousCamera.size());
        std::copy_n(u.begin() + 32, 14, previousCamera.begin());
        post.profile = {};
        data.add(unsigned(post.moved)); // 85, ignore stale deltas on camera-only edits
        data.add(unsigned(post.sequence > 1)); // 86: historyValid
        data.add(unsigned(h)); // 87: crop height
        data.add(analyticCdf); // 88: power-weighted analytic light CDF offset
        data.add(analyticPower); // 89: total analytic light power
        data.add(lightTreeOffset); // 90: Light BVH nodes offset (in 32-bit words)
        data.add(lightTreeCount); // 91: Light BVH node count
        data.add(scene.renderCfg.sampleSeed); // 92: A01 sample seed
        data.add(instDataOffset); // 93: B02 per-instance transform table offset
        data.add(emissiveObjOffset); // 94: B02 per-emissive-triangle instId offset
        data.add(unsigned(rt.enabled ? 1u : 0u)); // 95: rtInstanced flag
        data.add(scene.renderCfg.timeSec); // 96: animated time_sec
        data.add(post.debugFlags); // 97: A03/A04 isolation flags
        if (dirty || changed) {
            // Previous photon offsets are invalid after any material repack.
            std::fill(u.begin() + 22, u.begin() + 29, 0u);
            packScene(scene, data, spp, dirty);
            u[88] = analyticCdf;
            std::memcpy(&u[89], &analyticPower, sizeof(float));
            u[90] = lightTreeOffset;
            u[91] = lightTreeCount;
            u[92] = scene.renderCfg.sampleSeed;
            u[93] = instDataOffset;
            u[94] = emissiveObjOffset;
            u[95] = unsigned(rt.enabled ? 1u : 0u);
            std::memcpy(&u[96], &scene.renderCfg.timeSec, sizeof(float));
            std::copy_n(u.begin(), header.size(), header.begin());
            upload(data);
        } else {
            // Camera-only or rigid-move updates reuse geometry, materials and the photon map.
            write_ssbo(device, frame, u.data(), u.size() * sizeof(unsigned));
            if (post.moved && rt.enabled && instDataOffset && matOffsets.size() == scene.meshes.size()) {
                for (unsigned id = 0; id < scene.meshes.size(); ++id) {
                    const Mesh &m = scene.meshes[id];
                    if (!m.transformed) continue;
                    unsigned rec[28]{};
                    auto putf = [&](int i, float v) { std::memcpy(&rec[i], &v, sizeof(float)); };
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 4; ++c)
                            putf(r * 4 + c, m.world[c][r]);
                    for (int c = 0; c < 3; ++c)
                        for (int r = 0; r < 3; ++r)
                            putf(12 + c * 4 + r, m.normalMat[c][r]);
                    putf(15, m.detSign);
                    rec[24] = protoTriBase[m.protoId];
                    rec[25] = m.protoId;
                    rec[26] = m.logicalId;
                    write_ssbo(device, frame, rec, sizeof(rec), size_t(instDataOffset + id * 28u) * 4);
                    if (matOffsets[id]) {
                        unsigned tr = 1u;
                        write_ssbo(device, frame, &tr, 4, size_t(matOffsets[id] + 44u) * 4);
                        write_ssbo(device, frame, &m.toPrevious, sizeof(mat4), size_t(matOffsets[id] + 45u) * 4);
                    }
                }
            }
        }
        unsigned pixelCount = unsigned(w) * unsigned(h);
        if (useWf) {
            renderWavefront(scene, w, h, spp, useGi);
            return;
        }
        if (post.restir || post.adaptive) {
            VkPipeline pTemporal = pipelineFor(3, false, false);
            VkPipeline pSpatial = post.restir ? pipelineFor(4, false, false) : VK_NULL_HANDLE;
            Dispatch args{0, pixelCount, 0, 0};
            vk_check(vkResetCommandBuffer(cmd, 0), "Reset ReSTIR dispatch");
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vk_check(vkBeginCommandBuffer(cmd, &bi), "Begin ReSTIR");
            if (queryPool) {
                vkCmdResetQueryPool(cmd, queryPool, 0, 2);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, 0);
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pTemporal);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);
            vkCmdDispatch(cmd, (pixelCount + 63u) / 64u, 1, 1);
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr,
                                 0, nullptr);
            if (post.restir) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pSpatial);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsSpatial, 0,
                                        nullptr);
                vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(args), &args);
                vkCmdDispatch(cmd, (pixelCount + 63u) / 64u, 1, 1);
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0,
                                     nullptr, 0, nullptr);
            }
            if (queryPool)
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, 1);
            vk_check(vkEndCommandBuffer(cmd), "End ReSTIR");
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "Submit ReSTIR");
            vk_check(vkQueueWaitIdle(queue), "Wait ReSTIR");
            if (queryPool && timestampPeriod > 0.f) {
                uint64_t ts[2]{};
                if (vkGetQueryPoolResults(device, queryPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
                    post.profile.restirDiMs = float(double(ts[1] - ts[0]) * double(timestampPeriod) * 1e-6);
            }
        }
        bool tiled = post.resident && passes.empty() && (post.restir || post.adaptive);
        unsigned dispatchCount =
            tiled ? ((unsigned(w) + 7u) / 8u) * ((unsigned(h) + 7u) / 8u) * 64u : pixelCount;
        unsigned stride = passes.empty() ? 10 : 50;
        auto tTrace0 = std::chrono::steady_clock::now();
        run(dispatchCount, false, !passes.empty(), [&](unsigned start, unsigned count, const float *src) {
            if (post.resident) {
                if (!passes.empty())
                    std::memcpy(passes.data() + start, src, count * sizeof(Passes));
                return;
            }
            for (unsigned i = start; i < start + count; ++i, src += stride) {
                std::memcpy(&color[i], src, 12);
                std::memcpy(&albedo[i], src + 3, 12);
                std::memcpy(&normal[i], src + 6, 12);
                if (!alpha.empty())
                    alpha[i] = src[9];
                if (!passes.empty())
                    std::memcpy(&passes[i], src + 10, sizeof(Passes));
            }
        });
        auto tTrace1 = std::chrono::steady_clock::now();
        post.profile.wfTraceMs =
            std::chrono::duration<float, std::milli>(tTrace1 - tTrace0).count();
    }

    void packScene(const Scene &scene, GpuData &data, int spp, bool dirty) {
        auto &u = data.words;
        u[16] = data.add(scene.lights);
        u[17] = scene.lights.size();
        {
            double totalP = 0.0;
            for (const auto &lt : scene.lights)
                totalP += std::max(0.0, double(lt.power));
            analyticPower = float(totalP);
            vector<double> aCdf;
            aCdf.reserve(scene.lights.size() + 1);
            aCdf.push_back(0.0);
            double acc = 0.0;
            double nLights = double(std::max<size_t>(1, scene.lights.size()));
            for (const auto &lt : scene.lights) {
                double pw = totalP > 0.0 ? (0.8 * std::max(0.0, double(lt.power)) / totalP + 0.2 / nLights)
                                         : (1.0 / nLights);
                acc += pw;
                aCdf.push_back(acc);
            }
            if (!aCdf.empty())
                aCdf.back() = 1.0;
            analyticCdf = data.cdf(aCdf);
        }
        // P1.7: Incremental O(log N) LightTree update when a small subset of lights changed
        if (prevLights.empty() || prevLights.size() != scene.lights.size() ||
            (!scene.lights.empty() && lightTree.nodes.empty())) {
            lightTree.build(scene.lights);
            lightTreeFullRebuilds++;
        } else {
            vector<uint32_t> changedIdx;
            bool topologyChanged = false;
            for (uint32_t li = 0; li < uint32_t(scene.lights.size()); ++li) {
                if (std::memcmp(&prevLights[li], &scene.lights[li], sizeof(Light)) != 0) {
                    bool wasActive = prevLights[li].power > 0.f;
                    bool isActive = scene.lights[li].power > 0.f;
                    if (wasActive != isActive)
                        topologyChanged = true;
                    changedIdx.push_back(li);
                }
            }
            if (topologyChanged || changedIdx.size() > std::max<size_t>(8, scene.lights.size() / 8)) {
                lightTree.build(scene.lights);
                lightTreeFullRebuilds++;
            } else if (!changedIdx.empty()) {
                for (uint32_t li : changedIdx)
                    lightTree.updateLight(li, scene.lights);
                lightTreeIncrementalUpdates++;
            }
        }
        prevLights = scene.lights;
        lightTreeCount = unsigned(lightTree.nodes.size());
        lightTreeOffset = lightTreeCount ? data.add(lightTree.nodes) : 0u;
        u[18] = data.cdf(scene.emissive.cdf);
        u[19] = scene.emissive.tris.size();
        u[20] = data.offset();
        for (auto &t : scene.emissive.tris)
            data.add(rt.enabled ? triangleIds[scene.meshes[t.geom].protoId][t.prim]
                                : triangleIds[t.geom][t.prim]);
        if (rt.enabled && !scene.emissive.tris.empty()) {
            emissiveObjOffset = data.offset();
            for (auto &t : scene.emissive.tris)
                data.add(t.geom);
        } else {
            emissiveObjOffset = 0u;
        }

        // B02: Upload deduplicated local prototype index/UV/normal arrays ONCE per proto!
        vector<unsigned> pFaceOff(scene.protos.size(), 0u);
        vector<unsigned> pUvOff(scene.protos.size(), 0u);
        vector<unsigned> pNormOff(scene.protos.size(), 0u);
        if (rt.enabled) {
            for (unsigned pid = 0; pid < scene.protos.size(); ++pid) {
                const auto &pr = scene.protos[pid];
                pFaceOff[pid] = data.add(pr.faces);
                pUvOff[pid] = pr.texcoords.empty() ? 0u : data.add(pr.texcoords);
                pNormOff[pid] = pr.normals.empty() ? 0u : data.add(pr.normals);
            }
            instDataOffset = data.offset();
            for (unsigned id = 0; id < scene.meshes.size(); ++id) {
                const Mesh &m = scene.meshes[id];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 4; ++c)
                        data.add(m.world[c][r]);
                for (int c = 0; c < 3; ++c) {
                    data.add(m.normalMat[c][0]);
                    data.add(m.normalMat[c][1]);
                    data.add(m.normalMat[c][2]);
                    data.add(c == 0 ? m.detSign : 0.f);
                }
                data.add(protoTriBase[m.protoId]);
                data.add(m.protoId);
                data.add(m.logicalId);
                data.add(0u);
            }
        } else {
            instDataOffset = 0u;
        }

        features = 0;
        if (scene.sky.density > 0)
            features |= Mist;
        if (scene.envSampler.valid())
            features |= Panorama;
        if (scene.emissive.valid())
            features |= Emission;
        u[21] = data.offset();
        u.resize(u.size() + scene.meshes.size());
        matOffsets.assign(scene.meshes.size(), 0u);
        for (unsigned id = 0; id < scene.meshes.size(); ++id) {
            const Mesh &m = scene.meshes[id];
            if (m.hidden && !rt.enabled)
                continue;
            if (m.cutoff >= 0)
                features |= Masked;
            if (m.transmission > 0 || m.viewExponent)
                features |= Glass;
            if (m.layers.subsurface || m.viewExponent)
                features |= Subsurface;
            if (m.layers.layered() || m.viewExponent)
                features |= Coatings;
            if (m.normal->w)
                features |= NormalMap;
            unsigned faces = 0u, uv = 0u, normals = 0u;
            if (rt.enabled) {
                faces = pFaceOff[m.protoId];
                uv = pUvOff[m.protoId];
                normals = pNormOff[m.protoId];
            } else {
                const auto &pr = scene.protos[m.protoId];
                auto wf = pr.faces;
                if (m.detSign < 0.f)
                    for (auto &f : wf) std::swap(f.y, f.z);
                faces = data.add(wf);
                uv = pr.texcoords.empty() ? 0u : data.add(pr.texcoords);
                if (!pr.normals.empty()) {
                    vector<vec3> wn(pr.normals.size());
                    for (size_t k = 0; k < pr.normals.size(); ++k)
                        wn[k] = unit(m.normalMat * pr.normals[k], vec3(0));
                    normals = data.add(wn);
                }
            }
            matOffsets[id] = data.offset();
            u[u[21] + id] = matOffsets[id];
            data.add(m.tint);
            data.add(m.cutoff);
            data.add(m.rough);
            data.add(m.metal);
            data.add(m.normalScale);
            data.add(m.transmission);
            data.add(m.ior);
            data.add(m.ripple);
            data.add(m.absorption);
            data.add(m.emission);
            data.add(m.layers); // 11..25
            data.add(m.viewExponent);
            data.add(faces);
            data.add(uv);
            data.add(normals);
            auto texture = [&](const Texture *t) { data.add(texOffsets[t - scene.textures.data()]); };
            texture(m.base);
            texture(m.normal);
            texture(m.orm);
            for (auto *t : m.layerMaps)
                texture(t);
            data.add(unsigned(m.transformed)); // material + 44
            data.add(m.toPrevious); // always allocate 16 words for fast rigid-move updates
        }
        if (dirty) {
            u[88] = analyticCdf;
            std::memcpy(&u[89], &analyticPower, sizeof(float));
            u[90] = lightTreeOffset;
            u[91] = lightTreeCount;
            u[92] = scene.renderCfg.sampleSeed;
            u[93] = instDataOffset;
            u[94] = emissiveObjOffset;
            u[95] = unsigned(rt.enabled ? 1u : 0u);
            std::memcpy(&u[96], &scene.renderCfg.timeSec, sizeof(float));
            caustics = {};
            float area = 0;
            auto table = scene.hasGlass ? targets(scene, area) : vector<Target>{};
            if (!table.empty()) {
                unsigned n =
                    scene.photonCount ? scene.photonCount : clamp(spp * 24576, 262144, 1572864);
                caustics.radius = scene.photonRadius > 0 ? scene.photonRadius
                                                         : clamp(sqrt(area * 60.f / n), .004f, .12f);
                double step = table.back().cdf / n;
                u[22] = data.offset();
                u[23] = table.size();
                for (auto &t : table) {
                    data.add(float(t.cdf / step));
                    data.add(rt.enabled ? triangleIds[scene.meshes[t.geometry].protoId][t.face]
                                        : triangleIds[t.geometry][t.face]);
                    data.add(t.light);
                    data.add(t.area * float(step / t.mass));
                    data.add(t.geometry);
                }
                upload(data);
                caustics.photons.resize(n);
                run(n, true, false, [&](unsigned start, unsigned count, const float *src) {
                    std::memcpy(caustics.photons.data() + start, src, count * sizeof(Photon));
                });
                caustics.buildIndex();
                u.resize(u[22]);
            }
        }
        if (!caustics.photons.empty()) {
            features |= CausticMap;
            u[24] = data.add(caustics.photons);
            u[25] = data.add(caustics.offsets);
            u[26] = data.add(caustics.indices);
            u[27] = caustics.offsets.size() - 1;
            u[28] = data.add(caustics.radius);
        }
    }

    ~RayDevice() {
        post.release();
        rt.release();
        vkUnmapMemory(device, output.mem);
        for (auto *b : {&assets, &frame, &output, &nodes, &triangles})
            destroy_ssbo(device, *b);
        if (queryPool)
            vkDestroyQueryPool(device, queryPool, nullptr);
        vkDestroyCommandPool(device, cmd_pool, nullptr);
        vkDestroyDescriptorPool(device, dp, nullptr);
        for (auto &v : variants)
            vkDestroyPipeline(device, v.pipeline, nullptr);
        vkDestroyShaderModule(device, sm, nullptr);
        vkDestroyPipelineLayout(device, pl, nullptr);
        vkDestroyDescriptorSetLayout(device, dsl, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
    }
};
