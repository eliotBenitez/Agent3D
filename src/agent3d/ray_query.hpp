#pragma once
#include <cstdlib>

// Use the same triangle order for the BLAS, the material table and diagnostic IDs.
struct RayQuery {
    const char *extensions[3] = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                                 VK_KHR_RAY_QUERY_EXTENSION_NAME,
                                 VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
    VkPhysicalDeviceRayQueryFeaturesKHR query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &query};
    VkPhysicalDeviceBufferDeviceAddressFeatures addresses{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &acceleration};
    VkDevice dev{};
    VkPhysicalDevice phys{};
    bool enabled = false;
    unsigned alignment = 0;
    PFN_vkCreateAccelerationStructureKHR create{};
    PFN_vkDestroyAccelerationStructureKHR destroy{};
    PFN_vkGetAccelerationStructureBuildSizesKHR sizes{};
    PFN_vkCmdBuildAccelerationStructuresKHR build{};
    PFN_vkGetAccelerationStructureDeviceAddressKHR address{};
    struct Structure {
        VkAccelerationStructureKHR handle{};
        BufferObj storage{};
    } blas, tlas;
    vector<Structure> protoBlases;
    vector<BufferObj> protoVertices;
    BufferObj vertices{}, instance{}, scratch{};
    uint64_t blasRebuilds = 0;
    uint64_t tlasUpdates = 0;

    size_t blasCount() const { return protoBlases.empty() ? (blas.handle ? 1u : 0u) : protoBlases.size(); }
    VkDeviceSize blasTotalBytes() const {
        if (protoBlases.empty()) return blas.storage.size + vertices.size;
        VkDeviceSize sum = 0;
        for (const auto &b : protoBlases) sum += b.storage.size;
        for (const auto &v : protoVertices) sum += v.size;
        return sum;
    }

    void configure(VkPhysicalDevice pd, VkDeviceCreateInfo &info) {
        const char *mode = std::getenv("AGENT3D_RT");
        if (mode && !std::strcmp(mode, "off"))
            return;
        phys = pd;
        VkPhysicalDeviceAccelerationStructurePropertiesKHR limits{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &limits};
        vkGetPhysicalDeviceProperties2(pd, &props);
        uint32_t count = 0;
        vk_check(vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, nullptr),
                 "Count RT extensions");
        vector<VkExtensionProperties> available(count);
        vk_check(vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, available.data()),
                 "List RT extensions");
        bool supported = props.properties.apiVersion >= VK_API_VERSION_1_2;
        for (auto name : extensions)
            supported &= std::any_of(available.begin(), available.end(), [&](const auto &ext) {
                return !std::strcmp(name, ext.extensionName);
            });
        if (supported) {
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                               &addresses};
            vkGetPhysicalDeviceFeatures2(pd, &features);
            supported =
                addresses.bufferDeviceAddress && acceleration.accelerationStructure && query.rayQuery;
        }
        if (!supported) {
            if (mode && !std::strcmp(mode, "on"))
                throw std::runtime_error("AGENT3D_RT=on requires Vulkan 1.2 with KHR ray queries");
            return;
        }
        enabled = true;
        alignment = limits.minAccelerationStructureScratchOffsetAlignment;
        addresses = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &acceleration,
                     VK_TRUE};
        acceleration = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &query,
                        VK_TRUE};
        info.pNext = &addresses;
        info.enabledExtensionCount = 3;
        info.ppEnabledExtensionNames = extensions;
    }

    void init(VkDevice device) {
        dev = device;
        create = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(
            dev, "vkCreateAccelerationStructureKHR");
        destroy = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(
            dev, "vkDestroyAccelerationStructureKHR");
        sizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(
            dev, "vkGetAccelerationStructureBuildSizesKHR");
        build = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(
            dev, "vkCmdBuildAccelerationStructuresKHR");
        address = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(
            dev, "vkGetAccelerationStructureDeviceAddressKHR");
        if (!create || !destroy || !sizes || !build || !address)
            throw std::runtime_error("Missing Vulkan acceleration structure entry point");
    }
    void allocate(BufferObj &b, VkDeviceSize bytes, VkBufferUsageFlags usage) {
        b.size = bytes;
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = bytes;
        ci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        vk_check(vkCreateBuffer(dev, &ci, nullptr, &b.buf), "RT buffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
        ai.allocationSize = req.size;
        bool upload = usage == VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        ai.memoryTypeIndex = find_mem_type(phys, req.memoryTypeBits,
                                           upload ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                  : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vk_check(vkAllocateMemory(dev, &ai, nullptr, &b.mem), "RT allocation");
        vk_check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "RT memory");
    }
    VkDeviceAddress pointer(const BufferObj &b) const {
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer = b.buf;
        return vkGetBufferDeviceAddress(dev, &info);
    }

    // One world-space BLAS and an identity instance match the native scene's
    // flattened geometry. Resident edits refit both levels in the same submission.
    void update(VkCommandBuffer cmd, VkQueue queue, const vector<vec3> &points) {
        bool refit = blas.handle != VK_NULL_HANDLE;
        if (!refit) {
            allocate(vertices, points.size() * sizeof(vec3),
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
            allocate(instance, sizeof(VkAccelerationStructureInstanceKHR),
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
        }
        write_ssbo(dev, vertices, points.data(), vertices.size);
        VkAccelerationStructureGeometryKHR geom[2]{};
        auto &tri = geom[0].geometry.triangles;
        geom[0].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        tri.vertexStride = sizeof(vec3);
        tri.vertexData.deviceAddress = pointer(vertices);
        tri.maxVertex = uint32_t(points.size() - 1);
        tri.indexType = VK_INDEX_TYPE_NONE_KHR;
        geom[1].geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        auto &instances = geom[1].geometry.instances;
        instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        instances.data.deviceAddress = pointer(instance);
        VkAccelerationStructureBuildGeometryInfoKHR info[2]{};
        VkAccelerationStructureBuildRangeInfoKHR range[2]{};
        range[0].primitiveCount = uint32_t(points.size() / 3);
        range[1].primitiveCount = 1;
        VkDeviceSize bytes = 0;
        for (int i = 0; i < 2; ++i) {
            auto &as = i ? tlas : blas;
            geom[i].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
            auto &b = info[i];
            b.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
            b.type = i ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                       : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            b.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
            b.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                           : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            b.geometryCount = 1;
            b.pGeometries = &geom[i];
            if (!refit) {
                VkAccelerationStructureBuildSizesInfoKHR size{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &b,
                      &range[i].primitiveCount, &size);
                bytes = std::max(bytes, std::max(size.buildScratchSize, size.updateScratchSize));
                allocate(as.storage, size.accelerationStructureSize,
                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
                VkAccelerationStructureCreateInfoKHR ci{
                    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                ci.buffer = as.storage.buf;
                ci.size = as.storage.size;
                ci.type = b.type;
                vk_check(create(dev, &ci, nullptr, &as.handle), "Create ray query structure");
            } else
                b.srcAccelerationStructure = as.handle;
            b.dstAccelerationStructure = as.handle;
        }
        if (!refit) {
            allocate(scratch, bytes + alignment, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            VkAccelerationStructureDeviceAddressInfoKHR a{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            a.accelerationStructure = blas.handle;
            VkAccelerationStructureInstanceKHR inst{};
            for (int j = 0; j < 3; j++)
                inst.transform.matrix[j][j] = 1;
            inst.mask = 0xff;
            inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            inst.accelerationStructureReference = address(dev, &a);
            write_ssbo(dev, instance, &inst, sizeof(inst));
        }
        vk_check(vkResetCommandBuffer(cmd, 0), "Reset AS command");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk_check(vkBeginCommandBuffer(cmd, &begin), "Begin AS build");
        for (int i = 0; i < 2; ++i) {
            info[i].scratchData.deviceAddress =
                (pointer(scratch) + alignment - 1) & ~VkDeviceAddress(alignment - 1);
            const auto *r = &range[i];
            build(cmd, 1, &info[i], &r);
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            if (!i)
                barrier.dstAccessMask |= VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                 i ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                   : VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                 0, 1, &barrier, 0, nullptr, 0, nullptr);
        }
        vk_check(vkEndCommandBuffer(cmd), "End AS build");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        vk_check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "Submit AS build");
        vk_check(vkQueueWaitIdle(queue), "Wait AS build");
    }
    // Multi-BLAS/TLAS update: build one BLAS per unique prototype mesh and
    // reference them from N TLAS instances. Supports non-uniform & mirrored scale
    // and fast TLAS-only updates when only transforms change.
    void updateInstanced(VkCommandBuffer cmd, VkQueue queue,
                         const vector<vector<vec3>> &prototypes,
                         const vector<VkAccelerationStructureInstanceKHR> &instances,
                         bool topologyChanged) {
        if (prototypes.empty() || instances.empty()) return;
        if (topologyChanged || protoBlases.size() != prototypes.size()) {
            // Release old BLASes/TLAS before rebuilding
            for (auto &b : protoBlases) {
                if (b.handle) destroy(dev, b.handle, nullptr);
                destroy_ssbo(dev, b.storage);
            }
            for (auto &v : protoVertices) destroy_ssbo(dev, v);
            protoBlases.clear();
            protoVertices.clear();
            if (tlas.handle) { destroy(dev, tlas.handle, nullptr); tlas.handle = VK_NULL_HANDLE; }
            destroy_ssbo(dev, tlas.storage); tlas.storage = {};
            destroy_ssbo(dev, instance); instance = {};
            destroy_ssbo(dev, scratch); scratch = {};

            protoBlases.resize(prototypes.size());
            protoVertices.resize(prototypes.size());
            VkDeviceSize maxScratch = 0;
            vector<VkAccelerationStructureBuildGeometryInfoKHR> bInfos(prototypes.size());
            vector<VkAccelerationStructureGeometryKHR> bGeoms(prototypes.size());
            vector<VkAccelerationStructureBuildRangeInfoKHR> bRanges(prototypes.size());
            for (size_t i = 0; i < prototypes.size(); ++i) {
                const auto &pts = prototypes[i];
                allocate(protoVertices[i], std::max<size_t>(1, pts.size()) * sizeof(vec3),
                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
                if (!pts.empty())
                    write_ssbo(dev, protoVertices[i], pts.data(), pts.size() * sizeof(vec3));
                auto &g = bGeoms[i];
                g = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                auto &tri = g.geometry.triangles;
                tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                tri.vertexStride = sizeof(vec3);
                tri.vertexData.deviceAddress = pointer(protoVertices[i]);
                tri.maxVertex = pts.empty() ? 0u : uint32_t(pts.size() - 1);
                tri.indexType = VK_INDEX_TYPE_NONE_KHR;
                bRanges[i] = {};
                bRanges[i].primitiveCount = uint32_t(pts.size() / 3);
                auto &bi = bInfos[i];
                bi = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
                bi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
                bi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                bi.geometryCount = 1;
                bi.pGeometries = &g;
                VkAccelerationStructureBuildSizesInfoKHR sz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, &bRanges[i].primitiveCount, &sz);
                maxScratch = std::max(maxScratch, sz.buildScratchSize);
                allocate(protoBlases[i].storage, sz.accelerationStructureSize,
                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
                VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                ci.buffer = protoBlases[i].storage.buf;
                ci.size = protoBlases[i].storage.size;
                ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                vk_check(create(dev, &ci, nullptr, &protoBlases[i].handle), "Create proto BLAS");
                bi.dstAccelerationStructure = protoBlases[i].handle;
            }
            allocate(instance, instances.size() * sizeof(VkAccelerationStructureInstanceKHR),
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
            write_ssbo(dev, instance, instances.data(), instance.size);
            VkAccelerationStructureGeometryKHR tGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            tGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            tGeom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
            tGeom.geometry.instances.data.deviceAddress = pointer(instance);
            VkAccelerationStructureBuildGeometryInfoKHR tInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            tInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            tInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                          VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
            tInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            tInfo.geometryCount = 1;
            tInfo.pGeometries = &tGeom;
            uint32_t instCount = uint32_t(instances.size());
            VkAccelerationStructureBuildSizesInfoKHR tSz{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tInfo, &instCount, &tSz);
            maxScratch = std::max(maxScratch, std::max(tSz.buildScratchSize, tSz.updateScratchSize));
            allocate(tlas.storage, tSz.accelerationStructureSize,
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
            VkAccelerationStructureCreateInfoKHR tci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            tci.buffer = tlas.storage.buf;
            tci.size = tlas.storage.size;
            tci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            vk_check(create(dev, &tci, nullptr, &tlas.handle), "Create instanced TLAS");
            allocate(scratch, maxScratch + alignment, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            VkDeviceAddress scrAddr = (pointer(scratch) + alignment - 1) & ~VkDeviceAddress(alignment - 1);

            vk_check(vkResetCommandBuffer(cmd, 0), "Reset multi-BLAS build");
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vk_check(vkBeginCommandBuffer(cmd, &begin), "Begin multi-BLAS build");
            for (size_t i = 0; i < prototypes.size(); ++i) {
                bInfos[i].scratchData.deviceAddress = scrAddr;
                const auto *rp = &bRanges[i];
                build(cmd, 1, &bInfos[i], &rp);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                     VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            // Patch BLAS references and build TLAS
            vector<VkAccelerationStructureInstanceKHR> patched = instances;
            for (auto &inst : patched) {
                uint32_t protoIdx = inst.instanceShaderBindingTableRecordOffset;
                inst.instanceShaderBindingTableRecordOffset = 0;
                VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
                ai.accelerationStructure = protoBlases[protoIdx].handle;
                inst.accelerationStructureReference = address(dev, &ai);
            }
            write_ssbo(dev, instance, patched.data(), patched.size() * sizeof(VkAccelerationStructureInstanceKHR));
            tInfo.dstAccelerationStructure = tlas.handle;
            tInfo.scratchData.deviceAddress = scrAddr;
            VkAccelerationStructureBuildRangeInfoKHR tRange{};
            tRange.primitiveCount = instCount;
            const auto *trp = &tRange;
            build(cmd, 1, &tInfo, &trp);
            VkMemoryBarrier finalMb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            finalMb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            finalMb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &finalMb, 0, nullptr, 0, nullptr);
            vk_check(vkEndCommandBuffer(cmd), "End multi-BLAS build");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            vk_check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "Submit multi-BLAS build");
            vk_check(vkQueueWaitIdle(queue), "Wait multi-BLAS build");
            blasRebuilds += prototypes.size();
            tlasUpdates += 1;
            return;
        }
        // TLAS-only fast update when only instance transforms moved
        vector<VkAccelerationStructureInstanceKHR> patched = instances;
        for (auto &inst : patched) {
            uint32_t protoIdx = inst.instanceShaderBindingTableRecordOffset;
            inst.instanceShaderBindingTableRecordOffset = 0;
            VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            ai.accelerationStructure = protoBlases[protoIdx].handle;
            inst.accelerationStructureReference = address(dev, &ai);
        }
        write_ssbo(dev, instance, patched.data(), patched.size() * sizeof(VkAccelerationStructureInstanceKHR));
        VkAccelerationStructureGeometryKHR tGeom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tGeom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        tGeom.geometry.instances.data.deviceAddress = pointer(instance);
        VkAccelerationStructureBuildGeometryInfoKHR tInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        tInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        tInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        tInfo.srcAccelerationStructure = tlas.handle;
        tInfo.dstAccelerationStructure = tlas.handle;
        tInfo.geometryCount = 1;
        tInfo.pGeometries = &tGeom;
        tInfo.scratchData.deviceAddress = (pointer(scratch) + alignment - 1) & ~VkDeviceAddress(alignment - 1);
        VkAccelerationStructureBuildRangeInfoKHR tRange{};
        tRange.primitiveCount = uint32_t(instances.size());
        const auto *trp = &tRange;
        vk_check(vkResetCommandBuffer(cmd, 0), "Reset TLAS update");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk_check(vkBeginCommandBuffer(cmd, &begin), "Begin TLAS update");
        build(cmd, 1, &tInfo, &trp);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        mb.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        vk_check(vkEndCommandBuffer(cmd), "End TLAS update");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        vk_check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "Submit TLAS update");
        vk_check(vkQueueWaitIdle(queue), "Wait TLAS update");
        tlasUpdates += 1;
    }

    void release() {
        if (!enabled)
            return;
        for (auto &b : protoBlases) {
            if (b.handle) destroy(dev, b.handle, nullptr);
            destroy_ssbo(dev, b.storage);
        }
        for (auto &v : protoVertices) destroy_ssbo(dev, v);
        protoBlases.clear();
        protoVertices.clear();
        for (auto *as : {&tlas, &blas}) {
            if (as->handle) destroy(dev, as->handle, nullptr);
            destroy_ssbo(dev, as->storage);
        }
        for (auto *b : {&vertices, &instance, &scratch})
            destroy_ssbo(dev, *b);
    }
};
