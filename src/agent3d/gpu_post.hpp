#pragma once

// The native worker owns one postprocessor across resident preview requests.
// OIDN owns its GPU buffers, Vulkan owns the HDR/bloom buffers and display LUT.
struct GpuProfile {
    float restirDiMs = 0.f, wfGenMs = 0.f, wfPrepMs = 0.f, wfTraceMs = 0.f, wfShadeMs = 0.f,
          wfFinMs = 0.f, wfUnaccountedMs = 0.f, wfTotalMs = 0.f, restirGiMs = 0.f,
          postMs = 0.f, totalMs = 0.f;
    bool valid = false;
};

struct GpuPost {
    struct Settings {
        int width, height, stage, tonemap;
        float bloom, exposure, contrast, saturation;
        int cube, spp, svgf, historyValid, moved;
    };
    VkDevice dev{};
    VkPhysicalDevice phys{};
    VkDescriptorSet set{};
    VkPipeline pipeline{};
    BufferObj source, ping, pong, table, packed, reprojection, previous, current;
    BufferObj restirA, restirB, restirDirect;
    BufferObj wfPaths, wfHits, wfQueues, wfControl;
    BufferObj giResA, giResB, giResInit;
    bool svgf = false, moved = false, restir = false, adaptive = false;
    bool wavefront = false, restirGi = false, postRecorded = false;
    bool usedWavefront = false, usedRestirGi = false;
    unsigned debugFlags = 0u;
    bool rawHdrDump = false, statsDump = false;
    std::string rawHdrFile, sppHistFile;
    BufferObj diagStageHdr, diagStageSpp;
    uint64_t lastSppTotal = 0, lastSppZero = 0, lastNanCount = 0, lastInfCount = 0;
    int lastSppMin = 0, lastSppMax = 0;
    double lastSppMean = 0.0;
    std::vector<uint32_t> lastSppBins;
    GpuProfile profile{};
    unsigned sequence = 0;
    std::array<int, 8> viewport{};
    Camera lastCamera{};
    void beginFrame(int width, int height, int left, int top, int w, int h, int spp,
                    const Camera &camera, bool ortho, bool reset, bool motion) {
        if (!svgf)
            return;
        std::array<int, 8> key{width, height, left, top, w, h, spp, int(ortho)};
        if (viewport != key || reset || camera.aperture != lastCamera.aperture ||
            camera.focus != lastCamera.focus || camera.fov != lastCamera.fov ||
            dot(unit(camera.target - camera.eye), unit(lastCamera.target - lastCamera.eye)) < .8f ||
            length(camera.eye - lastCamera.eye) > .5f * length(camera.target - camera.eye))
            sequence = 0;
        ++sequence;
        viewport = key;
        moved = motion;
        lastCamera = camera;
    }
    oidn::DeviceRef denoiser;
    oidn::FilterRef filter;
    oidn::BufferRef rgb, albedo, normal;
    int previousW = 0, previousH = 0;
    bool tried = false, enabled = true, resident = false, filterFilm = false;
    std::string denoiserName = "CPU";
    int cube = 0;

    void init(VkDevice device, VkPhysicalDevice pd, VkDescriptorPool pool, VkDescriptorSetLayout layout,
              VkPipelineLayout pl, const char *path) {
        const char *mode = std::getenv("AGENT3D_GPU_POST");
        enabled = !mode || std::strcmp(mode, "off");
        if (!enabled)
            return;
        const char *filterMode = std::getenv("AGENT3D_DENOISER");
        resident = !filterMode || std::strcmp(filterMode, "oidn");
        filterFilm = resident && (!filterMode || std::strcmp(filterMode, "off"));
        svgf = filterFilm && (!filterMode || !std::strcmp(filterMode, "svgf"));
        const char *restirMode = std::getenv("AGENT3D_RESTIR");
        const char *adaptiveMode = std::getenv("AGENT3D_ADAPTIVE");
        auto flag = [&](const char *mode, bool def) {
            if (!mode || !*mode || !std::strcmp(mode, "auto"))
                return def;
            return !std::strcmp(mode, "on") || !std::strcmp(mode, "1") ||
                   !std::strcmp(mode, "true");
        };
        restir = enabled && resident && flag(restirMode, svgf);
        adaptive = enabled && resident && flag(adaptiveMode, svgf);
        const char *wfMode = std::getenv("AGENT3D_WAVEFRONT");
        const char *giMode = std::getenv("AGENT3D_RESTIR_GI");
        wavefront = enabled && resident && flag(wfMode, resident);
        restirGi = enabled && resident && wavefront && flag(giMode, svgf);
        debugFlags = 0u;
        if (!flag(std::getenv("AGENT3D_RESTIR_TEMPORAL"), true)) debugFlags |= 1u;
        if (!flag(std::getenv("AGENT3D_RESTIR_SPATIAL"), true)) debugFlags |= 2u;
        if (!flag(std::getenv("AGENT3D_RESTIR_GI_TEMPORAL"), true)) debugFlags |= 4u;
        if (!flag(std::getenv("AGENT3D_RESTIR_GI_SPATIAL"), true)) debugFlags |= 8u;
        if (!flag(std::getenv("AGENT3D_OUTLIER_CLAMP"), true)) debugFlags |= 16u;
        if (const char *p = std::getenv("AGENT3D_RAW_HDR_FILE"); p && *p) {
            rawHdrFile = p;
            rawHdrDump = true;
        }
        if (const char *p = std::getenv("AGENT3D_SPP_HIST_FILE"); p && *p) {
            sppHistFile = p;
            statsDump = true;
        }
        if (flag(std::getenv("AGENT3D_STATS"), false))
            statsDump = true;
        dev = device;
        phys = pd;
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &layout;
        vk_check(vkAllocateDescriptorSets(dev, &alloc, &set), "Postprocess descriptors");
        auto spv = load_file((std::string(path) + ".post").c_str());
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = spv.size();
        ci.pCode = reinterpret_cast<const uint32_t *>(spv.data());
        VkShaderModule module{};
        vk_check(vkCreateShaderModule(dev, &ci, nullptr, &module), "Postprocess shader");
        VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.stage.module = module;
        pc.stage.pName = "main";
        pc.layout = pl;
        VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pc, nullptr, &pipeline);
        vkDestroyShaderModule(dev, module, nullptr);
        vk_check(res, "Postprocess pipeline");
    }

    void checkOIDN() {
        const char *message = nullptr;
        auto error = denoiser ? denoiser.getError(message) : oidn::getError(message);
        if (!denoiser || error != oidn::Error::None)
            throw std::runtime_error(message ? message : "OIDN device unavailable");
    }
    bool reduceNoise(vector<vec3> &color, const vector<vec3> &a, const vector<vec3> &n, int w, int h) {
        if (!enabled || (tried && !denoiser))
            return false;
        try {
            if (!tried) {
                tried = true;
                VkPhysicalDeviceProperties props;
                vkGetPhysicalDeviceProperties(phys, &props);
                // OIDN HIP produces intermittent coloured streaks even with constant
                // inputs on Phoenix (Radeon 780M). Keep the display pipeline on Vulkan.
                if (props.vendorID == 0x1002 && std::strstr(props.deviceName, "780M"))
                    return false;
                for (int i = 0; i < oidn::getNumPhysicalDevices(); ++i) {
                    oidn::PhysicalDeviceRef pd(i);
                    auto type = pd.get<oidn::DeviceType>("type");
                    if ((props.vendorID == 0x1002 && type == oidn::DeviceType::HIP) ||
                        (props.vendorID == 0x10de && type == oidn::DeviceType::CUDA) ||
                        (props.vendorID == 0x8086 && type == oidn::DeviceType::SYCL)) {
                        denoiser = pd.newDevice();
                        checkOIDN();
                        denoiser.commit();
                        checkOIDN();
                        denoiserName = type == oidn::DeviceType::HIP    ? "HIP"
                                       : type == oidn::DeviceType::CUDA ? "CUDA"
                                                                        : "SYCL";
                        break;
                    }
                }
                if (!denoiser)
                    return false;
            }
            size_t bytes = color.size() * sizeof(vec3);
            if (w != previousW || h != previousH) {
                filter = denoiser.newFilter("RT");
                rgb = denoiser.newBuffer(bytes, oidn::Storage::Device);
                albedo = denoiser.newBuffer(bytes, oidn::Storage::Device);
                normal = denoiser.newBuffer(bytes, oidn::Storage::Device);
                checkOIDN();
                filter.setImage("color", rgb, oidn::Format::Float3, w, h);
                filter.setImage("albedo", albedo, oidn::Format::Float3, w, h);
                filter.setImage("normal", normal, oidn::Format::Float3, w, h);
                filter.setImage("output", rgb, oidn::Format::Float3, w, h);
                filter.set("hdr", true);
                filter.commit();
                checkOIDN();
                previousW = w;
                previousH = h;
            }
            rgb.write(0, bytes, color.data());
            albedo.write(0, bytes, a.data());
            normal.write(0, bytes, n.data());
            filter.execute();
            checkOIDN();
            vector<vec3> result(color.size());
            rgb.read(0, bytes, result.data());
            checkOIDN();
            for (auto c : result)
                if (!isFiniteVec(c))
                    throw std::runtime_error("Nonfinite GPU denoiser output");
            color.swap(result);
            return true;
        } catch (const std::exception &e) {
            std::cerr << "OIDN GPU fallback: " << e.what() << "\n";
            denoiserName = "CPU";
            filter = oidn::FilterRef{};
            rgb = albedo = normal = oidn::BufferRef{};
            denoiser = oidn::DeviceRef{};
            return false;
        }
    }

    void resize(BufferObj &b, size_t bytes, bool deviceOnly = false,
                VkBufferUsageFlags extraUsage = 0) {
        if (b.size >= bytes)
            return;
        destroy_ssbo(dev, b);
        b = {};
        b = make_ssbo(dev, phys, bytes, nullptr, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, deviceOnly,
                      extraUsage);
    }
    void prepareDisplay(
#ifdef AGENT3D_OCIO
        const ocio::ConstCPUProcessorRcPtr &display
#endif
    ) {
        if (table.buf)
            return;
#ifdef AGENT3D_OCIO
        if (display) {
            // Bake the configured transform once, using the same logarithmic
            // input shaper as post.comp to retain shadow precision.
            cube = 65;
            vector<vec3> grid(cube * cube * cube);
            auto value = [&](int i) { return (exp2(24.f * i / (cube - 1)) - 1.f) / 4096.f; };
            for (int i = 0; i < int(grid.size()); i++)
                grid[i] = {value(i % cube), value(i / cube % cube), value(i / cube / cube)};
            ocio::PackedImageDesc image(grid.data(), cube * cube, cube, 3);
            display->apply(image);
            vector<vec4> texels;
            texels.reserve(grid.size());
            for (auto c : grid)
                texels.emplace_back(c, 0);
            table = make_ssbo(dev, phys, texels.size() * 16, texels.data());
            return;
        }
#endif
        resize(table, 16);
    }

    void preparePost(const Scene &scene, int w, int h) {
        const size_t count = size_t(w) * h;
        const bool bloom = scene.camera.bloom > 0;
        resize(ping, svgf ? count * 32 : bloom || filterFilm ? count * 16 : 16, true);
        resize(pong, svgf ? count * 32 : bloom || filterFilm ? count * 16 : 16, true);
        resize(packed, count * 4);
        resize(previous, svgf ? count * 32 : 16, true);
        resize(current, svgf ? count * 32 : 16, true);
        BufferObj *buffers[] = {&source, &ping,         &pong,     &table,
                                &packed, &reprojection, &previous, &current};
        VkDescriptorBufferInfo bi[8]{};
        VkWriteDescriptorSet writes[8]{};
        for (unsigned j = 0; j < 8; ++j) {
            bi[j] = {buffers[j]->buf, 0, buffers[j]->size};
            auto &wr = writes[j];
            wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr.dstSet = set;
            wr.dstBinding = j;
            wr.descriptorCount = 1;
            wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr.pBufferInfo = &bi[j];
        }
        vkUpdateDescriptorSets(dev, 8, writes, 0, nullptr);
    }

    void recordPost(VkCommandBuffer cmd, VkPipelineLayout layout, const Scene &scene,
                    int w, int h, int spp, VkQueryPool queryPool = VK_NULL_HANDLE,
                    uint32_t tsStart = 4, bool resetQueries = true) {
        const bool bloom = scene.camera.bloom > 0;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        const auto &cfg = scene.renderCfg;
        Settings params{w,
                        h,
                        svgf         ? -5
                        : filterFilm ? -3
                                     : (bloom ? 0 : 6),
                        int(cfg.tonemap & 255u),
                        scene.camera.bloom,
                        exp2(scene.camera.exposure),
                        cfg.lookContrast,
                        cfg.lookSaturation,
                        cube,
                        spp,
                        int(svgf),
                        int(sequence > 1),
                        int(moved)};
        if (queryPool) {
            if (resetQueries)
                vkCmdResetQueryPool(cmd, queryPool, tsStart, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, tsStart);
        }
        VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &ready, 0, nullptr, 0,
                             nullptr);
        for (; params.stage <= 6; params.stage++) {
            if (params.stage == 0 && !bloom)
                params.stage = 6;
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
            vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            bool last = params.stage == 6;
            barrier.dstAccessMask = last ? VK_ACCESS_HOST_READ_BIT
                                         : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 last ? VK_PIPELINE_STAGE_HOST_BIT
                                      : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &barrier, 0, nullptr, 0, nullptr);
        }
        if (queryPool)
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, tsStart + 1);
    }

    vector<unsigned char> run(VkCommandBuffer cmd, VkPipelineLayout layout, VkQueue queue,
                              const Scene &scene, const vector<vec3> &color, const vector<float> &alpha,
                              int w, int h, int spp, bool transparent,
                              VkQueryPool queryPool = VK_NULL_HANDLE, float timestampPeriod = 0.f) {
        const size_t count = size_t(w) * h;
        void *ptr;
        if (!postRecorded) {
            if (!resident) {
                resize(source, count * 32);
                vk_check(vkMapMemory(dev, source.mem, 0, count * 32, 0, &ptr), "Upload OIDN result");
                auto *hdr = static_cast<vec4 *>(ptr);
                for (size_t i = 0; i < count; ++i)
                    hdr[2 * i] = vec4(color[i], transparent ? alpha[i] / spp : 1.f);
                vkUnmapMemory(dev, source.mem);
            }
            preparePost(scene, w, h);
            vk_check(vkResetCommandBuffer(cmd, 0), "Reset postprocess");
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vk_check(vkBeginCommandBuffer(cmd, &begin), "Begin postprocess");
            recordPost(cmd, layout, scene, w, h, spp, queryPool, 4, true);
            vk_check(vkEndCommandBuffer(cmd), "End postprocess");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            vk_check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "Submit postprocess");
            vk_check(vkQueueWaitIdle(queue), "Wait postprocess");
            if (queryPool && timestampPeriod > 0.f) {
                uint64_t ts[2]{};
                if (vkGetQueryPoolResults(dev, queryPool, 4, 2, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    profile.postMs = float(double(ts[1] - ts[0]) * double(timestampPeriod) * 1e-6);
                    float wfSum = profile.wfTotalMs > 0.f ? profile.wfTotalMs : profile.wfTraceMs;
                    profile.totalMs = profile.restirDiMs + wfSum + profile.restirGiMs + profile.postMs;
                    profile.valid = true;
                }
            }
        }
        postRecorded = false;
        vector<unsigned char> pixels(count * (transparent ? 4 : 3));
        vk_check(vkMapMemory(dev, packed.mem, 0, count * 4, 0, &ptr), "Read display");
        if (!transparent) {
            for (size_t i = 0; i < count; ++i)
                std::memcpy(pixels.data() + 3 * i, static_cast<unsigned char *>(ptr) + 4 * i, 3);
        } else
            std::memcpy(pixels.data(), ptr, pixels.size());
        vkUnmapMemory(dev, packed.mem);
        if (svgf)
            std::swap(previous, current);
        return pixels;
    }
    void dumpWavefrontDiagnostics(VkCommandBuffer cmd, VkQueue queue, int w, int h, int spp) {
        if (!rawHdrDump && !statsDump)
            return;
        const size_t count = size_t(w) * size_t(h);
        const VkDeviceSize hdrBytes = count * 32;
        const VkDeviceSize sppBytes = (restir || adaptive) ? count * 32 : 0;
        if (rawHdrDump && diagStageHdr.size < hdrBytes) {
            destroy_ssbo(dev, diagStageHdr);
            diagStageHdr = make_ssbo(dev, phys, hdrBytes, nullptr, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false,
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        }
        if (statsDump && sppBytes > 0 && diagStageSpp.size < sppBytes) {
            destroy_ssbo(dev, diagStageSpp);
            diagStageSpp = make_ssbo(dev, phys, sppBytes, nullptr, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false,
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        }
        vk_check(vkResetCommandBuffer(cmd, 0), "Reset diag copy");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk_check(vkBeginCommandBuffer(cmd, &bi), "Begin diag copy");
        if (rawHdrDump) {
            VkBufferCopy cp{0, 0, hdrBytes};
            vkCmdCopyBuffer(cmd, source.buf, diagStageHdr.buf, 1, &cp);
        }
        if (statsDump && sppBytes > 0) {
            VkBufferCopy cp{0, 0, sppBytes};
            vkCmdCopyBuffer(cmd, restirDirect.buf, diagStageSpp.buf, 1, &cp);
        }
        vk_check(vkEndCommandBuffer(cmd), "End diag copy");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vk_check(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE), "Submit diag copy");
        vk_check(vkQueueWaitIdle(queue), "Wait diag copy");

        lastNanCount = lastInfCount = 0;
        if (rawHdrDump) {
            void *ptr = nullptr;
            vk_check(vkMapMemory(dev, diagStageHdr.mem, 0, hdrBytes, 0, &ptr), "Map diag hdr");
            const float *src = static_cast<const float *>(ptr);
            std::vector<float> rgb(count * 3);
            for (size_t i = 0; i < count; ++i) {
                for (int c = 0; c < 3; ++c) {
                    float v = src[i * 8 + c];
                    if (std::isnan(v)) ++lastNanCount;
                    else if (std::isinf(v)) ++lastInfCount;
                    rgb[i * 3 + c] = v;
                }
            }
            vkUnmapMemory(dev, diagStageHdr.mem);
            std::ofstream out(rawHdrFile, std::ios::binary | std::ios::trunc);
            int32_t hdrMeta[3]{w, h, 3};
            out.write(reinterpret_cast<const char *>(hdrMeta), sizeof(hdrMeta));
            out.write(reinterpret_cast<const char *>(rgb.data()), std::streamsize(rgb.size() * sizeof(float)));
        }
        if (statsDump) {
            int maxBin = std::max(1, spp);
            lastSppBins.assign(size_t(maxBin) + 1u, 0u);
            lastSppTotal = 0;
            lastSppZero = 0;
            lastSppMin = maxBin;
            lastSppMax = 0;
            if (adaptive && sppBytes > 0) {
                void *ptr = nullptr;
                vk_check(vkMapMemory(dev, diagStageSpp.mem, 0, sppBytes, 0, &ptr), "Map diag spp");
                const uint32_t *words = static_cast<const uint32_t *>(ptr);
                for (size_t i = 0; i < count; ++i) {
                    uint32_t sVal = words[i * 8 + 7] & 0xffffu;
                    int clamped = std::clamp<int>(int(sVal), 0, maxBin);
                    if (clamped == 0) ++lastSppZero;
                    lastSppMin = std::min(lastSppMin, clamped);
                    lastSppMax = std::max(lastSppMax, clamped);
                    lastSppTotal += uint64_t(clamped);
                    lastSppBins[size_t(clamped)]++;
                }
                vkUnmapMemory(dev, diagStageSpp.mem);
            } else {
                lastSppMin = spp;
                lastSppMax = spp;
                lastSppTotal = uint64_t(count) * uint64_t(spp);
                lastSppZero = (spp == 0) ? count : 0u;
                lastSppBins[size_t(std::clamp(spp, 0, maxBin))] = uint32_t(count);
            }
            lastSppMean = count ? double(lastSppTotal) / double(count) : 0.0;
            if (!sppHistFile.empty()) {
                std::ofstream out(sppHistFile, std::ios::trunc);
                out << "{\"width\":" << w << ",\"height\":" << h
                    << ",\"requested_spp\":" << spp
                    << ",\"min_spp\":" << lastSppMin
                    << ",\"max_spp\":" << lastSppMax
                    << ",\"mean_spp\":" << lastSppMean
                    << ",\"total_samples\":" << lastSppTotal
                    << ",\"zero_pixels\":" << lastSppZero
                    << ",\"nan_values\":" << lastNanCount
                    << ",\"inf_values\":" << lastInfCount
                    << ",\"bins\":[";
                for (size_t b = 0; b < lastSppBins.size(); ++b) {
                    if (b) out << ",";
                    out << lastSppBins[b];
                }
                out << "]}\n";
            }
        }
    }

    void release() {
        if (!enabled)
            return;
        vkDestroyPipeline(dev, pipeline, nullptr);
        for (auto *b : {&source, &ping, &pong, &table, &packed, &reprojection, &previous, &current,
                        &restirA, &restirB, &restirDirect, &wfPaths, &wfHits, &wfQueues, &wfControl,
                        &giResA, &giResB, &giResInit, &diagStageHdr, &diagStageSpp})
            destroy_ssbo(dev, *b);
    }
};
