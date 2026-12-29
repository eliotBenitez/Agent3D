#include "vulkan_common.hpp"
#include <cassert>

// No shaders or rendering. Verify real heap migration on a supported adapter.
int main() {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    VkInstance instance{};
    if (vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS) return 77;
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());
    bool tested = false;
    for (auto phys : devices) {
        report_device_uuid(phys);
        uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, families.data());
        float prio = 1.f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueCount = 1;
        q.pQueuePriorities = &prio;
        while (q.queueFamilyIndex < n && !(families[q.queueFamilyIndex].queueFlags & VK_QUEUE_COMPUTE_BIT))
            ++q.queueFamilyIndex;
        if (q.queueFamilyIndex == n) continue;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dc.queueCreateInfoCount = 1;
        dc.pQueueCreateInfos = &q;
        VkDevice dev{};
        vk_check(vkCreateDevice(phys, &dc, nullptr, &dev), "device");
        std::vector<uint32_t> src(524288);
        std::iota(src.begin(), src.end(), 5);
        auto b = make_ssbo(dev, phys, src.size()*4, src.data(), VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (b.local && rebalance_scene(dev, phys, {&b}, 0)) {
            assert(!b.local);
            void *ptr = nullptr;
            vk_check(vkMapMemory(dev, b.mem, 0, b.size, 0, &ptr), "read");
            assert(std::memcmp(src.data(), ptr, b.size) == 0);
            vkUnmapMemory(dev, b.mem);
            assert(!rebalance_scene(dev, phys, {&b}, 0));
            tested = true;
        }
        destroy_ssbo(dev, b);
        vkDestroyDevice(dev, nullptr);
    }
    vkDestroyInstance(instance, nullptr);
    return tested ? 0 : 77;
}
