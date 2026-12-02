// SPDX-License-Identifier: MIT
#include "vulkan_host.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
namespace cynm::tools {
VulkanHost::~VulkanHost() {
    if (device_) {
        vkDeviceWaitIdle(device_);
        context_.reset();
        if (pool_)
            vkDestroyCommandPool(device_, pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    if (instance_)
        vkDestroyInstance(instance_, nullptr);
}
cynnl::Status VulkanHost::initialize() {
    auto trace = [](const char *s) {
        if (std::getenv("CYNM_VK_TRACE"))
            std::cerr << "Vulkan: " << s << std::endl;
    };
    trace("loader");
    auto error = [](const char *s) { return cynnl::Status::error(cynnl::StatusCode::Unsupported, s); };
    if (instance_)
        return error("Host already initialized");
    if (volkInitialize() != VK_SUCCESS)
        return error("Vulkan loader unavailable");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CyNM CLI";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    trace("instance");
    if (vkCreateInstance(&ci, nullptr, &instance_) != VK_SUCCESS)
        return error("Vulkan 1.3 instance unavailable");
    volkLoadInstance(instance_);
    trace("physical devices");
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance_, &count, nullptr) != VK_SUCCESS || !count)
        return error("No Vulkan devices");
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());
    VkPhysicalDevice selected = VK_NULL_HANDLE;
    uint32_t family = 0;
    int best = -1;
    for (auto pd : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3)
            continue;
        const char *filter = std::getenv("CYNM_VK_DEVICE");
        if (filter && !std::strstr(props.deviceName, filter))
            continue;
        uint32_t qc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qc);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qc, qs.data());
        for (uint32_t i = 0; i < qc; i++)
            if (qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                int score = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 100 : 10;
                if (score > best) {
                    selected = pd;
                    family = i;
                    best = score;
                }
                break;
            }
    }
    if (!selected)
        return error("No matching Vulkan 1.3 compute device");
    uint32_t ec = 0;
    vkEnumerateDeviceExtensionProperties(selected, nullptr, &ec, nullptr);
    std::vector<VkExtensionProperties> extensions(ec);
    vkEnumerateDeviceExtensionProperties(selected, nullptr, &ec, extensions.data());
    auto has = [&](const char *n) {
        for (auto &x : extensions)
            if (!std::strcmp(x.extensionName, n))
                return true;
        return false;
    };
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceCooperativeVectorFeaturesNV cv{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    features.pNext = &f12;
    f12.pNext = &f13;
    void **tail = &f13.pNext;
    bool hasCm = has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME),
         hasCv = has(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME),
         hasAf = has(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    if (hasCm) {
        *tail = &cm;
        tail = &cm.pNext;
    }
    if (hasCv) {
        *tail = &cv;
        tail = &cv.pNext;
    }
    if (hasAf) {
        *tail = &af;
        tail = &af.pNext;
    }
    vkGetPhysicalDeviceFeatures2(selected, &features);
    if (!f13.synchronization2)
        return error("Vulkan synchronization2 required");
    // Only enable queried features. Optional backend availability is reported by CyNNL.
    std::vector<const char *> enabled;
    if (hasCm)
        enabled.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (hasCv)
        enabled.push_back(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
    if (hasAf)
        enabled.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    float priority = 1;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = family;
    q.queueCount = 1;
    q.pQueuePriorities = &priority;
    VkDeviceCreateInfo d{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    d.pNext = &features;
    d.queueCreateInfoCount = 1;
    d.pQueueCreateInfos = &q;
    d.enabledExtensionCount = uint32_t(enabled.size());
    d.ppEnabledExtensionNames = enabled.data();
    trace("device");
    if (vkCreateDevice(selected, &d, nullptr, &device_) != VK_SUCCESS)
        return error("Vulkan device creation failed");
    trace("device created");
    volkLoadDevice(device_);
    vkGetDeviceQueue(device_, family, 0, &queue_);
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = family;
    if (vkCreateCommandPool(device_, &pool, nullptr, &pool_) != VK_SUCCESS)
        return error("Command pool creation failed");
    trace("CyNNL context");
    auto ctx = cynnl::vk::VkContext::create({instance_, selected, device_, family, vkGetInstanceProcAddr});
    if (!ctx)
        return ctx.status();
    context_ = std::make_unique<cynnl::vk::VkContext>(std::move(ctx.value()));
    trace("ready");
    return cynnl::Status::success();
}
} // namespace cynm::tools
