// SPDX-License-Identifier: MIT
#include "vulkan_host.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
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
    // Enable exactly what CyNNL reports for this device, and tell CyNNL what was enabled.
    auto requirements = cynnl::vk::queryDeviceRequirements(instance_, selected);
    if (!requirements)
        return requirements.status();
    requirements_ = std::make_unique<cynnl::vk::DeviceRequirements>(std::move(requirements.value()));
    auto &req = *requirements_;
    if (!req.usable()) {
        std::string missing;
        for (auto &m : req.missingRequired)
            missing += (missing.empty() ? "" : ", ") + m;
        return error(("Device lacks CyNNL requirements: " + missing).c_str());
    }
    void *features = req.featureChain();
    float priority = 1;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueFamilyIndex = family;
    q.queueCount = 1;
    q.pQueuePriorities = &priority;
    VkDeviceCreateInfo d{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    d.pNext = features;
    d.queueCreateInfoCount = 1;
    d.pQueueCreateInfos = &q;
    d.enabledExtensionCount = uint32_t(req.extensions.size());
    d.ppEnabledExtensionNames = req.extensions.data();
    trace("device");
    if (auto r = vkCreateDevice(selected, &d, nullptr, &device_); r != VK_SUCCESS)
        return cynnl::Status::deviceError(r, "Vulkan device creation failed");
    trace("device created");
    volkLoadDevice(device_);
    vkGetDeviceQueue(device_, family, 0, &queue_);
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = family;
    if (vkCreateCommandPool(device_, &pool, nullptr, &pool_) != VK_SUCCESS)
        return error("Command pool creation failed");
    trace("CyNNL context");
    cynnl::vk::ExternalVkContext ext;
    ext.instance = instance_;
    ext.physicalDevice = selected;
    ext.device = device_;
    ext.computeQueueFamilyIndex = family;
    ext.getInstanceProcAddr = vkGetInstanceProcAddr;
    ext.enabledFeatureChain = features;
    // A null list means "assume every supported extension"; pass an empty name when none is enabled.
    static const char *const none[] = {""};
    ext.enabledExtensionNames = req.extensions.empty() ? none : req.extensions.data();
    ext.enabledExtensionCount = req.extensions.empty() ? 1u : uint32_t(req.extensions.size());
    auto ctx = cynnl::vk::VkContext::create(ext);
    if (!ctx)
        return ctx.status();
    context_ = std::make_unique<cynnl::vk::VkContext>(std::move(ctx.value()));
    trace("ready");
    return cynnl::Status::success();
}
} // namespace cynm::tools
