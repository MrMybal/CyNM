// SPDX-License-Identifier: MIT
#include "vulkan_host.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#ifndef CYNM_TOOLS_CYNNL_SPIRV_DIR
#define CYNM_TOOLS_CYNNL_SPIRV_DIR ""
#endif
#ifndef CYNM_TOOLS_CYNM_SPIRV_DIR
#define CYNM_TOOLS_CYNM_SPIRV_DIR ""
#endif
namespace cynm::tools {
namespace {
// Counting allocation callbacks, as an engine passes ExternalVkContext::allocationCallbacks.
// Layout of a block: [padding][size][raw pointer][user bytes aligned to `alignment`].
void *countedAllocate(void *user, size_t size, size_t alignment, VkSystemAllocationScope) {
    alignment = std::max<size_t>(alignment, alignof(std::max_align_t));
    auto *raw = static_cast<unsigned char *>(std::malloc(size + alignment + 2 * sizeof(void *)));
    if (!raw)
        return nullptr;
    auto address = reinterpret_cast<uintptr_t>(raw) + 2 * sizeof(void *);
    address = (address + alignment - 1) / alignment * alignment;
    auto **header = reinterpret_cast<void **>(address) - 2;
    header[0] = reinterpret_cast<void *>(size);
    header[1] = raw;
    static_cast<std::atomic<int64_t> *>(user)->fetch_add(1);
    return reinterpret_cast<void *>(address);
}
void countedFree(void *user, void *memory) {
    if (!memory)
        return;
    static_cast<std::atomic<int64_t> *>(user)->fetch_sub(1);
    std::free(static_cast<void **>(memory)[-1]);
}
void *countedReallocate(void *user, void *original, size_t size, size_t alignment, VkSystemAllocationScope scope) {
    if (!original)
        return countedAllocate(user, size, alignment, scope);
    if (!size) {
        countedFree(user, original);
        return nullptr;
    }
    void *block = countedAllocate(user, size, alignment, scope);
    if (block) {
        const auto old = reinterpret_cast<size_t>(static_cast<void **>(original)[-2]);
        std::memcpy(block, original, std::min(old, size));
        countedFree(user, original);
    }
    return block;
}
bool envFlag(const char *name) {
    const char *v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0;
}
} // namespace
int64_t VulkanHost::releaseContext() {
    if (device_)
        vkDeviceWaitIdle(device_);
    context_.reset();
    return liveAllocations_.load();
}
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
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "CyNM CLI";
    // Vulkan 1.4 when the loader offers it, 1.3 otherwise (Cyngine's rule).
    uint32_t loaderVersion = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion)
        vkEnumerateInstanceVersion(&loaderVersion);
    app.apiVersion = loaderVersion >= VK_API_VERSION_1_4 ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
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
    {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(selected, &props);
        apiVersion_ = std::min(app.apiVersion, props.apiVersion >= VK_API_VERSION_1_4 ? VK_API_VERSION_1_4
                                                                                       : VK_API_VERSION_1_3);
        cpuDevice_ = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    }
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
    VkDeviceQueueCreateInfo q{};
    q.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q.queueFamilyIndex = family;
    q.queueCount = 1;
    q.pQueuePriorities = &priority;
    VkDeviceCreateInfo d{};
    d.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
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
    VkCommandPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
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
    callbacks_.pUserData = &liveAllocations_;
    callbacks_.pfnAllocation = countedAllocate;
    callbacks_.pfnReallocation = countedReallocate;
    callbacks_.pfnFree = countedFree;
    ext.allocationCallbacks = &callbacks_;
    commonPath_ = envFlag("CYNM_VK_COMMON_PATH");
    ext.disableCooperativeVector = commonPath_;
    ext.disableCooperativeMatrix = commonPath_;
    // The engine's way: the programs come from files, through one source for CyNNL and CyNM.
    spirvFromFiles_ = envFlag("CYNM_VK_SPIRV_FILES") || !cynm::hasEmbeddedSpirv() || !cynnl::vk::hasEmbeddedSpirv();
    if (spirvFromFiles_) {
        trace("SPIR-V files");
        cynnlSpirv_ = std::make_unique<cynnl::vk::SpirvLibrary>();
        if (*CYNM_TOOLS_CYNNL_SPIRV_DIR) {
            auto n = cynnlSpirv_->loadDirectory(CYNM_TOOLS_CYNNL_SPIRV_DIR, true);
            if (!n)
                return n.status();
        } else if (!cynnl::vk::hasEmbeddedSpirv())
            return error("CyNNL has no embedded SPIR-V and its SPIR-V directory is unknown");
        spirv_ = std::make_unique<cynm::SpirvLibrary>(cynnlSpirv_.get());
        auto n = spirv_->loadDirectory(CYNM_TOOLS_CYNM_SPIRV_DIR, true);
        if (!n)
            return n.status();
        ext.shaderSource = spirv_.get();
    }
    auto ctx = cynnl::vk::VkContext::create(ext);
    if (!ctx)
        return ctx.status();
    context_ = std::make_unique<cynnl::vk::VkContext>(std::move(ctx.value()));
    trace("ready");
    return cynnl::Status::success();
}
} // namespace cynm::tools
