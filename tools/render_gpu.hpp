// SPDX-License-Identifier: MIT
#pragma once
#include "cynm/core/material.hpp"
#include "vulkan_host.hpp"
#include <filesystem>
namespace cynm::tools {
void renderGpu(VulkanHost &, const std::filesystem::path &, const MaterialAsset &, const MaterialAsset &,
               uint32_t, uint32_t, bool);
}
