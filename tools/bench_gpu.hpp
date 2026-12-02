// SPDX-License-Identifier: MIT
#pragma once
#include "vulkan_host.hpp"
#include <iosfwd>
namespace cynm::tools {
void benchmarkGpu(VulkanHost &, std::ostream &, uint32_t samples = 0);
}
