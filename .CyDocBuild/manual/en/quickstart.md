---
id: quickstart
title: Build and bake your first material
description: Compile the CPU tools and create a first car-paint asset.
section: Manual
parent: overview
order: 1
revision: 4
---

## Build the CPU tools {#build}

Use C++20, CMake 3.23+ and Ninja. Clone CyNNL 0.4 next to CyNM; CYNNL_DIR defaults to ../CyNNL. To use an installed CyNNL instead, configure with -DCYNM_FIND_CYNNL=ON and add its prefix to CMAKE_PREFIX_PATH. A Visual Studio x64 developer prompt supplies the compiler on Windows. The CPU configuration does not need Vulkan, Slang, Python, CUDA or PyTorch.

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

The build produces cynm_core, cynm_bake, cynm-bake, cynm-bench and cynm-tests-cpu. Windows executables have the .exe suffix. To use another generator or dependency location:

```sh
cmake -S . -B build-cpu -DCYNM_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build-cpu --config Release
```

## Create an asset {#first-material}

```sh
build/cpu-release/cynm-bake --backend cpu --reference car-paint --mode brdf --profile tiny --steps 500 --output paint.cynm
```

The CLI trains a network, reports quality values and saves paint.cynm. Confirm that the command succeeds before loading the asset. A missing output parent directory must be created first. The [baking guide](doc:baking) explains the metrics and alternatives.

## Build Vulkan {#vulkan-build}

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

CyNNL carries Vulkan-Headers and volk in its third_party folder and discovers or fetches the pinned Slang. Pass CYNNL_SLANGC_PATH to select an installed slangc (Cyngine uses slangc 2026.23.1). CYNM_EMBED_SPIRV=OFF builds cynm_vk without embedded SPIR-V: the host then gives the programs at run time (see [Shader programs](doc:shaders#programs)); docs/BuildManifest.md lists them. A Vulkan 1.3 device and compatible enabled features are required at runtime. CYNM_VK_DEVICE filters CLI/test devices by a case-sensitive substring.

## CMake integration {#cmake}

```cmake
set(CYNM_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(path/to/CyNM)
target_link_libraries(my_renderer PRIVATE cynm::core)
```

Use cynm::bake for distillation and cynm::vk for Vulkan evaluation. The libraries are static. CYNM_BUILD_TESTS and CYNM_BUILD_TOOLS control additional targets.

With an installed CyNNL (-DCYNM_FIND_CYNNL=ON), CYNM_INSTALL is on by default: cmake --install provides a CyNM package for find_package(CyNM 0.3 CONFIG COMPONENTS vk), with the cynm::core, cynm::bake and cynm::vk targets and CYNM_PUBLIC_SLANG_DIR for slangc. A CyNNL consumed through add_subdirectory is not exported, so CyNM is not installable in that mode.

CYNM_SANITIZE=ON builds everything, CyNNL included, with AddressSanitizer (plus UndefinedBehaviorSanitizer outside MSVC). CYNM_BUILD_FUZZERS=ON is a dedicated Clang or MSVC build, with tools and tests off, that produces cynm-fuzz-deserialize, a libFuzzer target for cynm::deserialize; seed it with a few .cynm files. CYNM_CYNGINE_STRICT=ON (Clang only) adds Cyngine's compiler options (warnings as errors, no floating-point contraction, /MD); CYNM_CYNGINE_TIER=Debug|Development|Test|Shipping also reproduces an engine tier, and scripts/validate_cyngine.py builds and tests the four tiers with the engine's toolchain. CyNNL code is neither duplicated nor modified. Windows x64/RTX 3090 are the local development targets; other platforms require validation on the intended hardware.
