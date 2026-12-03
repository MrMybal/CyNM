add_library(cynm_vk STATIC material.cpp)
add_library(cynm::vk ALIAS cynm_vk)
target_link_libraries(cynm_vk PUBLIC cynm::core cynnl::vk)
set_target_properties(cynm_vk PROPERTIES CYNM_PUBLIC_SLANG_DIR "${CYNM_PUBLIC_SLANG_DIR}")
cynm_target(cynm_vk)
# Decode of recordInfer outputs and the indirect chunk-count pass (shaders/material.slang).
set(material "${PROJECT_SOURCE_DIR}/shaders/material.slang")
cynm_add_shader(material_decode "${material}" mainDecodeRaw TARGET cynm_vk)
cynm_add_shader(material_count "${material}" mainChunkCount TARGET cynm_vk)
