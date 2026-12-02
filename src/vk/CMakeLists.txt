set(gen "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${gen}")
add_custom_command(OUTPUT "${gen}/decode.spv" "${gen}/decode_spv.hpp"
  COMMAND "${CYNNL_SLANGC}" "${PROJECT_SOURCE_DIR}/shaders/decode.slang" -target spirv -profile spirv_1_5 -entry mainDecode -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2 -I "${PROJECT_SOURCE_DIR}/shaders/public" -I "${CYNNL_DIR}/shaders/public" -o "${gen}/decode.spv"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT_SPV=${gen}/decode.spv" "-DOUTPUT_HPP=${gen}/decode_spv.hpp" -DSYMBOL_NAME=CynmDecode -P "${CYNNL_DIR}/cmake/EmbedSpv.cmake"
  DEPENDS "${PROJECT_SOURCE_DIR}/shaders/decode.slang" "${PROJECT_SOURCE_DIR}/shaders/public/cynm.slang" VERBATIM)
add_custom_command(OUTPUT "${gen}/count.spv" "${gen}/count_spv.hpp"
  COMMAND "${CYNNL_SLANGC}" "${PROJECT_SOURCE_DIR}/shaders/decode.slang" -target spirv -profile spirv_1_5 -entry mainChunkCount -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2 -I "${PROJECT_SOURCE_DIR}/shaders/public" -I "${CYNNL_DIR}/shaders/public" -o "${gen}/count.spv"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT_SPV=${gen}/count.spv" "-DOUTPUT_HPP=${gen}/count_spv.hpp" -DSYMBOL_NAME=CynmCount -P "${CYNNL_DIR}/cmake/EmbedSpv.cmake"
  DEPENDS "${PROJECT_SOURCE_DIR}/shaders/decode.slang" "${PROJECT_SOURCE_DIR}/shaders/public/cynm.slang" VERBATIM)
add_library(cynm_vk material.cpp "${gen}/decode_spv.hpp" "${gen}/count_spv.hpp")
add_library(cynm::vk ALIAS cynm_vk)
target_link_libraries(cynm_vk PUBLIC cynm::core cynnl::vk)
target_include_directories(cynm_vk PRIVATE "${gen}")
set_target_properties(cynm_vk PROPERTIES CYNM_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public")
cynm_target(cynm_vk)
if(CYNM_BUILD_TOOLS)
  foreach(kind IN ITEMS baseline render)
    if(kind STREQUAL "baseline")
      set(entry mainBaseline)
    else()
      set(entry mainRender)
    endif()
    add_custom_command(OUTPUT "${gen}/${kind}.spv" "${gen}/${kind}_spv.hpp"
      COMMAND "${CYNNL_SLANGC}" "${PROJECT_SOURCE_DIR}/shaders/${kind}.slang" -target spirv -profile spirv_1_6 -entry ${entry} -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2 -I "${PROJECT_SOURCE_DIR}/shaders/public" -I "${CYNNL_DIR}/shaders/public" -o "${gen}/${kind}.spv"
      COMMAND "${CMAKE_COMMAND}" "-DINPUT_SPV=${gen}/${kind}.spv" "-DOUTPUT_HPP=${gen}/${kind}_spv.hpp" "-DSYMBOL_NAME=Cynm${kind}" -P "${CYNNL_DIR}/cmake/EmbedSpv.cmake"
      DEPENDS "${PROJECT_SOURCE_DIR}/shaders/${kind}.slang" "${PROJECT_SOURCE_DIR}/shaders/public/cynm.slang" "${PROJECT_SOURCE_DIR}/shaders/public/cynm_reference.slang" VERBATIM)
    list(APPEND tool_headers "${gen}/${kind}_spv.hpp")
  endforeach()
  add_custom_target(cynm-tool-shaders DEPENDS ${tool_headers})
  set(CYNM_SHADER_GEN_DIR "${gen}" PARENT_SCOPE)
endif()
if(CYNM_BUILD_TESTS)
  foreach(kind IN ITEMS fp16 coopvec)
    set(extra)
    if(kind STREQUAL "coopvec")
      set(extra -DCYNM_COOPVEC=1 -capability spvCooperativeVectorNV)
    endif()
    add_custom_command(OUTPUT "${gen}/inline_${kind}.spv" "${gen}/inline_${kind}_spv.hpp"
      COMMAND "${CYNNL_SLANGC}" "${PROJECT_SOURCE_DIR}/tests/inline.slang" -target spirv -profile spirv_1_6 -entry mainInline -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2 ${extra} -I "${PROJECT_SOURCE_DIR}/shaders/public" -I "${CYNNL_DIR}/shaders/public" -o "${gen}/inline_${kind}.spv"
      COMMAND "${CMAKE_COMMAND}" "-DINPUT_SPV=${gen}/inline_${kind}.spv" "-DOUTPUT_HPP=${gen}/inline_${kind}_spv.hpp" "-DSYMBOL_NAME=CynmInline_${kind}" -P "${CYNNL_DIR}/cmake/EmbedSpv.cmake"
      DEPENDS "${PROJECT_SOURCE_DIR}/tests/inline.slang" "${PROJECT_SOURCE_DIR}/shaders/public/cynm.slang" "${PROJECT_SOURCE_DIR}/shaders/public/cynm_coopvec.slang" VERBATIM)
    list(APPEND inline_headers "${gen}/inline_${kind}_spv.hpp")
  endforeach()
  add_custom_target(cynm-inline-shaders DEPENDS ${inline_headers})
  set(CYNM_SHADER_GEN_DIR "${gen}" PARENT_SCOPE)
endif()
