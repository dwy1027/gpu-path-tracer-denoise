cmake_minimum_required(VERSION 3.18)
project(gpu_path_tracer_denoise LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PT_BUILD_CUDA "Build the CUDA renderer when a toolkit is available" ON)
option(PT_NATIVE "Enable -march=native for CPU builds" OFF)

find_package(OpenMP)

set(PT_INCLUDE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

set(PT_CPU_SOURCES
  src/cpu/bvh_build.cpp
  src/cpu/scene.cpp
  src/cpu/obj_loader.cpp
  src/cpu/gltf_loader.cpp
  src/cpu/image_io.cpp
  src/cpu/renderer.cpp
  src/cpu/denoise.cpp
)

add_library(pt_cpu STATIC ${PT_CPU_SOURCES})
target_include_directories(pt_cpu PUBLIC ${PT_INCLUDE})
target_compile_options(pt_cpu PRIVATE -Wall -Wextra -Wno-unused-parameter)
if(PT_NATIVE)
  target_compile_options(pt_cpu PRIVATE -march=native)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(pt_cpu PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(pt_cpu_bin src/cpu/main.cpp)
set_target_properties(pt_cpu_bin PROPERTIES OUTPUT_NAME pt_cpu)
target_link_libraries(pt_cpu_bin PRIVATE pt_cpu)

add_executable(pt_denoise_bin src/cpu/denoise_main.cpp)
set_target_properties(pt_denoise_bin PROPERTIES OUTPUT_NAME pt_denoise)
target_link_libraries(pt_denoise_bin PRIVATE pt_cpu)

add_executable(pt_tests tests/test_pt.cpp)
target_link_libraries(pt_tests PRIVATE pt_cpu)
target_compile_options(pt_tests PRIVATE -Wall -Wextra)

enable_testing()
add_test(NAME pt_unit COMMAND pt_tests WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# CUDA is optional. Architecture is chosen by scripts/detect_cuda_arch.sh
# (nvidia-smi compute capability, default sm_89).
set(PT_CUDA_ARCH "89" CACHE STRING "CUDA SM architecture without the sm_ prefix")

if(PT_BUILD_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")
    message(STATUS "CUDA arch: sm_${PT_CUDA_ARCH}")

    add_library(pt_cuda STATIC src/cuda/renderer.cu src/cuda/denoise.cu ${PT_CPU_SOURCES})
    target_include_directories(pt_cuda PUBLIC ${PT_INCLUDE})
    target_compile_definitions(pt_cuda PUBLIC PT_HAS_CUDA)
    set_target_properties(pt_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    target_compile_options(pt_cuda PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -arch=sm_${PT_CUDA_ARCH}>
      $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    )
    if(OpenMP_CXX_FOUND)
      target_link_libraries(pt_cuda PUBLIC OpenMP::OpenMP_CXX)
    endif()

    add_executable(pt_cuda_bin src/cuda/main.cu)
    set_target_properties(pt_cuda_bin PROPERTIES OUTPUT_NAME pt_cuda CUDA_SEPARABLE_COMPILATION ON)
    target_compile_definitions(pt_cuda_bin PRIVATE PT_HAS_CUDA)
    target_link_libraries(pt_cuda_bin PRIVATE pt_cuda)
    target_compile_options(pt_cuda_bin PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-arch=sm_${PT_CUDA_ARCH}>)

    add_executable(pt_denoise_cuda_bin src/cpu/denoise_main.cpp)
    set_target_properties(pt_denoise_cuda_bin PROPERTIES OUTPUT_NAME pt_denoise_cuda)
    target_compile_definitions(pt_denoise_cuda_bin PRIVATE PT_HAS_CUDA)
    target_link_libraries(pt_denoise_cuda_bin PRIVATE pt_cuda)
  else()
    message(STATUS "CUDA compiler not found; building CPU targets only")
  endif()
endif()
