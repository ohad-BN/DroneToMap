cmake_minimum_required(VERSION 3.25)
project(d2m_native VERSION 0.1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  message(FATAL_ERROR "Set CMAKE_CUDA_ARCHITECTURES (build.ps1 passes 86;89 for RTX 30/40).")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_library(d2m_native SHARED
  src/core/error.cpp
  src/core/device.cu
  src/kernels/image_loss.cu)
target_include_directories(d2m_native PUBLIC include PRIVATE src)
target_compile_definitions(d2m_native PRIVATE D2M_BUILD_DLL)
target_compile_options(d2m_native PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4 /WX>
  $<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings>)

add_executable(d2m app/main.cpp)
target_link_libraries(d2m PRIVATE d2m_native)
