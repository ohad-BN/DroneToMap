cmake_minimum_required(VERSION 3.25)
project(d2m_native VERSION 0.1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  message(FATAL_ERROR "Set CMAKE_CUDA_ARCHITECTURES (the build scripts pass native: the card in this computer).")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_library(d2m_native SHARED
  src/core/error.cpp
  src/core/device.cu
  src/kernels/image_loss.cu
  src/render/api.cpp
  src/render/bin.cu
  src/render/gradients.cu
  src/render/raster.cu
  src/train/api.cpp
  src/train/densify.cu
  src/train/image_ops.cu
  src/train/image_stream.cpp
  src/train/optimizer.cu
  src/train/scene.cpp
  src/train/trainer.cpp)
target_include_directories(d2m_native PUBLIC include PRIVATE src ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(d2m_native PRIVATE D2M_BUILD_DLL)
target_compile_options(d2m_native PRIVATE
  $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4;/WX;/D_CRT_SECURE_NO_WARNINGS>
  $<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings;-Xcudafe;--diag_suppress=221>
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:$<$<BOOL:${MSVC}>:-Xcompiler=/Zc:preprocessor>>)

add_executable(d2m app/main.cpp)
target_link_libraries(d2m PRIVATE d2m_native)
