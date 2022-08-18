cmake_minimum_required(VERSION 3.22.1)
project(bg2)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

find_package(CUDAToolkit)
set(CUDA_FOUND ${CUDAToolkit_FOUND})

if (CUDA_FOUND)
  message(STATUS "This build will use CUDA support.")
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 60)
  endif()
  include(CMake/EnableCUDALanguage.cmake)
  include(CMake/EnableThrust.cmake)
else()
  message(STATUS "This build will not use CUDA support.")
endif()


configure_file (
  "${PROJECT_SOURCE_DIR}/config.h.in"
  "${PROJECT_BINARY_DIR}/config.h"
  )
include_directories("${PROJECT_BINARY_DIR}")

if (NOT GENERATOR_IS_MULTI_CONFIG)
  message(STATUS "This is a ${CMAKE_BUILD_TYPE} build.")
endif()

# For reference, the default CMake configurations and their initial flags are:
#
# - Release="-O3 -DNDEBUG"
# - Debug="-g"
# - RelWithDebInfo="-O2 -g -DNDEBUG"
# - MinSizeRel="-Os -DNDEBUG"
#
# This information has been found using:
#
#include(CMakePrintHelpers)
#cmake_print_variables(CMAKE_CXX_FLAGS_RELEASE
#  CMAKE_CXX_FLAGS_DEBUG
#  CMAKE_CXX_FLAGS_RELWITHDEBINFO
#  CMAKE_CXX_FLAGS_MINSIZEREL)
#
# Below, we define our own, "Trace", which is suited e.g. to generate flame graphs.

add_compile_options(
  -Wall -Wextra -Wshadow
  $<$<CONFIG:Trace>:-O2>
  $<$<CONFIG:Trace>:-g>
  $<$<CONFIG:Trace>:-fno-omit-frame-pointer>)

include_directories(.)

add_library(bg2lib
  src/host_event_data.h
  src/event_data.cpp
  src/event_data.h
  src/settings.h
  src/settings.cpp
  src/system.h
  src/system.cpp
  src/generator.cpp
  src/generator.h
  src/process.h
  src/process.cpp
  src/utilities.h
  src/utilities.cpp
  src/math.h
  src/math.cpp
  src/sm.h
  src/sm.cpp
  src/colour_summer.h
  src/colour_factors.cpp
  src/colour_factors.h
  src/print.cpp
  src/print.h
  src/permutations.cpp
  src/permutations.h
  src/melia_dyck_permutator.cpp
  src/melia_dyck_permutator.h
  src/melia_dyck_generator.cpp
  src/melia_dyck_generator.h
  src/rambo.cpp
  src/rambo.h
  src/cuts.cpp
  src/cuts.h
  src/helicity.cpp
  src/helicity.h
  src/helicity_configurations.cpp
  src/helicity_configurations.h
  src/vec3.h
  src/vec4.h
  src/cvec4.h
  src/cvec4.cpp
  src/weyl.h
  src/weyl.cpp
  src/recursion.h
  src/recursion.cpp
  src/rng.cpp
  src/floating_point_comparisons.h
  src/rng.h
  src/bitmask/bitmask.h)

if (CUDA_FOUND)
  add_library(bg2cudalib
    src/rng.cu
    src/device_event_data.cuh
    src/device_event_data.cu
    src/event_data.cu
    src/rambo.cu)
endif()

add_executable(bg2 src/main.cpp)
add_executable(bg2_test tests/main.cpp tests/doctest.h)

target_link_libraries(bg2 bg2lib)
target_link_libraries(bg2_test bg2lib)

if (CUDA_FOUND)
  target_link_libraries(bg2 bg2cudalib ${CUDA_curand_LIBRARY} Thrust)
  target_link_libraries(bg2_test bg2cudalib ${CUDA_curand_LIBRARY} Thrust)
endif()
