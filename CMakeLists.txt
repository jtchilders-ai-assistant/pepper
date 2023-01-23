cmake_minimum_required(VERSION 3.22.1)
project(BlockGen VERSION 2.0.0)

option(CUDA_DISABLED   "Disables CUDA support."   FALSE)
option(HEPMC3_DISABLED "Disables HepMC3 support." FALSE)
option(HDF5_DISABLED   "Disables HDF5 support."   FALSE)
option(MPI_DISABLED    "Disables MPI support."    FALSE)
option(APES_DISABLED   "Disables Apes support."   FALSE)
option(LHAPDF_DISABLED "Disables LHAPDF support." FALSE)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Add RPATHs for external libraries in installed targets,
# cf. https://gitlab.kitware.com/cmake/community/-/wikis/doc/cmake/RPATH-handling
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

set(CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/CMake")

include(CMake/EnableGit.cmake)
include(CMake/EnableCUDAAndThrust.cmake)
include(CMake/EnableHepMC3.cmake)
include(CMake/EnableHDF5.cmake)
include(CMake/EnableApes.cmake)
include(CMake/EnableLHAPDF.cmake)

add_subdirectory(extern/argparse)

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
include_directories(BEFORE SYSTEM src/boost)
include_directories(BEFORE SYSTEM extern/mINI/src)

set(BG2_LIB_SOURCES
  src/compiler_warning_macros.h
  src/host_event_data.h
  src/event_data.cpp
  src/event_data.h
  src/event_writer.h
  src/event_writer.cpp
  src/debug_writer.h
  src/debug_writer.cpp
  src/settings.h
  src/settings.cpp
  src/system.h
  src/system.cpp
  src/generator.cpp
  src/generator.h
  src/mpi.cpp
  src/mpi.h
  src/paths.cpp
  src/paths.h
  src/process.h
  src/process.cpp
  src/process_group.h
  src/process_group.cpp
  src/cuda_utilities.h
  src/cuda_utilities.cpp
  src/utilities.h
  src/utilities.cpp
  src/math.h
  src/math.cpp
  src/sm.h
  src/sm.cpp
  src/colour_summer.cpp
  src/colour_summer.h
  src/colour_summer_kernel.h
  src/colour_factors.cpp
  src/colour_factors.h
  src/kernel_macros.h
  src/print.cpp
  src/print.h
  src/permutations.cpp
  src/permutations.h
  src/melia_dyck_permutator.cpp
  src/melia_dyck_permutator.h
  src/melia_dyck_generator.cpp
  src/melia_dyck_generator.h
  src/phase_space.cpp
  src/phase_space.h
  src/rambo.cpp
  src/rambo.h
  src/massless_rambo_kernel.h
  src/mass_dresser_kernel.h
  src/lhapdf_interface.cpp
  src/lhapdf_interface.h
  src/cuts.cpp
  src/cuts.h
  src/helicity.cpp
  src/helicity.h
  src/helicity_configurations.cpp
  src/helicity_configurations.h
  src/helicity_configurations_kernel.h
  src/helicity_configurations_mask.cpp
  src/helicity_configurations_mask.h
  src/external_state_builders.h
  src/vec3.h
  src/vec4.h
  src/cvec4.h
  src/cvec4.cpp
  src/weyl.h
  src/weyl.cpp
  src/recursion.h
  src/recursion.cpp
  src/recursion_kernel.h
  src/rng.cpp
  src/rng.h
  src/timing.h
  src/timing.cpp
  src/floating_point_comparisons.h
  src/unweighter.h
  src/unweighter.cpp
  src/unweight_kernel.h
  src/bitmask/bitmask.h
)

if (HepMC3_FOUND)
  set(BG2_LIB_SOURCES ${BG2_LIB_SOURCES}
    src/hepmc3_writer.h
    src/hepmc3_writer.cpp
  )
endif()

if (HDF5_FOUND)
  set(BG2_LIB_SOURCES ${BG2_LIB_SOURCES}
    src/hdf5_writer.cpp
    src/hdf5_writer.h
  )
endif()

if (APES_FOUND)
  set(BG2_LIB_SOURCES ${BG2_LIB_SOURCES}
    src/apes_interface.cpp
    src/apes_interface.h
  )
endif()

add_library(bg2lib ${BG2_LIB_SOURCES})

if (HDF5_FOUND)
  target_link_libraries(bg2lib HighFive)
endif()

target_link_libraries(bg2lib argparse)

if (CUDA_FOUND)
  set_source_files_properties(
    src/colour_factors.cpp
    src/colour_summer.cpp
    src/cuda_utilities.cpp
    src/cuts.cpp
    src/cvec4.cpp
    src/helicity_configurations.cpp
    src/main.cpp
    src/rambo.cpp
    src/recursion.cpp
    src/rng.cpp
    src/unweighter.cpp
    src/weyl.cpp
    tests/main.cpp
    PROPERTIES LANGUAGE CUDA)
endif()

add_executable(bg2 src/main.cpp)
add_executable(bg2_test tests/main.cpp tests/doctest.h)

find_package(Filesystem REQUIRED)
target_link_libraries(bg2 bg2lib std::filesystem)
target_link_libraries(bg2_test bg2lib std::filesystem)

if (CUDA_FOUND)

  add_library(bg2cudalib
    src/device_colour_factors_data.cu
    src/device_colour_factors_data.cuh
    src/device_event_data.cu
    src/device_event_data.cuh
    src/event_data.cu
    src/device_permutations.cu
    src/device_permutations.cuh
    src/permutations.cu
    src/rambo.cu
    src/rng.cu
    src/sm.cu
  )

  target_link_libraries(bg2 bg2cudalib ${CUDA_curand_LIBRARY})
  target_link_libraries(bg2_test bg2cudalib ${CUDA_curand_LIBRARY})

  if (TARGET Thrust)
    # use modern method to add the include directory for Thrust
    target_link_libraries(bg2 Thrust)
    target_link_libraries(bg2_test Thrust)
  else()
    # fall back to legacy method to add the include directory for Thrust
    target_include_directories(bg2lib PUBLIC ${THRUST_INCLUDE_DIR})
    target_include_directories(bg2cudalib PUBLIC ${THRUST_INCLUDE_DIR})
    target_include_directories(bg2 PUBLIC ${THRUST_INCLUDE_DIR})
    target_include_directories(bg2_test PUBLIC ${THRUST_INCLUDE_DIR})
  endif()

endif()

if (HepMC3_FOUND)

  target_link_libraries(bg2 ${HEPMC3_LIBRARIES})
  target_link_libraries(bg2_test ${HEPMC3_LIBRARIES})

endif()

if (NOT MPI_DISABLED)
  find_package(MPI COMPONENTS CXX)
  target_link_libraries(bg2lib MPI::MPI_CXX)
  if (CUDA_FOUND)
    target_link_libraries(bg2cudalib MPI::MPI_CXX)
  endif()
endif()

if (APES_FOUND)
  target_link_libraries(bg2 apes Channel Integrator Tools fmt)
  target_link_libraries(bg2_test apes Channel Integrator Tools fmt)
  target_include_directories(bg2lib PUBLIC ${APES_INCLUDE_DIR})
#  target_include_directories(bg2 PUBLIC ${APES_INCLUDE_DIR})
#  target_include_directories(bg2_test PUBLIC ${APES_INCLUDE_DIR})
endif()

if (LHAPDF_FOUND)
  target_link_libraries(bg2 ${LHAPDF_LIBRARIES})
  target_link_libraries(bg2_test ${LHAPDF_LIBRARIES})
  target_include_directories(bg2lib PUBLIC ${LHAPDF_INCLUDE_DIRS})
endif()

configure_file (
  "${PROJECT_SOURCE_DIR}/config.h.in"
  "${PROJECT_BINARY_DIR}/config.h"
  )
include_directories("${PROJECT_BINARY_DIR}")

find_program(RONN_COMMAND NAMES ronn)
if (RONN_COMMAND)
  message(STATUS "This build will generate man files using ronn.")

  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/docs")

  add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/docs/bg2.1"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/docs/bg2.1.ronn"
    COMMAND "${RONN_COMMAND}"
    --roff
    --output-dir="${CMAKE_CURRENT_BINARY_DIR}/docs"
    --manual="BlockGen v2 Manual"
    --organization="BlockGen Collaboration"
    --date="2023-01-21"
    "${CMAKE_CURRENT_SOURCE_DIR}/docs/bg2.1.ronn"
  )

  add_custom_target(
    generate_manfiles ALL
    DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/docs/bg2.1"
  )
endif()

# the RPATH to be used when installing, but only if it's not a system directory,
# cf. https://gitlab.kitware.com/cmake/community/-/wikis/doc/cmake/RPATH-handling
list(FIND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES "${CMAKE_INSTALL_PREFIX}/lib" isSystemDir)
if("${isSystemDir}" STREQUAL "-1")
  set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")
endif("${isSystemDir}" STREQUAL "-1")

install(TARGETS bg2 DESTINATION bin)
install(FILES examples/defaults.ini DESTINATION share/bg2/examples)
if (RONN_COMMAND)
  install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/docs/bg2.1"
    DESTINATION share/man/man1
  )
endif()
