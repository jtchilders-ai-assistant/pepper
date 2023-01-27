cmake_minimum_required(VERSION 3.22.1)
project(BlockGen VERSION 2.0.0)

option(CUDA_DISABLED   "Disables CUDA support."   FALSE)
option(HEPMC3_DISABLED "Disables HepMC3 support." FALSE)
option(HDF5_DISABLED   "Disables HDF5 support."   FALSE)
option(MPI_DISABLED    "Disables MPI support."    FALSE)
option(APES_DISABLED   "Disables Apes support."   FALSE)
option(LHAPDF_DISABLED "Disables LHAPDF support." FALSE)

if (CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED True)
  set(CMAKE_CXX_EXTENSIONS OFF)

  # Let's nicely support folders in IDEs
  set_property(GLOBAL PROPERTY USE_FOLDERS ON)

  include(CTest)
endif()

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

find_package(Filesystem REQUIRED)

configure_file (
  "${PROJECT_SOURCE_DIR}/config.h.in"
  "${PROJECT_BINARY_DIR}/config.h"
  )
include_directories("${PROJECT_BINARY_DIR}")

add_subdirectory(src)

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

install(FILES examples/defaults.ini DESTINATION share/bg2/examples)
if (RONN_COMMAND)
  install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/docs/bg2.1"
    DESTINATION share/man/man1
  )
endif()

if((CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME) AND BUILD_TESTING)
  add_subdirectory(tests)
endif()
