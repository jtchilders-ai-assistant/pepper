cmake_minimum_required(VERSION 3.22.1)
project(Pepper VERSION 0.0.1)

option(CUDA_DISABLED   "Disables CUDA support."   FALSE)
option(HepMC3_DISABLED "Disables HepMC3 support." FALSE)
option(HDF5_DISABLED   "Disables HDF5 support."   FALSE)
option(MPI_DISABLED    "Disables MPI support."    FALSE)
option(Chili_DISABLED  "Disables Chili support."  FALSE)
option(LHAPDF_DISABLED "Disables LHAPDF support." FALSE)

option(DOCUMENTATION_DISABLED "Disables all documentation."      FALSE)
option(MANPAGES_DISABLED      "Disables building man pages."     FALSE)
option(MANUAL_DISABLED        "Disables building the manual."    TRUE)
option(DOXYGEN_DISABLED       "Disables building doxygen pages." TRUE)

include(GNUInstallDirs)

if (CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)

  # ensure that -std=c++xx is used instead of -std=g++xx
  set(CMAKE_CXX_EXTENSIONS OFF)

  # support folders in IDEs
  set_property(GLOBAL PROPERTY USE_FOLDERS ON)

  # enable testing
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
include(CMake/EnableChili.cmake)
include(CMake/EnableLHAPDF.cmake)

add_subdirectory(extern/argparse)

if (HepMC3_FOUND)
  add_subdirectory(extern/zstr)
endif()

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

find_package(Filesystem QUIET)
if (NOT Filesystem_FOUND)
  # The FindFilesystem.cmake we have does not always work. However, often it is
  # not even needed, because std::filesystem is anyway compiled into the
  # standard library. So let's print a status message and go on.
  message(STATUS "The heuristics to set up an explicit std::filesystem dependency failed.")
  message(STATUS "Falling back to implicitly linking with std::filesystem.")
endif()

if (NOT MPI_DISABLED)
  find_package(MPI COMPONENTS CXX)
endif()

configure_file (
  "${PROJECT_SOURCE_DIR}/config.h.in"
  "${PROJECT_BINARY_DIR}/config.h"
  )
include_directories("${PROJECT_BINARY_DIR}")

add_subdirectory(src)
if(NOT DOCUMENTATION_DISABLED)
  add_subdirectory(docs)
endif()
add_subdirectory(examples)

# the RPATH to be used when installing, but only if it's not a system directory,
# cf. https://gitlab.kitware.com/cmake/community/-/wikis/doc/cmake/RPATH-handling
list(FIND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES "${CMAKE_INSTALL_PREFIX}/lib" isSystemDir)
if("${isSystemDir}" STREQUAL "-1")
  set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")
endif("${isSystemDir}" STREQUAL "-1")

if((CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME) AND BUILD_TESTING)
  add_subdirectory(tests)

  # add benchmarks as tests (so `ctest` will include them), but exclude from
  # standard tests target (so `cmake --target tests` or `make tests` will not
  # include them)
  add_subdirectory(benchmarks)
  set(CMAKE_CTEST_ARGUMENTS -LE benchmark)
endif()
