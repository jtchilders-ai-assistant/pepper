cmake_minimum_required(VERSION 3.17.0)
project(Pepper
  VERSION 1.0.1
  DESCRIPTION "efficiently generate simulated parton-level events"
  HOMEPAGE_URL "https://spice-mc.gitlab.io/pepper"
  )
set(DOI 10.48550/arXiv.2311.06198)
set(PEPPER_INSPIRE_TEXKEY Bothmann:2023gew)
set(RELEASE_DATE 2023-11-26)

# options to disable optional external packages
option(CUDA_DISABLED   "Disables CUDA support."   FALSE)
option(HepMC3_DISABLED "Disables HepMC3 support." FALSE)
option(HDF5_DISABLED   "Disables HDF5 support."   FALSE)
option(MPI_DISABLED    "Disables MPI support."    FALSE)
option(Chili_DISABLED  "Disables Chili support."  FALSE)
option(LHAPDF_DISABLED "Disables LHAPDF support." FALSE)
option(VCL_DISABLED    "Disables VCL support."    FALSE)

# options to disable optional targets
option(DOCUMENTATION_DISABLED "Disables all documentation."      FALSE)
option(MANPAGES_DISABLED      "Disables building man pages."     FALSE)
option(MANUAL_DISABLED        "Disables building the manual."    TRUE)
option(DOXYGEN_DISABLED       "Disables building doxygen pages." TRUE)

# options for instrumentation
option(CLANG_TIDY_ENABLED "Enables clang-tidy support." FALSE)

# provide a way to fetch external dependencies
include(FetchContent)

# provide install directory variables as defined by the GNU Coding Standards
include(GNUInstallDirs)

if (CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  # we do not build this as an external dependency

  # support folders in IDEs
  set_property(GLOBAL PROPERTY USE_FOLDERS ON)

  # enable testing
  include(CTest)

endif()

# Add RPATHs for external libraries in installed targets,
# cf. https://gitlab.kitware.com/cmake/community/-/wikis/doc/cmake/RPATH-handling
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

set(CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/CMake/Modules")

# enable features and non-optional external dependencies
include(CMake/ConfigureBuildType.cmake)
include(CMake/DetermineGitVersion.cmake)
include(CMake/EnableArgParse.cmake)
include(CMake/EnableMIni.cmake)
include(CMake/FetchProcessData.cmake)

# try to enable external dependencies and/or features
include(CMake/EnableCUDAAndThrust.cmake)
include(CMake/EnableHepMC3.cmake)
include(CMake/EnableHDF5.cmake)
include(CMake/EnableChili.cmake)
include(CMake/EnableCppCheck.cmake)
include(CMake/EnableCppTidy.cmake)
# the following must come after including EnableCUDAAndThrust
include(CMake/EnableLHAPDF.cmake)
include(CMake/EnableVCL.cmake)

include_directories(.)
include_directories(BEFORE SYSTEM src/boost)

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

set(PEPPER_INSTALL_DATADIR "${CMAKE_INSTALL_FULL_DATADIR}")
configure_file (
  "${PROJECT_SOURCE_DIR}/config.h.in"
  "${PROJECT_BINARY_DIR}/config.h"
  )
include_directories("${PROJECT_BINARY_DIR}")

# configure and install CITATION file
configure_file (
  "${PROJECT_SOURCE_DIR}/CITATION.cff.in"
  "${PROJECT_BINARY_DIR}/CITATION.cff"
  )
install(
  FILES "${PROJECT_BINARY_DIR}/CITATION.cff"
  DESTINATION "${CMAKE_INSTALL_DATADIR}"
  )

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
endif()

include(CMake/PrintSummary.cmake)
