cmake_minimum_required(VERSION 3.19.0)
project(Pepper
  VERSION 1.4.0
  DESCRIPTION "efficiently generate simulated parton-level events"
  HOMEPAGE_URL "https://spice-mc.gitlab.io/pepper"
  )
set(PEPPER_V1_ARTICLE_DOI 10.48550/arXiv.2311.06198)
set(PEPPER_INSPIRE_TEXKEY Bothmann:2023gew)
set(RELEASE_DATE 2025-06-22)
set(PEPPER_REPOSITORY "https://gitlab.com/spice-mc/pepper")

list(APPEND CMAKE_MESSAGE_CONTEXT "pepper")

# options to disable optional external packages
option(PEPPER_HepMC3_DISABLED          "Disables HepMC3 support."         FALSE)
option(PEPPER_HDF5_DISABLED            "Disables HDF5 support."           FALSE)
option(PEPPER_MPI_DISABLED             "Disables MPI support."            FALSE)
option(PEPPER_Chili_DISABLED           "Disables external Chili support." FALSE)
option(PEPPER_LHAPDF_DISABLED          "Disables LHAPDF support."         FALSE)
option(PEPPER_VCL_DISABLED             "Disables VCL support."            FALSE)
option(PEPPER_PYTHON_BINDINGS_DISABLED "Disables Python bindings."        FALSE)

# options to disable optional targets
option(PEPPER_DOCUMENTATION_DISABLED   "Disables all documentation."      FALSE)
option(PEPPER_MANPAGES_DISABLED        "Disables building man pages."     FALSE)
option(PEPPER_MANUAL_DISABLED          "Disables building the manual."    TRUE)
option(PEPPER_DOXYGEN_DISABLED         "Disables building doxygen pages." TRUE)
option(PEPPER_ENABLE_INTEGRATION       "Enables integration testing."     TRUE)
option(PEPPER_ENABLE_COVERAGE          "Enable code coverage reporting."  FALSE)

# options for instrumentation
option(PEPPER_CLANG_TIDY_ENABLED       "Enables clang-tidy support."      FALSE)
option(PEPPER_CPPCHECK_ENABLED         "Enables cppcheck support."        FALSE)

# provide a way to fetch external dependencies
include(FetchContent)

# enable unit-test coverage reporting
if(PEPPER_ENABLE_COVERAGE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(STATUS "Enabling coverage support")
        set(COVERAGE_FLAGS "-g -O0 --coverage -fprofile-arcs -ftest-coverage -fno-inline")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${COVERAGE_FLAGS}")
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${COVERAGE_FLAGS}")
        file(COPY ${CMAKE_SOURCE_DIR}/tests/coverage.json DESTINATION ${CMAKE_BINARY_DIR}/tests/)
        file(COPY ${CMAKE_SOURCE_DIR}/tests/mkreport DESTINATION ${CMAKE_BINARY_DIR}/tests/)
    else()
        message(WARNING "Coverage support requires GCC or Clang.")
    endif()
endif()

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

# enable Python bindings, has to be done before finding other dependencies
# as it may require PIC flag
if((NOT PEPPER_PYTHON_BINDINGS_DISABLED) OR BUILD_TESTING)
  find_package(Python3 COMPONENTS Interpreter Development)
endif()
include(CMake/EnablePybind11.cmake)
if (pybind11_FOUND)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# enable features and non-optional external dependencies
include(CMake/ConfigureBuildType.cmake)
include(CMake/DetermineGitVersion.cmake)
include(CMake/EnableKokkos.cmake)
include(CMake/EnableArgParse.cmake)
include(CMake/EnableMIni.cmake)
include(CMake/FetchProcessData.cmake)

# try to enable external dependencies and/or features
include(CMake/EnableHepMC3.cmake)
include(CMake/EnableHDF5.cmake)
include(CMake/EnableExternalChili.cmake)
include(CMake/EnableCppCheck.cmake)
include(CMake/EnableCppTidy.cmake)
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

if (NOT PEPPER_MPI_DISABLED)
  find_package(MPI COMPONENTS CXX)

  if(NOT TARGET MPI::MPI_CXX)
    add_library(MPI::MPI_CXX IMPORTED INTERFACE)

    set_property(TARGET MPI::MPI_CXX
                 PROPERTY INTERFACE_COMPILE_OPTIONS ${MPI_CXX_COMPILE_FLAGS})
    set_property(TARGET MPI::MPI_CXX
                 PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${MPI_CXX_INCLUDE_PATH}")
    set_property(TARGET MPI::MPI_CXX
                 PROPERTY INTERFACE_LINK_LIBRARIES ${MPI_CXX_LINK_FLAGS} ${MPI_CXX_LIBRARIES})
  endif() 
endif()

# configure and install CITATION file
configure_file (
  "${PROJECT_SOURCE_DIR}/CITATION.cff.in"
  "${PROJECT_BINARY_DIR}/CITATION.cff"
  )
install(
  FILES "${PROJECT_BINARY_DIR}/CITATION.cff"
  DESTINATION "${CMAKE_INSTALL_DATADIR}"
  )

# configure public API
add_subdirectory(include/pepper)
include_directories(include)
include_directories("${PROJECT_BINARY_DIR}/include")

add_subdirectory(src)
add_subdirectory(docs)
add_subdirectory(examples)
if (HDF5_FOUND)
  add_subdirectory(scripts)
endif()

add_subdirectory(pyper)

# the RPATH to be used when installing, but only if it's not a system directory,
# cf. https://gitlab.kitware.com/cmake/community/-/wikis/doc/cmake/RPATH-handling
list(FIND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES "${CMAKE_INSTALL_LIBDIR}" isSystemDir)
if("${isSystemDir}" STREQUAL "-1")
  set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_LIBDIR}")
endif("${isSystemDir}" STREQUAL "-1")

if((CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME) AND BUILD_TESTING)
  add_subdirectory(tests)
endif()

# Export Pepper targets, such that they can be made available to third-party
# software that wants to use Pepper as a library.
install(EXPORT PepperTargets
  FILE PepperTargets.cmake
  NAMESPACE Pepper::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Pepper
)

# To make using Pepper as a library convenient, we also generate a CMake Config
# file. It imports the targets and makes sure that the Pepper dependencies are
# available.
include(CMakePackageConfigHelpers)
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/CMake/PepperConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/PepperConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Pepper"
  )

# We also generate a CMake Config Version file such that Pepper library users
# can ask for specific Pepper versions.
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/PepperConfigVersion.cmake"
  VERSION "${Pepper_VERSION_MAJOR}.${Pepper_VERSION_MINOR}"
  COMPATIBILITY AnyNewerVersion
)

# Finally, we install the CMake Config files for using Pepper as a library from
# the install tree.
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/PepperConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/PepperConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Pepper
  )

include(CMake/PrintSummary.cmake)

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
