# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2023 Max Knobbe
# SPDX-FileCopyrightText: © 2023 Taylor Childers
# SPDX-FileCopyrightText: © 2024 Dmitry Konstantinov
# SPDX-FileCopyrightText: © 2024 Joshua Isaacson
# SPDX-FileCopyrightText: © 2025 Carla Lopez
# SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
# SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.23)
project(Pepper
  VERSION 1.15.0
  DESCRIPTION "efficiently generate simulated parton-level events"
  HOMEPAGE_URL "https://spice-mc.gitlab.io/pepper"
  )
set(PEPPER_V1_ARTICLE_DOI 10.48550/arXiv.2311.06198)
set(PEPPER_INSPIRE_TEXKEY Bothmann:2023gew)
set(RELEASE_DATE 2026-12-03)
set(PEPPER_REPOSITORY "https://gitlab.com/spice-mc/pepper")

list(APPEND CMAKE_MESSAGE_CONTEXT "pepper")

list(APPEND CMAKE_MESSAGE_CONTEXT "build")
include(CMake/PrintSystemInformation.cmake)
include(CMake/ConfigureBuildType.cmake)
list(POP_BACK CMAKE_MESSAGE_CONTEXT)

# generic options that might be shared with external dependencies
option(BUILD_SHARED_LIBS               "Build using shared libraries"     FALSE)
if (BUILD_SHARED_LIBS)
  # Always enable PIC when building shared libraries:
  # - On Linux, it is required, otherwise the build will fail.
  # - On macOS, it is not required, but it also does not hurt.
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# options to disable optional external packages
option(PEPPER_HepMC3_DISABLED          "Disables HepMC3 support."         FALSE)
option(PEPPER_HDF5_DISABLED            "Disables HDF5 support."           FALSE)
option(PEPPER_MPI_DISABLED             "Disables MPI support."            FALSE)
option(PEPPER_LHAPDF_DISABLED          "Disables LHAPDF support."         FALSE)
option(PEPPER_PYTHON_BINDINGS_DISABLED "Disables Python bindings."        FALSE)

# options to disable optional targets
option(PEPPER_DOCUMENTATION_DISABLED   "Disables all documentation."      FALSE)
option(PEPPER_MANPAGES_DISABLED        "Disables building man pages."     FALSE)
option(PEPPER_MANUAL_DISABLED          "Disables building the manual."    TRUE)
option(PEPPER_DOXYGEN_DISABLED         "Disables building doxygen pages." TRUE)
option(PEPPER_ENABLE_INTEGRATION       "Enables integration testing."     TRUE)
option(PEPPER_ENABLE_COVERAGE          "Enables code coverage reporting." FALSE)

# options for instrumentation
option(PEPPER_CLANG_TIDY_ENABLED       "Enables clang-tidy support."      FALSE)
option(PEPPER_CPPCHECK_ENABLED         "Enables cppcheck support."        FALSE)

# other options
option(PEPPER_DATA_FETCHING_ENABLED
  "Enables fetching and installing process data."
  TRUE)
option(PEPPER_STANDALONE_SOURCE_PACKAGE_ENABLED
  "Configures the \"package_source\" target to create a standalone package."
  FALSE)
# experimental options for cross-event SIMD on host backends, see
# src/array_layout.h and the "Configuring Kokkos" guide in the manual
option(PEPPER_HOST_LAYOUT_LEFT
  "Uses Kokkos::LayoutLeft for event data on host backends (experimental)."
  FALSE)
option(PEPPER_SIMD_ENABLED
  "Configures cross-event SIMD on host backends (experimental)."
  FALSE)
# SIMD loads consecutive events of one event-data column into a vector
# register, which requires the event index to be stride-1.
if (PEPPER_SIMD_ENABLED)
  set(PEPPER_HOST_LAYOUT_LEFT ON)
endif()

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
set(PEPPER_INSTALL_DATADIR "${CMAKE_INSTALL_DATADIR}/pepper")
set(PEPPER_INSTALL_FULL_DATADIR "${CMAKE_INSTALL_FULL_DATADIR}/pepper")

if (CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  # we do not build this as an external dependency

  # support folders in IDEs
  set_property(GLOBAL PROPERTY USE_FOLDERS ON)

  # enable testing
  include(CTest)

endif()

# Automatically set `RPATH` to be used when installing,
# but only if it's not a system directory,
# cf. https://gitlab.kitware.com/cmake/community/-/wikis/doc/cmake/RPATH-handling
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
list(FIND CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES "${CMAKE_INSTALL_FULL_LIBDIR}" isSystemDir)
if("${isSystemDir}" STREQUAL "-1")
  set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_FULL_LIBDIR}")
endif()

set(CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/CMake/Modules")

include(CMake/EnablePython.cmake)

# Enable Python bindings. This has to be done before finding
# other dependencies, as they may require position-independent code.
include(CMake/EnablePybind11.cmake)

# enable features and non-optional external dependencies
include(CMake/DetermineGitVersion.cmake)
include(CMake/ConfigureCPack.cmake)
include(CMake/EnableKokkos.cmake)
# check if Kokkos is configured to run on a device target or host (CPU) only
if (Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL
    OR Kokkos_ENABLE_OPENMPTARGET OR Kokkos_ENABLE_OPENACC)
  set(PEPPER_KOKKOS_HOST_ONLY FALSE)
else()
  set(PEPPER_KOKKOS_HOST_ONLY TRUE)
endif()
# allow SIMD only if running on host (CPU) and not on device (GPU)
if (PEPPER_SIMD_ENABLED AND NOT PEPPER_KOKKOS_HOST_ONLY)
  message(FATAL_ERROR
    "PEPPER_SIMD_ENABLED supports host backends (Serial, OpenMP, Threads) "
    "only. It cannot be combined with device backends (CUDA, HIP, SYCL, "
    "OpenMPTarget or OpenACC).")
endif()
if (PEPPER_SIMD_ENABLED)
  include(CMake/CheckKokkosSimd.cmake)
endif()
include(CMake/EnableArgParse.cmake)
include(CMake/EnableMIni.cmake)
include(CMake/EnableRapidFuzz.cmake)
include(CMake/FetchProcessData.cmake)

# try to enable external dependencies and/or features
include(CMake/EnableHepMC3.cmake)
include(CMake/EnableHDF5.cmake)
include(CMake/EnableCppCheck.cmake)
include(CMake/EnableCppTidy.cmake)
include(CMake/EnableLHAPDF.cmake)

# Do compiler feature checks
include(CMake/CheckWorkingStdInfinity.cmake)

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
  DESTINATION "${PEPPER_INSTALL_DATADIR}/"
  )

# Device compiler options for Pepper's own targets
include(CMake/ConfigureHipInlining.cmake)

# Add targets
add_executable(pepper)
add_library(pepperlib)
if (HDF5_FOUND)
  add_library(lheh5_labels)
endif()
target_compile_features(pepper PRIVATE cxx_std_17)
target_compile_features(pepperlib PUBLIC cxx_std_17)
if (HDF5_FOUND)
  target_compile_features(lheh5_labels PUBLIC cxx_std_17)
endif()
set(PEPPER_COMMON_TARGET_PROPERTIES CXX_EXTENSIONS OFF)
if (PEPPER_CLANG_TIDY_ENABLED)
  set(PEPPER_COMMON_TARGET_PROPERTIES ${PEPPER_COMMON_TARGET_PROPERTIES}
    CXX_CLANG_TIDY "${CLANG_TIDY_COMMAND}")
endif()
set_target_properties(pepperlib PROPERTIES
  OUTPUT_NAME pepper
  ${PEPPER_COMMON_TARGET_PROPERTIES})
set_target_properties(pepper PROPERTIES ${PEPPER_COMMON_TARGET_PROPERTIES})
if (HDF5_FOUND)
  set_target_properties(lheh5_labels PROPERTIES ${PEPPER_COMMON_TARGET_PROPERTIES})
endif()

# The event-data layout is part of pepperlib's interface, so targets
# linking it must see the same definition.
if (PEPPER_HOST_LAYOUT_LEFT)
  target_compile_definitions(pepperlib PUBLIC PEPPER_HOST_LAYOUT_LEFT)
endif()
if (PEPPER_SIMD_ENABLED)
  target_compile_definitions(pepperlib PUBLIC PEPPER_SIMD_ENABLED)
endif()

# Link dependencies
target_link_libraries(pepperlib PRIVATE argparse)
target_link_libraries(pepperlib PRIVATE rapidfuzz::rapidfuzz)
if (pybind11_FOUND)
  target_link_libraries(pepperlib PRIVATE pybind11::pybind11 Python3::Python)
endif()
if (HepMC3_FOUND)
  target_link_libraries(pepperlib PRIVATE ${HEPMC3_LIBRARIES})
  # `zstr` is a header-only library. By adding it only
  # to the build interface, we can avoid to expose it to consumers of pepperlib,
  # and thus do not need to install it. A consequence is that we need
  # to explicitly link to `zlib` to make sure that consumers link against it.
  target_link_libraries(pepperlib PRIVATE
    $<BUILD_INTERFACE:zstr::zstr> ZLIB::ZLIB)
endif()
target_link_libraries(pepperlib PRIVATE Kokkos::kokkos)
if (HDF5_FOUND)
  target_link_libraries(pepperlib PRIVATE lheh5_labels)
  # HighFive is a header-only library. By adding it only
  # to the build interface, we can avoid to expose it to consumers of pepperlib,
  # and thus do not need to install it. A consequence is that we need
  # to explicitly link to HDF5 to make sure that consumers link against it.
  target_link_libraries(pepperlib PRIVATE
    $<BUILD_INTERFACE:HighFive::HighFive> HDF5::HDF5)
endif()
if (MPI_FOUND)
  target_link_libraries(pepper MPI::MPI_CXX)
  target_link_libraries(pepperlib PRIVATE MPI::MPI_CXX)
endif()
if (LHAPDF_FOUND)
  target_link_libraries(pepper LHAPDF::lhapdf)
  target_link_libraries(pepperlib PRIVATE LHAPDF::lhapdf)
endif()
target_link_libraries(pepper Kokkos::kokkos)
if (Filesystem_FOUND)
  target_link_libraries(pepper std::filesystem)
endif()
target_link_libraries(pepper pepperlib)

# configure public API
add_subdirectory(include/pepper)
include_directories("${PROJECT_BINARY_DIR}/include")

add_subdirectory(src)
add_subdirectory(docs)
add_subdirectory(examples)
if (HDF5_FOUND)
  add_subdirectory(scripts)
endif()

if(pybind11_FOUND)
  add_subdirectory(pyper)
endif()

if((CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME) AND BUILD_TESTING)
  add_subdirectory(tests)
endif()

# pepper_nlo_check: standalone GPU check binary for the qcdloop-kokkos
# one-loop integrals and (later) the NLO verification harness.
add_executable(pepper_nlo_check src/nlo/nlo_check.cpp src/nlo/vi_dy.cpp src/nlo/dy_real_audit.cpp)
target_compile_features(pepper_nlo_check PRIVATE cxx_std_17)
target_include_directories(pepper_nlo_check PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/qcdloop-kokkos/src/qcdloop)
target_link_libraries(pepper_nlo_check PRIVATE pepperlib Kokkos::kokkos)
install(TARGETS pepper_nlo_check RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Collinear-counterterm splitting kernels: a host analytic test target and a
# GPU self-test translation unit linked into pepper_nlo_check.  The host test
# is intentionally unconditional because the operator build uses
# BUILD_TESTING=OFF; it is small and does not link Kokkos.
add_executable(pepper_nlo_splitting_host_test
  src/nlo/dy_splitting_kernels_host_test.cpp)
target_compile_features(pepper_nlo_splitting_host_test PRIVATE cxx_std_17)
target_compile_definitions(pepper_nlo_splitting_host_test PRIVATE
  PEPPER_NLO_SPLITTING_HOST_ONLY)
target_sources(pepper_nlo_check PRIVATE
  src/nlo/dy_splitting_kernels_gpu.cpp)

# Independent host-only soft-gluon finite-limit audit for the Tier-3
# virtual-remainder decomposition.  Deliberately free of Kokkos so it can
# run on a CPU/login node; --check-soft turns the diagnostic into a gate.
add_executable(pepper_nlo_soft_audit_host_test
  src/nlo/ee3j_soft_audit_host_test.cpp)
target_compile_features(pepper_nlo_soft_audit_host_test PRIVATE cxx_std_17)

# Install targets
install(TARGETS pepper DESTINATION bin)
install(TARGETS pepperlib EXPORT PepperTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILE_SET HEADERS)
if (HDF5_FOUND)
  install(TARGETS lheh5_labels EXPORT PepperTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILE_SET HEADERS)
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
