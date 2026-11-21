# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# This snippet is adapted from:
# https://kokkos.org/kokkos-core-wiki/get-started/integrating-kokkos-into-your-cmake-project.html#supporting-both-external-and-embedded-kokkos

list(APPEND CMAKE_MESSAGE_CONTEXT "kokkos")

 # Try to find a user-installed Kokkos first
find_package(Kokkos CONFIG)

if(Kokkos_FOUND)

    message(STATUS "Found Kokkos: ${Kokkos_DIR} (version \"${Kokkos_VERSION}\")")
    set(PEPPER_KOKKOS_EMBEDDED FALSE)

    # Check that required features are enabled
    kokkos_check(DEVICES CUDA RETURN_VALUE HAS_CUDA)
    if (HAS_CUDA)
      kokkos_check(OPTIONS CUDA_LAMBDA CUDA_CONSTEXPR)
    endif()

    include(CMake/FixMacPortsKokkos.cmake)
    install(
      FILES "${PROJECT_SOURCE_DIR}/CMake/FixMacPortsKokkos.cmake"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Pepper/Utilities")

else()

    message(STATUS "Kokkos not found externally. Fetching via FetchContent.")
    set(PEPPER_KOKKOS_EMBEDDED TRUE)

    # Since consumers of (a static) pepperlib need to link against Kokkos,
    # it needs to be installed. But it should be installed
    # in a private location, to avoid installing directly
    # into potential search paths.
    set(PEPPER_KOKKOS_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/pepper/kokkos")
    set(PEPPER_KOKKOS_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}/${PEPPER_KOKKOS_INSTALL_DIR}")

    # Enable required features
    if(Kokkos_ENABLE_CUDA)
      set(Kokkos_ENABLE_CUDA_LAMBDA On CACHE BOOL "Kokkos: Enable CUDA lambda support" FORCE)
      set(Kokkos_ENABLE_CUDA_CONSTEXPR On CACHE BOOL "Kokkos: Enable CUDA constexpr support" FORCE)
    endif()

    if(POLICY CMP0135)
      cmake_policy(PUSH)
      cmake_policy(SET CMP0135 NEW)
    endif()
    FetchContent_Declare(
        Kokkos
        URL https://github.com/kokkos/kokkos/releases/download/5.0.1/kokkos-5.0.1.tar.gz
        URL_HASH SHA256=cf7d8515ca993229929be9f051aecd8f93cde325adac8a4f82ed6848adace218
        SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/Kokkos-5.0.1"
        # Patch to remove hard-coded include installation directory; it is
        # skipped if already applied to the (shared) source directory
        PATCH_COMMAND
          sh "${CMAKE_CURRENT_SOURCE_DIR}/CMake/apply-patch-once.sh"
            "${CMAKE_CURRENT_SOURCE_DIR}/CMake/Kokkos-include-install-dir.patch"
    )
    if(POLICY CMP0135)
      cmake_policy(POP)
    endif()

    # Temporarily store installation locations
    set(PEPPER_INSTALL_BINDIR "${CMAKE_INSTALL_BINDIR}")
    set(PEPPER_INSTALL_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
    set(PEPPER_INSTALL_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")

    # Make sure Kokkos installs into a private location
    set(CMAKE_INSTALL_BINDIR "${PEPPER_KOKKOS_INSTALL_DIR}/${PEPPER_INSTALL_BINDIR}")
    set(CMAKE_INSTALL_LIBDIR "${PEPPER_KOKKOS_INSTALL_DIR}/${PEPPER_INSTALL_LIBDIR}")
    set(CMAKE_INSTALL_INCLUDEDIR "${PEPPER_KOKKOS_INSTALL_DIR}/${PEPPER_INSTALL_INCLUDEDIR}")

    FetchContent_MakeAvailable(Kokkos)

    # Reset 
    set(CMAKE_INSTALL_LIBDIR "${PEPPER_INSTALL_LIBDIR}")
    set(CMAKE_INSTALL_BINDIR "${PEPPER_INSTALL_BINDIR}")
    set(CMAKE_INSTALL_INCLUDEDIR "${PEPPER_INSTALL_INCLUDEDIR}")
    unset(PEPPER_INSTALL_BINDIR)
    unset(PEPPER_INSTALL_LIBDIR)
    unset(PEPPER_INSTALL_INCLUDEDIR)

    list(APPEND CMAKE_INSTALL_RPATH
      "${PEPPER_KOKKOS_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}")

endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
