# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# This snippet is adapted from:
# https://kokkos.org/kokkos-core-wiki/get-started/integrating-kokkos-into-your-cmake-project.html#supporting-both-external-and-embedded-kokkos

list(APPEND CMAKE_MESSAGE_CONTEXT "kokkos")
set(PEPPER_KOKKOS_EMBEDDED FALSE)
find_package(Kokkos CONFIG) # Try to find Kokkos externally
if(Kokkos_FOUND)
    message(STATUS "Found Kokkos: ${Kokkos_DIR} (version \"${Kokkos_VERSION}\")")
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
        URL https://github.com/kokkos/kokkos/releases/download/4.5.01/kokkos-4.5.01.tar.gz
        URL_HASH SHA256=52d003ffbbe05f30c89966e4009c017efb1662b02b2b73190670d3418719564c
        SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/Kokkos"
    )
    # WORKAROUND: Use the following instead of FetchContent_MakeAvailable,
    # because EXCLUDE_FROM_ALL needs to be added via an explicit call to
    # add_subdirectory before CMake 3.28 (which we do not require yet).
    # See https://stackoverflow.com/questions/65527126/disable-install-for-fetchcontent
    FetchContent_GetProperties(Kokkos)
    if(NOT Kokkos_POPULATED)
      if(POLICY CMP0169)
        # suppress deprecation warning for FetchContent_Populate;
        # CMake 3.28 (see discussion above) is quite new (2023-12-06),
        # so we should wait a bit longer until it's more widely available
        cmake_policy(PUSH)
        cmake_policy(SET CMP0169 OLD)
      endif()
      FetchContent_Populate(Kokkos)
      if(POLICY CMP0169)
        cmake_policy(POP)
      endif()
      add_subdirectory(${kokkos_SOURCE_DIR} ${kokkos_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
    if(POLICY CMP0135)
      cmake_policy(POP)
    endif()
    set(PEPPER_KOKKOS_EMBEDDED TRUE)
endif()
list(POP_BACK CMAKE_MESSAGE_CONTEXT)
