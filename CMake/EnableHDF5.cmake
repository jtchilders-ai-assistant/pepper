# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2023 Max Knobbe
# SPDX-FileCopyrightText: © 2024 Joshua Isaacson
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "hdf5")

if (NOT PEPPER_HDF5_DISABLED)

  set(HDF5_PREFER_PARALLEL true)
  find_package(HDF5 QUIET)

  if (HDF5_FOUND)

    message(STATUS "This build will use HDF5 support.")

    # turn off everything we can before fetching HighFive
    set(HIGHFIVE_UNIT_TESTS Off CACHE STRING "Enable unit tests (requires Catch2 to be present)")
    mark_as_advanced(HIGHFIVE_UNIT_TESTS)
    set(HIGHFIVE_EXAMPLES Off)
    set(HIGHFIVE_BUILD_DOCS Off)
    set(HIGHFIVE_USE_BOOST Off)

    # make HighFive available
    FetchContent_Declare(
      highfive
      GIT_REPOSITORY https://github.com/highfive-devs/highfive
      GIT_TAG v2.10.1
      SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/highfive"
      # apply patch to fix a CMake deprecation warning for the old minimum
      # version requirement used by HighFive v2.10.1; we simply replace it
      # with our own more recent version requirement
      PATCH_COMMAND git apply "${CMAKE_CURRENT_SOURCE_DIR}/CMake/HDF5-cmake-deprecation.patch"
      # use UPDATE_DISCONNECTED to prevent the patch from being applied (and
      # then fail) again under certain conditions, see
      # https://stackoverflow.com/questions/73718516/modifying-or-injecting-headers-after-fetching-a-git-repo-using-fetchcontent
      UPDATE_DISCONNECTED On
      )
    # WORKAROUND: Use the following instead of FetchContent_MakeAvailable,
    # because EXCLUDE_FROM_ALL needs to be added via an explicit call to
    # add_subdirectory before CMake 3.28 (which we do not require yet).
    # See https://stackoverflow.com/questions/65527126/disable-install-for-fetchcontent
    FetchContent_GetProperties(highfive)
    if(NOT highfive_POPULATED)
      if(POLICY CMP0169)
        # suppress deprecation warning for FetchContent_Populate;
        # CMake 3.28 (see discussion above) is quite new (2023-12-06),
        # so we should wait a bit longer until it's more widely available
        cmake_policy(PUSH)
        cmake_policy(SET CMP0169 OLD)
      endif()
      FetchContent_Populate(highfive)
      if(POLICY CMP0169)
        cmake_policy(POP)
      endif()
      add_subdirectory(${highfive_SOURCE_DIR} ${highfive_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
    if (NOT BUILD_SHARED_LIBS)
      install(TARGETS HighFive libheaders libdeps EXPORT PepperTargets)
    endif()

  else()

    message(STATUS "This build will not use HDF5 (not found).")

  endif()

else()

  message(STATUS "This build will not use HDF5 support (disabled by user).")
  set(HDF5_FOUND 0)

endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
