# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "mini")

if(POLICY CMP0135)
  cmake_policy(PUSH)
  cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(
  mini
  URL https://github.com/metayeti/mINI/archive/refs/tags/0.9.18.tar.gz
  URL_HASH MD5=137fff7286f0710557dd6d3f08eb7e47
  SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/mini-0.9.18"
  # Patches already applied to the (shared) source directory are skipped.
  PATCH_COMMAND
    sh "${CMAKE_CURRENT_SOURCE_DIR}/CMake/apply-patch-once.sh"
      # Fix a CMake deprecation warning for the old minimum version
      # requirement used by MIni v0.9.18; we simply replace it with our own
      # more recent version requirement.
      "${CMAKE_CURRENT_SOURCE_DIR}/CMake/MIni-cmake-deprecation.patch"
      # Add an `update()` method. This is the same as `read()`, but does not
      # clear the passed INI structure before reading settings from the file.
      "${CMAKE_CURRENT_SOURCE_DIR}/CMake/MIni-update.patch"
  )
FetchContent_MakeAvailable(mini)
if(POLICY CMP0135)
  cmake_policy(POP)
endif()
include_directories(BEFORE SYSTEM "${mini_SOURCE_DIR}/src")

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
