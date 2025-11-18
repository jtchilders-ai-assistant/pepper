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
  # apply patch to fix a CMake deprecation warning for the old minimum
  # version requirement used by MIni v0.9.18; we simply replace it
  # with our own more recent version requirement
  PATCH_COMMAND patch -p1 < "${CMAKE_CURRENT_SOURCE_DIR}/CMake/MIni-cmake-deprecation.patch"
  # use UPDATE_DISCONNECTED to prevent the patch from being applied (and
  # then fail) again under certain conditions, see
  # https://stackoverflow.com/questions/73718516/modifying-or-injecting-headers-after-fetching-a-git-repo-using-fetchcontent
  UPDATE_DISCONNECTED On
  )
FetchContent_MakeAvailable(mini)
if(POLICY CMP0135)
  cmake_policy(POP)
endif()
include_directories(BEFORE SYSTEM "${mini_SOURCE_DIR}/src")

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
