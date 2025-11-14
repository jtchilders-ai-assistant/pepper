# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "mini")

FetchContent_Declare(
  mini
  GIT_REPOSITORY https://github.com/pulzed/mINI.git
  GIT_TAG 0.9.14
  SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/mini"
  )
FetchContent_MakeAvailable(mini)
include_directories(BEFORE SYSTEM "${mini_SOURCE_DIR}/src")

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
