# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "rapidfuzz")

FetchContent_Declare(
  rapidfuzz
  GIT_REPOSITORY https://github.com/rapidfuzz/rapidfuzz-cpp.git
  GIT_TAG v3.3.3
  SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/rapidfuzz"
  )
FetchContent_MakeAvailable(rapidfuzz)
if (NOT BUILD_SHARED_LIBS)
  install(TARGETS rapidfuzz EXPORT PepperTargets)
endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
