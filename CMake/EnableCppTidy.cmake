# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "cpptidy")

if (PEPPER_CLANG_TIDY_ENABLED)
  find_program(CLANG_TIDY_COMMAND NAMES clang-tidy REQUIRED)
  message(STATUS "This build will check source files using clang-tidy.")
endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
