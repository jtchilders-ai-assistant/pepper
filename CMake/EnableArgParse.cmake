# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "argparse")

option(ARGPARSE_INSTALL "Include an install target" Off)
option(ARGPARSE_BUILD_TESTS "Build tests" Off)
option(ARGPARSE_BUILD_SAMPLES "Build samples" Off)
mark_as_advanced(ARGPARSE_INSTALL ARGPARSE_BUILD_TESTS ARGPARSE_BUILD_SAMPLES)

if(POLICY CMP0135)
  cmake_policy(PUSH)
  cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(
  argparse
  URL https://github.com/p-ranav/argparse/archive/refs/tags/v3.2.tar.gz
  URL_HASH MD5=9a536026d9d565d362e57c7dd7224a4c
  SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/argparse"
  )
FetchContent_MakeAvailable(argparse)
if(POLICY CMP0135)
  cmake_policy(POP)
endif()
if (NOT BUILD_SHARED_LIBS)
  install(TARGETS argparse EXPORT PepperTargets)
endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
