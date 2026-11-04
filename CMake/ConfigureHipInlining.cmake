# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# ROCm compilers before 7.0 do not inline the recursion kernel completely:
# part of it ends up in a called function that spills registers to scratch
# memory, and some builds of it abort at run time with
# HSA_STATUS_ERROR_INVALID_ISA for large batch sizes (seen with ROCm 6.4.1 on
# the MI300A). Turning off device function calls makes the compiler inline all
# device code into the kernels, as ROCm 7 does on its own.

if (NOT Kokkos_ENABLE_HIP)
  return()
endif()

list(APPEND CMAKE_MESSAGE_CONTEXT "hip")

get_filename_component(PEPPER_HIP_COMPILER_DIR "${CMAKE_CXX_COMPILER}" REALPATH)
get_filename_component(PEPPER_HIP_COMPILER_DIR "${PEPPER_HIP_COMPILER_DIR}" DIRECTORY)
find_package(hip CONFIG QUIET
  HINTS "${PEPPER_HIP_COMPILER_DIR}/.." "$ENV{ROCM_PATH}")

if (NOT hip_FOUND)
  message(STATUS "Could not determine the ROCm version, device function calls stay enabled.")
elseif (hip_VERSION VERSION_LESS 7)
  message(STATUS "ROCm ${hip_VERSION}: disabling device function calls "
    "(-mllvm -amdgpu-function-calls=false).")
  add_compile_options("SHELL:-mllvm -amdgpu-function-calls=false")
endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
