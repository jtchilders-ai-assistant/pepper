# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "build")

# For reference, the default CMake configurations and their initial flags are:
#
# ```
# - Release="-O3 -DNDEBUG"
# - Debug="-g"
# - RelWithDebInfo="-O2 -g -DNDEBUG"
# - MinSizeRel="-Os -DNDEBUG"
# ```
#
# This information has been found using:
#
# ```cmake
#   include(CMakePrintHelpers)
#   cmake_print_variables(CMAKE_CXX_FLAGS_RELEASE
#     CMAKE_CXX_FLAGS_DEBUG
#     CMAKE_CXX_FLAGS_RELWITHDEBINFO
#     CMAKE_CXX_FLAGS_MINSIZEREL)
# ```
#
# Below, we define our own, "Trace", which is suited e.g. to generate flame
# graphs, and "Asan", which enables address sanitizer checks.

# Define all allowed build types (standard and custom)
set(ALLOWED_BUILD_TYPES 
  "Release" 
  "Debug" 
  "RelWithDebInfo" 
  "MinSizeRel"
  "Asan"              # Custom: Debug with address sanitizer enabled
  "Trace"             # Custom: RelWithDebInfo without frame pointer omission
)

# Report the target system and architecture
message(STATUS "The build target is ${CMAKE_SYSTEM_NAME}"
  " v${CMAKE_SYSTEM_VERSION} (${CMAKE_SYSTEM_PROCESSOR})")

# Set a default build type if none was specified
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'RelWithDebInfo' as none was specified.")
  set(CMAKE_BUILD_TYPE RelWithDebInfo
      CACHE STRING "Choose the type of build." FORCE)
else()
  # Validate the build type
  if(NOT CMAKE_BUILD_TYPE IN_LIST ALLOWED_BUILD_TYPES)
    list(JOIN ALLOWED_BUILD_TYPES ", " ALLOWED_BUILD_TYPES_OUTPUT)
    message(FATAL_ERROR
      "CMAKE_BUILD_TYPE can only be one of the following:\n"
      "     ${ALLOWED_BUILD_TYPES_OUTPUT}.\n"
      "The current value is \"${CMAKE_BUILD_TYPE}\".")
  endif()
  message(STATUS "This is a ${CMAKE_BUILD_TYPE} build.")
endif()

# Set the possible values of build type for `cmake-gui` and `ccmake`
set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS ${ALLOWED_BUILD_TYPES})

# Set Asan compiler flags
set(CMAKE_C_FLAGS_ASAN
  "${CMAKE_C_FLAGS_DEBUG} -fsanitize=address -fno-omit-frame-pointer" CACHE STRING
  "Flags used by the C compiler for Asan build type or configuration." FORCE)
set(CMAKE_CXX_FLAGS_ASAN
  "${CMAKE_CXX_FLAGS_DEBUG} -fsanitize=address -fno-omit-frame-pointer" CACHE STRING
  "Flags used by the C++ compiler for Asan build type or configuration." FORCE)
set(CMAKE_EXE_LINKER_FLAGS_ASAN
  "${CMAKE_EXE_LINKER_FLAGS_DEBUG} -fsanitize=address" CACHE STRING
  "Linker flags to be used to create executables for Asan build type." FORCE)
set(CMAKE_SHARED_LINKER_FLAGS_ASAN
  "${CMAKE_SHARED_LINKER_FLAGS_DEBUG} -fsanitize=address" CACHE STRING
  "Linker lags to be used to create shared libraries for Asan build type." FORCE)

# Set Trace compiler flags
set(CMAKE_C_FLAGS_TRACE
  "${CMAKE_C_FLAGS_RELWITHDEBINFO} -fno-omit-frame-pointer" CACHE STRING
  "Flags used by the C compiler for Asan build type or configuration." FORCE)
set(CMAKE_CXX_FLAGS_TRACE
  "${CMAKE_CXX_FLAGS_RELWITHDEBINFO} -fno-omit-frame-pointer" CACHE STRING
  "Flags used by the C++ compiler for Asan build type or configuration." FORCE)

add_compile_options(-Wall -Wextra -Wshadow)

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
