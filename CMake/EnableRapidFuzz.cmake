# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "rapidfuzz")

if(POLICY CMP0135)
  cmake_policy(PUSH)
  cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(
  rapidfuzz
  URL https://github.com/rapidfuzz/rapidfuzz-cpp/archive/refs/tags/v3.3.3.tar.gz
  URL_HASH MD5=28924db699e9e24ad7995d0c98a65a39
  SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/rapidfuzz-3.3.3"
  PATCH_COMMAND
    # Apply patch to use posix_memalign for aligned allocations on Apple
    # platforms. Without it, rapidfuzz includes the x86-only <mm_malloc.h>
    # whenever libc++ is not used, which breaks e.g. GCC on Apple silicon.
    # The source directory is shared between build directories, so skip the
    # patch if it has already been applied.
    sh -c "patch -p1 -R -s -f --dry-run < '${CMAKE_CURRENT_SOURCE_DIR}/CMake/RapidFuzz-apple-aligned-alloc.patch' > /dev/null || patch -p1 < '${CMAKE_CURRENT_SOURCE_DIR}/CMake/RapidFuzz-apple-aligned-alloc.patch'"
  )
FetchContent_MakeAvailable(rapidfuzz)
if(POLICY CMP0135)
  cmake_policy(POP)
endif()
if (NOT BUILD_SHARED_LIBS)
  install(TARGETS rapidfuzz EXPORT PepperTargets)
endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
