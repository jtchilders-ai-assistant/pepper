# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2024 Joshua Isaacson
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "hepmc")

if (NOT PEPPER_HepMC3_DISABLED)

  find_package(HepMC3 3.02.04 QUIET)

  if (HepMC3_FOUND)

    message(STATUS "This build will use HepMC3.")
    include_directories("${HEPMC3_INCLUDE_DIR}")

    # make zstr available for compressing on the fly
    find_package(ZLIB 1.2.3 REQUIRED)
    if(POLICY CMP0135)
      cmake_policy(PUSH)
      cmake_policy(SET CMP0135 NEW)
    endif()
    FetchContent_Declare(
      zstr
      URL https://github.com/mateidavid/zstr/archive/refs/tags/v1.1.0.tar.gz
      URL_HASH SHA256=b77ef8b961233a100a34da588962a95a2f3b00c9b2dc0ea67100b36ec72128af
      SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/zstr-1.1.0"
      )
    FetchContent_MakeAvailable(zstr)
    if(POLICY CMP0135)
      cmake_policy(POP)
    endif()

  else()

    message(STATUS "This build will not use HepMC3 (not found).")

  endif()

else()

  message(STATUS "This build will not use HepMC3 support (disabled by user).")
  set(HepMC3_FOUND 0)

endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
