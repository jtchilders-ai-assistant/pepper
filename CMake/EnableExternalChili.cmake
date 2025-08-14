# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "external_chili")

set(Chili_FOUND 0)
if (PEPPER_Chili_DISABLED)

  message(STATUS "Disable external Chili library support (PEPPER_Chili_DISABLED=TRUE)")

else()

  message(CHECK_START "Finding external Chili library")
  find_package(Chili QUIET)

  if (Chili_FOUND)

    message(CHECK_PASS "found")

  else()

    message(CHECK_FAIL "not found, will build without external Chili support")

  endif()

endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
