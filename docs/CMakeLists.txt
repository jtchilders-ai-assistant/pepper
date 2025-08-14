# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2024 Joshua Isaacson <isaacson@fnal.gov>
#
# SPDX-License-Identifier: GPL-3.0-or-later

if (NOT PEPPER_DOCUMENTATION_DISABLED)

  if(NOT PEPPER_MANPAGES_DISABLED)
    add_subdirectory(manpages)
  else()
    message(STATUS "This build will not make manpages (disabled by user).")
  endif()
  if(NOT PEPPER_MANUAL_DISABLED)
    add_subdirectory(manual)
  else()
    message(STATUS "This build will not make the manual (disabled by user).")
  endif()

else()

  message(STATUS "This build will not make any documentation (disabled by user).")

endif()
