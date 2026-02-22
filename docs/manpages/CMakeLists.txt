# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# The version suffixes do not necessarily correspond to the ronn/ronn-ng
# version, but potentially to the ruby version (e.g. when installing one of the
# versioned rb*-ronn-ng package using MacPorts).
find_program(RONN_COMMAND NAMES ronn ronn-2.7 ronn-3.0 ronn-3.1 ronn-3.2 ronn-3.3)

if (RONN_COMMAND)

  message(STATUS "This build will generate man files using ronn.")

  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

  add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/pepper.1"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/pepper.1.ronn"
    COMMAND "${RONN_COMMAND}"
    --roff
    --output-dir="${CMAKE_CURRENT_BINARY_DIR}"
    --manual="${PROJECT_NAME} v${PROJECT_VERSION} Manual"
    --organization="Pepper Collaboration"
    --date="${RELEASE_DATE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/pepper.1.ronn"
  )

  add_custom_target(
    manpages ALL
    DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/pepper.1"
  )

  install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/pepper.1"
    DESTINATION ${CMAKE_INSTALL_MANDIR}/man1
  )

else()

  message(STATUS "This build will not generate man files (ronn not found).")

endif()
