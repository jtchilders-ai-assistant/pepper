# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

find_program(JUPYTERBOOK_COMMAND NAMES jupyter-book)

if (JUPYTERBOOK_COMMAND)

  message(STATUS "This build will build the manual using jupyter-book.")

  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

  # use dummy OUTPUT, such that the command is always run, since jupyter-book
  # can figure out by itself if it needs to update anything
  add_custom_command(
    OUTPUT "dummy-build"
    COMMAND "${JUPYTERBOOK_COMMAND}" build
    --path-output="${CMAKE_CURRENT_BINARY_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )

  add_custom_target(
    manual ALL
    DEPENDS "dummy-build"
  )

  # use dummy OUTPUT, such that the command is always run, as is appropriate
  # for a "clean" target
  add_custom_command(
    OUTPUT "dummy-clean"
    COMMAND "${JUPYTERBOOK_COMMAND}" clean
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )

  add_custom_target(
    manual-clean
    DEPENDS "dummy-clean"
  )

  install(
    DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/_build/html"
    DESTINATION "${CMAKE_INSTALL_DOCDIR}"
  )

else()

  message(STATUS "This build will not make the manual (jupyter-book not found).")

endif()
