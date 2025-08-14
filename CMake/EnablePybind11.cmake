# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2024 Taylor Childers <taylor@jtchilders.com>
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "python_bindings")

set(pybind11_FOUND FALSE)

if (NOT PEPPER_PYTHON_BINDINGS_DISABLED)

  find_package(pybind11 CONFIG)

  if (pybind11_FOUND)
    message(STATUS "This build will include Python bindings (using pybind11).")
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)

    # Find relative import path for the installed python bindings module.
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c "if True:
      from distutils import sysconfig as sc
      print(sc.get_python_lib(prefix='', plat_specific=True))"
      OUTPUT_VARIABLE PYTHON_SITE
      OUTPUT_STRIP_TRAILING_WHITESPACE
      )
    message(STATUS "Pyper module will be installed in ${CMAKE_INSTALL_PREFIX}/${PYTHON_SITE}/pyper.")

  else()
    message(STATUS
      "This build will not include Python bindings (pybind11 not found).")
  endif()

else()

  message(STATUS
    "This build will not include Python bindings (disabled by user).")

endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
