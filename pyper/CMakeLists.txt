# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2024 Taylor Childers <taylor@jtchilders.com>
# SPDX-FileCopyrightText: © 2025 Carla Lopez <calopez@student.ethz.ch>
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

include_directories(${CMAKE_SOURCE_DIR})

pybind11_add_module(_core bindings.cpp)
target_link_libraries(_core PRIVATE pepperlib)
target_compile_definitions(_core PRIVATE VERSION_INFO=${PROJECT_VERSION})

# Install the compiled module into the package directory
install(TARGETS _core DESTINATION ${PYTHON_SITE}/pyper)
install(FILES 
  ${CMAKE_SOURCE_DIR}/pyper/__init__.py
  ${CMAKE_SOURCE_DIR}/pyper/bindings.cpp
  DESTINATION ${PYTHON_SITE}/pyper
  )
