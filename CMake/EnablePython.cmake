# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

list(APPEND CMAKE_MESSAGE_CONTEXT "python")

if((NOT PEPPER_PYTHON_BINDINGS_DISABLED) OR BUILD_TESTING)
  find_package(Python3 COMPONENTS Interpreter Development)
endif()

list(POP_BACK CMAKE_MESSAGE_CONTEXT)
