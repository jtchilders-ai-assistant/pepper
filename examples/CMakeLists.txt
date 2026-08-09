# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2025 Carla Lopez
# SPDX-FileCopyrightText: © 2026 Max Knobbe
#
# SPDX-License-Identifier: GPL-3.0-or-later

install(
  FILES defaults.ini pp_jj.ini pp_eej.ini
  DESTINATION share/pepper/examples)

install(
  FILES ppzz/ppeemumu.ini
  DESTINATION share/pepper/examples/ppzz)
