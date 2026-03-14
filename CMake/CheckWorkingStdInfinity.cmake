# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

include(CheckCXXSourceRuns)

check_cxx_source_runs([[
  #include <cmath>
  #include <limits>
  int main() {
    if (!std::numeric_limits<double>::has_infinity)
      return 1;
    double inf = std::numeric_limits<double>::infinity();
    return std::isinf(inf) ? 0 : 1;
  }
]] HAVE_WORKING_STD_INFINITY)
