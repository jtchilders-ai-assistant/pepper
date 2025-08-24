/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_DIAGNOSTICS_H
#define PEPPER_DIAGNOSTICS_H

#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include "bitmask/bitmask.h"
PEPPER_SUPPRESS_WARNINGS_POP

#include <string>

enum class Diagnostic {
  none = 0,
  timing = 1,
  negative_events = 1<<1,
  nan_events = 1<<2,
  optimisation = 1<<3,
  unweighting = 1<<4,
  phase_space = 1<<5
};
BITMASK_DEFINE_MAX_ELEMENT(Diagnostic, phase_space)
using Diagnostics = bitmask::bitmask<Diagnostic>;
Diagnostics to_diagnostics(const std::string&);

#endif
