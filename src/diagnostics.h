// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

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
BITMASK_DEFINE_MAX_ELEMENT(Diagnostic, nan_events)
using Diagnostics = bitmask::bitmask<Diagnostic>;
Diagnostics to_diagnostics(const std::string&);

#endif
