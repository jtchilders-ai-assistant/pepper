// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "diagnostics.h"

#include "utilities.h"

Diagnostics to_diagnostics(const std::string& s)
{
  Diagnostics opts;
  for (auto diagnostic : split(s, ',')) {
    trim(diagnostic);
    if (case_insensitive_begins_with(diagnostic, "no")) {
      break;
    }
    if (case_insensitive_begins_with(diagnostic, "all")) {
      opts.enable_all();
      break;
    }
    if (case_insensitive_begins_with(diagnostic, "tim")) {
      opts |= Diagnostic::timing;
      continue;
    }
    if (case_insensitive_begins_with(diagnostic, "negative")) {
      opts |= Diagnostic::negative_events;
      continue;
    }
    if (case_insensitive_begins_with(diagnostic, "NaN")) {
      opts |= Diagnostic::nan_events;
      continue;
    }
    if (case_insensitive_begins_with(diagnostic, "optim")) {
      opts |= Diagnostic::optimisation;
      continue;
    }
    if (case_insensitive_begins_with(diagnostic, "unweight")) {
      opts |= Diagnostic::unweighting;
      continue;
    }
    if (case_insensitive_begins_with(diagnostic, "phase")) {
      opts |= Diagnostic::phase_space;
      continue;
    }
    throw std::invalid_argument {"`" + s +
                                 "' can not be translated to a diagnostic."};
  }
  return opts;
}
