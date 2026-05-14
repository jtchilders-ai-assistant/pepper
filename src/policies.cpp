// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/policies.h"
#include <cassert>

using namespace Pepper;

std::string to_string(Helicity_treatment t)
{
  switch (t) {
  case Helicity_treatment::sampled:
    return "Sampling";
  case Helicity_treatment::summed:
    return "Summing";
  case Helicity_treatment::fixed:
    return "Constant";
  }
  assert(false);
  return "Unknown";
}

std::string to_string(Process_treatment t)
{
  switch (t) {
  case Process_treatment::sampled:
    return "Sampling";
  case Process_treatment::summed:
    return "Summing";
  case Process_treatment::fixed:
    return "Constant";
  }
  assert(false);
  return "Unknown";
}

std::string to_string(Verbosity v)
{
  switch (v) {
  case Verbosity::error:
    return "error";
  case Verbosity::warn:
    return "warn";
  case Verbosity::info:
    return "info";
  case Verbosity::verbose:
    return "verbose";
  case Verbosity::debug:
    return "debug";
  }
  assert(false);
  return "Unknown";
}
