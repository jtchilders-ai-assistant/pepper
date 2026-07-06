// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/policies.h"
#include <cassert>
#include <stdexcept>

namespace Pepper {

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

std::string to_string(Scale_setter_kind k)
{
  switch (k) {
  case Scale_setter_kind::m_Z2:
    return "m_Z^2";
  case Scale_setter_kind::m_W2:
    return "m_W^2";
  case Scale_setter_kind::m_t2:
    return "m_t^2";
  case Scale_setter_kind::H_Tp2:
    return "H_Tp^2";
  case Scale_setter_kind::H_Tp2_over_2:
    return "H_Tp^2/2";
  case Scale_setter_kind::H_T2_over_2:
    return "H_T^2/2";
  case Scale_setter_kind::H_TM2_over_2:
    return "H_TM^2/2";
  case Scale_setter_kind::Sherpa_default_hh:
    return "Sherpa_default_hh";
  }
  assert(false);
  return "Unknown";
}

Scale_setter_kind to_scale_setter_kind(const std::string& s)
{
  if (s == "m_Z^2")             return Scale_setter_kind::m_Z2;
  if (s == "m_W^2")             return Scale_setter_kind::m_W2;
  if (s == "m_t^2")             return Scale_setter_kind::m_t2;
  if (s == "H_Tp^2")            return Scale_setter_kind::H_Tp2;
  if (s == "H_Tp^2/2")          return Scale_setter_kind::H_Tp2_over_2;
  if (s == "H_T^2/2")           return Scale_setter_kind::H_T2_over_2;
  if (s == "H_TM^2/2")          return Scale_setter_kind::H_TM2_over_2;
  if (s == "Sherpa_default_hh") return Scale_setter_kind::Sherpa_default_hh;
  throw std::invalid_argument {
      "`" + s + "' can not be translated to a scale setter kind."};
}

} // namespace Pepper
