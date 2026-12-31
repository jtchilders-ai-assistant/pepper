// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/policies.h"

#include "print.h"

#include <cassert>
#include <sstream>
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
  case Scale_setter_kind::hadronic_H_T2:
    return "hadronic_H_T^2";
  case Scale_setter_kind::inclusive_H_T2:
    return "inclusive_H_T^2";
  case Scale_setter_kind::H_Tp2:
    return "H_Tp^2";
  case Scale_setter_kind::H_TM2:
    return "H_TM^2";
  case Scale_setter_kind::H_TMp2:
    return "H_TMp^2";
  case Scale_setter_kind::Sherpa_default_hh:
    return "Sherpa_default_hh";
  case Scale_setter_kind::Sherpa_ttbar:
    return "Sherpa_ttbar";
  }
  assert(false);
  return "Unknown";
}

Scale_setter_kind to_scale_setter_kind(const std::string& s)
{
  if (s == "m_Z^2")             return Scale_setter_kind::m_Z2;
  if (s == "m_W^2")             return Scale_setter_kind::m_W2;
  if (s == "m_t^2")             return Scale_setter_kind::m_t2;
  if (s == "hadronic_H_T^2")    return Scale_setter_kind::hadronic_H_T2;
  if (s == "inclusive_H_T^2")   return Scale_setter_kind::inclusive_H_T2;
  if (s == "H_Tp^2")            return Scale_setter_kind::H_Tp2;
  if (s == "H_TM^2")            return Scale_setter_kind::H_TM2;
  if (s == "H_TMp^2")           return Scale_setter_kind::H_TMp2;
  if (s == "Sherpa_default_hh") return Scale_setter_kind::Sherpa_default_hh;
  if (s == "Sherpa_ttbar")      return Scale_setter_kind::Sherpa_ttbar;

  // `H_T^2' predates the hadronic/inclusive split and keeps its old meaning
  if (s == "H_T^2") {
    INFO("Reading `H_T^2' as `hadronic_H_T^2'."
         " For the inclusive H_T, use `inclusive_H_T^2'.");
    return Scale_setter_kind::hadronic_H_T2;
  }

  throw std::invalid_argument {
      "`" + s + "' can not be translated to a scale setter kind."};
}

std::string to_string(const Scale_setter_spec& spec)
{
  if (spec.divisor == 1.0)
    return to_string(spec.kind);
  std::ostringstream out;
  out << to_string(spec.kind) << '/' << spec.divisor;
  return out.str();
}

Scale_setter_spec to_scale_setter_spec(const std::string& s)
{
  // A trailing `/<number>' is the divisor; the names carry no slash.
  const std::string::size_type slash {s.rfind('/')};
  if (slash == std::string::npos)
    return {to_scale_setter_kind(s), 1.0};

  const std::string tail {s.substr(slash + 1)};
  double divisor {0.0};
  std::size_t consumed {0};
  try {
    divisor = std::stod(tail, &consumed);
  } catch (const std::logic_error&) {
    consumed = 0;
  }
  if (consumed != tail.size() || tail.empty())
    throw std::invalid_argument {
        "The scale divisor in `" + s + "' is not a number."};
  if (!(divisor > 0.0))
    throw std::invalid_argument {
        "The scale divisor in `" + s + "' must be positive."};
  return {to_scale_setter_kind(s.substr(0, slash)), divisor};
}

} // namespace Pepper
