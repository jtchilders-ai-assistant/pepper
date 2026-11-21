/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2026 Max Knobbe
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_POLICIES_H
#define PEPPER_POLICIES_H

#include <cstdint>
#include <string>

namespace Pepper {

enum class Random_number_sets : std::uint32_t {
  phase_space = 0,
  flavour_process_selection = 1 << 1,
  leading_colour_configuration_selection = 1 << 2,
  helicity_configuration_selection = 1 << 3,
};

enum class Helicity_treatment : std::uint8_t { sampled, summed, fixed };
std::string to_string(Helicity_treatment);

enum class Process_treatment : std::uint8_t { sampled, summed, fixed };
std::string to_string(Process_treatment);

enum class Verbosity : std::uint8_t {
  error,   // errors only
  warn,    // additionally, warnings
  info,    // additionally, some useful status updates and final run stats
  verbose, // additionally, lots of only occasionally relevant information
  debug    // additionally, information only relevant for debugging
};
std::string to_string(Verbosity);

/** \brief The hard-coded μ² scale setters that Pepper can use.
 *
 *  Each value corresponds to a string spec that can be set in Pepper's
 *  run card via `main.mu2`, see `to_string` / `to_scale_setter_spec`. Any of
 *  them may carry a divisor, e.g. `H_TM^2/4`.
 *
 *  The H_T family mirrors Sherpa's core scales in
 *  PHASIC++/Scales/Scale_Setter_Base.C; the Sherpa tag is named for each.
 */
enum class Scale_setter_kind : std::uint8_t {
  m_Z2,              ///< μ² = m_Z²
  m_W2,              ///< μ² = m_W²
  m_t2,              ///< μ² = m_t²
  H_Tp2,             ///< μ² = (m_T,ll + Σ_rest p_T)², Sherpa H_Tp2
  H_TMp2,            ///< μ² = (m_T,ll + Σ_rest m_T)², Sherpa H_TMp2
  hadronic_H_T2,     ///< μ² = (Σ_strong p_T)², Sherpa hH_T2
  inclusive_H_T2,    ///< μ² = (Σ_final p_T)², Sherpa H_T2
  H_TM2,             ///< μ² = (Σ_final m_T)², Sherpa H_TM2
  Sherpa_default_hh, ///< Sherpa's Default_Core_Scale for hh collisions
  Sherpa_ttbar       ///< Sherpa's TTBar_Core_Scale
};
std::string to_string(Scale_setter_kind);
Scale_setter_kind to_scale_setter_kind(const std::string&);

/// A scale setter kind plus the divisor of a `<kind>/<divisor>` spec, so that
/// e.g. `H_TM^2/4` needs no enumerator of its own.
struct Scale_setter_spec {
  Scale_setter_kind kind {Scale_setter_kind::m_Z2};
  double divisor {1.0};
};
std::string to_string(const Scale_setter_spec&);
Scale_setter_spec to_scale_setter_spec(const std::string&);

/// Serialisation hook, so that Settings can carry a Scale_setter_spec.
template<typename Archive>
void serialize(Archive& ar, Scale_setter_spec& spec)
{
  ar(spec.kind, spec.divisor);
}

} // namespace Pepper

#endif
