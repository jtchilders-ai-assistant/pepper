/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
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

} // namespace Pepper

#endif
