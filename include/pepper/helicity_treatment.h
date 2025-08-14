/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_HELICITY_TREATMENT_H
#define PEPPER_HELICITY_TREATMENT_H

#include <cstdint>
#include <string>

namespace Pepper {

enum class Helicity_treatment : std::uint8_t { sampled, summed, fixed };
std::string to_string(Helicity_treatment);

} // namespace Pepper

#endif
