// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_HELICITY_TREATMENT_H
#define PEPPER_HELICITY_TREATMENT_H

#include <cstdint>
#include <string>

namespace Pepper {

enum class Helicity_treatment : std::uint8_t { sampled, summed, fixed };
std::string to_string(Helicity_treatment);

} // namespace Pepper

#endif
