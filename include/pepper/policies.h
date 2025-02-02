// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_POLICIES_H
#define PEPPER_POLICIES_H

#include <cstdint>

namespace Pepper {

enum class Random_number_sets : std::uint32_t {
  phase_space = 0,
  flavour_process_selection = 1 << 1,
  leading_colour_configuration_selection = 1 << 2,
  helicity_configuration_selection = 1 << 3,
};

} // namespace Pepper

#endif
