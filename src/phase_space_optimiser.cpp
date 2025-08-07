// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "phase_space_optimiser.h"
#include "settings.h"
#include "utilities.h"
#include "vegas.h"

using namespace Pepper;

// factory to create PS optimisers
std::unique_ptr<Phase_space_optimiser>
Pepper::create_phase_space_optimiser(const Phase_space_settings& s, int n_dim)
{
  if (case_insensitive_equal(s.optimiser, "Vegas"))
    return std::make_unique<Vegas>(n_dim, s.vegas);

  if (case_insensitive_equal(s.optimiser, "None"))
    return std::make_unique<Pepper::Dummy_optimiser>();

  throw std::invalid_argument {"Phase-space optimiser " + s.optimiser +
                               " could not be found"};
}
