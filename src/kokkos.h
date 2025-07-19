// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_KOKKOS_H
#define PEPPER_KOKKOS_H

#include "Kokkos_Core.hpp"

struct Settings;

namespace Pepper_kokkos {

void initialise_and_register_finalise(const Settings&, int& argc, char* argv[]);
void print_configuration(std::ostream&);

} // namespace Pepper_kokkos

#endif
