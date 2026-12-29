/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_KOKKOS_H
#define PEPPER_KOKKOS_H

#include <iosfwd>

struct Settings;

namespace Pepper_kokkos {

void initialise_and_register_finalise(const Settings&, int& argc, char* argv[]);
void print_configuration(std::ostream&);
int device_id();

} // namespace Pepper_kokkos

#endif
