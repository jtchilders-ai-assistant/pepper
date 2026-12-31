/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_PEPPER_H
#define PEPPER_PEPPER_H

#include <pepper/initialization_settings.h>
#include <pepper/process.h>
#include <pepper/vec4.h>

namespace Pepper {

// functions to retrieve metadata
std::string version();

// basic functions to initialize/finalize Pepper
void initialize(int& argc, char** argv);
void finalize();

// initializer function for more fine-grained control
// NOLINTNEXTLINE(readability-redundant-declaration)
void initialize(Initialization_settings&);

} // namespace Pepper

#endif
