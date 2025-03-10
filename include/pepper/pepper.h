// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024-2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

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
