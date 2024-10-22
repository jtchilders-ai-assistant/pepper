// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2024 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_SYSTEM_H
#define PEPPER_SYSTEM_H

#include <string>

std::string get_environment_variable(const std::string& key,
                                     const std::string& def = "");
void set_environment_variable(const std::string& key, const std::string& val);

#endif
