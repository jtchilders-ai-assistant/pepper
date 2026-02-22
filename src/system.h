/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SYSTEM_H
#define PEPPER_SYSTEM_H

#include <string>

std::string get_environment_variable(const std::string& key,
                                     const std::string& def = "");
void set_environment_variable(const std::string& key, const std::string& val);

/// Check if there is any data in the input stream
bool stdin_has_data();

/// Check if using colours in the Terminal makes sense or is explicitly disabled
bool should_enable_terminal_colours(FILE*);

/// Check if `stdout` and `stderr` write to the same output
bool shared_stdout_and_stderr_output();

/// Check if it is desirable to catch all exceptions, or to allow crashes
bool should_catch_all_exceptions();

#endif
