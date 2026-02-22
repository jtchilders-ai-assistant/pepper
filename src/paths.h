/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_PATHS_H
#define PEPPER_PATHS_H

#include <string>

struct Settings;
class Process;

namespace Paths {

const extern std::string default_runcard;
const extern std::string temp;
const extern std::string temp_stdin_runcard;
const extern std::string temp_original_runcard;

extern std::string process_diagnostics;
extern std::string process_cache;
extern std::string process_temp;
extern std::string process_logs;

void create_process_paths(const Settings&, const Process&);

void erase_cache();

std::string path_with_rank_pattern(const std::string&);
std::string path_with_rank_info(const std::string&);

std::string create_temporary_directory(unsigned long long max_tries = 100);

} // namespace Paths

#endif
