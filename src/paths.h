// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_PATHS_H
#define PEPPER_PATHS_H

#include <string>

struct Settings;
class Process;

namespace Paths {

const extern std::string default_runcard;
const extern std::string temp;
const extern std::string temp_stdin_runcard;

extern std::string process_diagnostics;
extern std::string process_cache;
extern std::string process_temp;
extern std::string process_logs;

void create_process_paths(const Settings&, const Process&);

void erase_cache();

std::string path_with_rank_pattern(const std::string&);
std::string path_with_rank_info(const std::string&);

} // namespace Paths

#endif
