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

#include <limits>
#include <string>

struct Settings;
class Process;

namespace Paths {

/// Number of significant decimal digits used for floating-point values in
/// the per-process cache. Round-tripping an IEEE double through a decimal
/// text form is lossless at max_digits10, so a run that reads its
/// optimisation results back from the cache resumes from bit-identical
/// values and generates the same events as the run that wrote them.
constexpr int cache_precision {std::numeric_limits<double>::max_digits10};

const extern std::string default_runcard;
const extern std::string temp;
const extern std::string temp_stdin_runcard;
const extern std::string temp_original_runcard;

/// Per-Process directory layout, computed once by create_process_paths()
/// and then stored as a member of the owning Process. All operations on
/// a Process (cache I/O, diagnostics, colour-factor FORM scratch space)
/// must read these strings off the Process instance itself; they must
/// NEVER fall back to the namespace-scope snapshots below, because those
/// reflect only the most recently constructed Process.
struct Process_paths {
  std::string cache;
  std::string diagnostics;
  std::string temp;
  std::string logs;
};

// Convenience snapshots of the paths of the most recently constructed
// Process. These exist only for end-of-run finalisation in single-Process
// pepper runs (main.cpp / python_interface.cpp /
// settings_reader.cpp::write_resolved_settings). Consumers that may see
// more than one Process at the same time (e.g. Sherpa driving multiple
// Pepper processes for a multi-jet merged sample) MUST go through
// Process::process_cache() / process_diagnostics() / ... instead; reading
// these globals in that setting silently mixes up the two processes.
extern std::string process_diagnostics;
extern std::string process_cache;
extern std::string process_temp;
extern std::string process_logs;

Process_paths create_process_paths(const Settings&, const Process&);

void erase_cache();

std::string path_with_rank_pattern(const std::string&);
std::string path_with_rank_info(const std::string&);

std::string create_temporary_directory(unsigned long long max_tries = 100);

} // namespace Paths

#endif
