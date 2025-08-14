// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "paths.h"

#include "print.h"
#include "process.h"
#include "settings.h"
#include <filesystem>

namespace fs = std::filesystem;

namespace Paths {

const std::string default_runcard {"pepper.ini"};
const std::string temp {"pepper_cache/temp"};
const std::string temp_stdin_runcard {temp + "/stdin.ini"};

std::string process_diagnostics;
std::string process_cache;
std::string process_temp;
std::string process_logs;

void create_process_paths(const Settings& s, const Process& proc)
{
  const std::string process_uid {proc.uid()};

  process_cache = s.phase_space.cache_path / process_uid;
  DEBUG("Create cache directory: " + process_cache);
  fs::create_directories({process_cache});

  if (s.diagnostics != Diagnostic::none) {
    process_diagnostics = s.diagnostics_path + "/" + process_uid;
    DEBUG("Create diagnostics directory: " + process_diagnostics);
    fs::create_directories({process_diagnostics});
  }

  process_temp = process_cache + "/temp";
  fs::create_directories({process_temp});

  process_logs = "pepper_logs/" + process_uid;
  fs::create_directories({process_logs});
}

void erase_cache()
{
  fs::remove_all("pepper_cache");
}

std::string path_with_secondary_extension(const std::string& filepath,
                                          const std::string& extension)
{
  // find first "." from the right
  size_t pos {filepath.rfind('.')};
  assert(pos != std::string::npos);

  // if the extension is ".gz", we want to go further, to the second "."
  if (filepath.substr(pos) == ".gz")
    pos = filepath.rfind('.', pos - 1);
  assert(pos != std::string::npos);

  // insert ".<extension>" before the extension(s) and return
  std::string ret {filepath};
  ret.insert(pos, "." + extension);
  return ret;
}

std::string path_with_rank_pattern(const std::string& filepath)
{
  if (!Mpi::has_workers())
    return filepath;
  return path_with_secondary_extension(filepath, "{rank}");
}

std::string path_with_rank_info(const std::string& filepath)
{
  if (!Mpi::has_workers())
    return filepath;
  return path_with_secondary_extension(filepath, std::to_string(Mpi::rank()));
}

} // namespace Paths
