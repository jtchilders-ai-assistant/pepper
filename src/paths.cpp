// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2025 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "paths.h"

#include "print.h"
#include "process.h"
#include "settings.h"
#include "system.h"

#include <filesystem>
#include <random>

namespace fs = std::filesystem;

namespace Paths {

const std::string default_runcard {"pepper.ini"};
const std::string temp {create_temporary_directory()};
const std::string temp_stdin_runcard {temp + "/stdin.ini"};
const std::string temp_original_runcard {temp + "/original.ini"};

std::string process_diagnostics;
std::string process_cache;
std::string process_temp;
std::string process_logs;

Process_paths create_process_paths(const Settings& s, const Process& proc)
{
  Process_paths p;
  const std::string process_uid {proc.uid()};

  p.cache = s.phase_space.cache_path / process_uid;
  DEBUG("Create cache directory: " + p.cache);
  fs::create_directories({p.cache});

  if (s.diagnostics != Diagnostic::none) {
    p.diagnostics = s.diagnostics_path + "/" + process_uid;
    DEBUG("Create diagnostics directory: " + p.diagnostics);
    fs::create_directories({p.diagnostics});
  }

  p.temp = temp + "/" + process_uid;
  fs::create_directories({p.temp});

  p.logs = "pepper_logs/" + process_uid;
  fs::create_directories({p.logs});

  // Refresh the namespace-scope snapshots so that the few legacy
  // end-of-run sites in main.cpp / python_interface.cpp /
  // settings_reader.cpp::write_resolved_settings keep working for a
  // single-Process pepper run. These globals must not be relied upon by
  // any code that may see multiple concurrent Process instances; see
  // paths.h for details.
  process_cache       = p.cache;
  process_diagnostics = p.diagnostics;
  process_temp        = p.temp;
  process_logs        = p.logs;

  return p;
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

// See https://stackoverflow.com/questions/3379956/how-to-create-a-temporary-directory-in-c
std::string create_temporary_directory(unsigned long long max_tries)
{
  std::error_code ec;

  // PEPPER_TMPDIR overrides the auto-generated temporary directory, e.g. to
  // make transient artifacts easy to find and inspect during development
  std::string custom_dir {get_environment_variable("PEPPER_TMPDIR", "")};
  if (!custom_dir.empty()) {
    std::filesystem::create_directories(custom_dir, ec);
    if (ec) {
      throw std::filesystem::filesystem_error("create_directories", custom_dir,
                                              ec);
    }
    return custom_dir;
  }

  auto tmp_dir = std::filesystem::temp_directory_path(ec);
  if (ec || !std::filesystem::exists(tmp_dir) || !std::filesystem::is_directory(tmp_dir)) {
    tmp_dir = "./pepper_temporary_data";
  }

  // ensure fallback base exists
  std::filesystem::create_directories(tmp_dir, ec);
  if (ec) {
    throw std::filesystem::filesystem_error("create_directories", tmp_dir, ec);
  }

  unsigned long long i = 0;
  std::random_device dev;
  std::mt19937 prng(dev());
  std::uniform_int_distribution<uint64_t> rand(0, std::numeric_limits<uint64_t>::max());
  std::filesystem::path path;
  while (true) {
    std::stringstream ss;
    ss << std::hex << rand(prng);
    path = tmp_dir / ss.str();
    // true if the directory was created.
    if (std::filesystem::create_directory(path)) {
      break;
    }
    if (i == max_tries) {
      throw std::runtime_error(
          "Could not find non-existing temporary directory");
    }
    i++;
  }
  return path.string();
}

} // namespace Paths
