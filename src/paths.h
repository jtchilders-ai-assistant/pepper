#ifndef PEPPER_PATHS_H
#define PEPPER_PATHS_H

#include "print.h"
#include "process.h"
#include "settings.h"
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

namespace Paths {

extern std::string diagnostics;
extern std::string cache;

inline void create_paths(const Settings& s, const Process& proc_group)
{
  const std::string process_uid {proc_group.uid()};

  cache = "pepper_cache/" + process_uid;
  DEBUG("Create cache directory: " + cache);
  fs::create_directories({cache});

  if (s.diagnostic_output_enabled) {
    diagnostics = "pepper_diagnostics/" + process_uid;
    DEBUG("Create diagnostics directory: " + diagnostics);
    fs::create_directories({diagnostics});
  }
}
} // namespace Paths

#endif
