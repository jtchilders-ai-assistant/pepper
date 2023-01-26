#ifndef BG2_PATHS_H
#define BG2_PATHS_H

#include "print.h"
#include "process_group.h"
#include "settings.h"
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

namespace Paths {

extern std::string diagnostics;
extern std::string cache;

inline void create_paths(const Settings& s, const Flavour_process_group& proc_group)
{
  const std::string process_uid {proc_group.uid()};

  cache = "bg2_cache/" + process_uid;
  DEBUG("Create cache directory: " + cache);
  fs::create_directories({cache});

  if (s.diagnostic_output_enabled) {
    diagnostics = "bg2_diagnostics/" + process_uid;
    DEBUG("Create diagnostics directory: " + diagnostics);
    fs::create_directories({diagnostics});
  }
}
} // namespace Paths

#endif
