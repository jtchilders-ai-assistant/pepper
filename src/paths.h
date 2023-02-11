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
extern std::string temp;
extern std::string logs;

inline void create_paths(const Settings& s, const Process& proc)
{
  const std::string process_uid {proc.uid()};

  cache = "pepper_cache/" + process_uid;
  DEBUG("Create cache directory: " + cache);
  fs::create_directories({cache});

  if (s.diagnostic_output_enabled) {
    diagnostics = "pepper_diagnostics/" + process_uid;
    DEBUG("Create diagnostics directory: " + diagnostics);
    fs::create_directories({diagnostics});
  }

  temp = cache + "/temp";
  fs::create_directories({temp});

  logs = "pepper_logs/" + process_uid; 
  fs::create_directories({logs});
}
} // namespace Paths

#endif
