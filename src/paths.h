#ifndef BG2_PATHS_H
#define BG2_PATHS_H

#include "process.h"
#include "settings.h"
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

namespace Paths {

extern std::string diagnostics;
extern std::string cache;

inline void create_paths(const Settings& s, const Process& proc)
{
  const std::string process_uid {proc.uid()};

  cache = "bg2_cache/" + process_uid;
  fs::create_directories({cache});

  if (s.diagnostic_output_enabled) {
    diagnostics = "bg2_diagnostics/" + process_uid;
    fs::create_directories({diagnostics});
  }
}
} // namespace Paths

#endif
