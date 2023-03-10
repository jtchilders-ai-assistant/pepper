#ifndef PEPPER_PATHS_H
#define PEPPER_PATHS_H

#include <string>

struct Settings;
class Process;

namespace Paths {

extern std::string diagnostics;
extern std::string cache;
extern std::string temp;
extern std::string logs;

void create_paths(const Settings&, const Process&);

void erase_cache();

} // namespace Paths

#endif
