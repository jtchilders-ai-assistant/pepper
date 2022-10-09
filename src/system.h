#ifndef BG2_SYSTEM_H
#define BG2_SYSTEM_H

#include <string>

std::string get_environment_variable(const std::string& key,
                                     const std::string& def = "");

#endif
