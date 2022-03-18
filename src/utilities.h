#ifndef UTILITIES_H
#define UTILITIES_H

#include <string>

std::size_t replace_all(std::string& inout, std::string_view what,
                        std::string_view with);

#endif
