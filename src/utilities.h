#ifndef BG2_UTILITIES_H
#define BG2_UTILITIES_H

#include <string>

bool ends_with(const std::string& str, const std::string& end);
bool case_insensitive_ends_with(const std::string& str, const std::string& end);

std::size_t replace_all(std::string& inout, std::string_view what,
                        std::string_view with);

bool case_insensitive_equal(const std::string&, const std::string&);

#endif
