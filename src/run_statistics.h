#ifndef PEPPER_RUN_STATISTICS_H
#define PEPPER_RUN_STATISTICS_H

#include <iostream>
#include <map>
#include <string>

namespace Run_statistics {
namespace detail {
extern std::map<std::string, int> occurrences;
};

inline void register_occurences(const std::string& label, int n_occurrences)
{
  detail::occurrences[label] = n_occurrences;
}

void print_occurrences(std::ostream&);

} // namespace Run_statistics

#endif
