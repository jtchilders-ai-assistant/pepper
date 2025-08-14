/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_RUN_STATISTICS_H
#define PEPPER_RUN_STATISTICS_H

#include <iostream>
#include <map>
#include <string>

namespace Run_statistics {
namespace detail {
extern std::map<std::string, size_t> occurrences;
};

inline void register_occurences(const std::string& label, size_t n_occurrences)
{
  detail::occurrences[label] = n_occurrences;
}

void print_occurrences(std::ostream&);

} // namespace Run_statistics

#endif
