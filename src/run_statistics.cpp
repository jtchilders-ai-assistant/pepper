// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "run_statistics.h"
#include <iomanip>

std::map<std::string, size_t> Run_statistics::detail::occurrences;

void Run_statistics::print_occurrences(std::ostream& out)
{
  // check if there are any entries, otherwise return early
  bool nonzero_found {false};
  for (auto& kv : detail::occurrences) {
    if (kv.second == 0)
      continue;
    nonzero_found = true;
    break;
  }
  if (!nonzero_found)
    return;

  // find appropriate label column width
  int label_column_width {0};
  for (auto& kv : detail::occurrences)
    label_column_width =
        std::max(label_column_width, static_cast<int>(kv.first.size()));
  label_column_width++;

  // print header
  out << std::left;
  out << std::setw(label_column_width) << "Event,"
      << " Number of occurrences\n";

  // print rows
  for (auto& kv : detail::occurrences)
    out << std::setw(label_column_width) << (kv.first + ",") << ' ' << kv.second
        << '\n';
}
