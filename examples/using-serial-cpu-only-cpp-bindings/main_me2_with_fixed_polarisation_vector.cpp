// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <pepper/pepper.h>

#include <algorithm>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "reference_results.h"
#include "utilities.h"

int main(int argc, char* argv[])
{
  // initialize Pepper and register its finalization
  Pepper::Initialization_settings init_settings {argc, argv};
  init_settings.set_me2_only(true); // this is for the comparison below
  Pepper::initialize(init_settings);
  std::atexit(Pepper::finalize);

  // build a map of processes for our reference results
  std::map<std::string, Pepper::Process> process_map;
  for (const auto& [proc_spec, _] : me2_results_comix) {

    // each key in me2_results_comix is a string that specifies a process,
    // e.g. "d u -> d u", "d d* -> u u*", etc.
    process_map.emplace(proc_spec, proc_spec);
  }

  // now calculate results for each process in the reference results
  bool incorrect_result_found {false};
  for (const auto& proc_results_pair : me2_results_comix) {
    Pepper::Process& proc {process_map.at(proc_results_pair.first)};

    // Extract tokens from the process string.
    std::istringstream process_iss {proc_results_pair.first};
    std::vector<std::string> proc_tokens {
        std::istream_iterator<std::string> {process_iss},
        std::istream_iterator<std::string> {}};
    proc_tokens.erase(std::find(proc_tokens.begin(), proc_tokens.end(), "->"));

    // find gluons positions, as we want to explicitly set their polarization
    // vector one by one
    std::set<size_t> gluon_indizes;
    for (size_t i {0}; i < proc_tokens.size(); i++) {
      if (proc_tokens[i] == "g")
        gluon_indizes.insert(i);
    }

    if (gluon_indizes.empty())
      continue;

    std::cout << proc_results_pair.first << '\n';

    // iterate through the phase space points and reference results
    for (size_t i {0}; i < phase_space_points.size(); i++) {

      // iterate through particle positions (note we only treat 2->2 procs here)
      for (int p {0}; p < 4; p++) {

        // only continue if this the particle index corresponds to a gluon
        if (gluon_indizes.find(p)  == gluon_indizes.end())
          continue;

        // retrieve polarization vectors for '+' or '-' for the gluon
        proc.precalculate_all_external_states(phase_space_points[i]);
        Pepper::CVec4 current_plus {proc.external_state(p, '+')};
        Pepper::CVec4 current_minus {proc.external_state(p, '-')};

        // now calculate |ME|^2, by explicitly summing over the two polarization
        // vectors
        double result {0.0};
        result += proc.me2(phase_space_points[i], p, current_plus);
        result += proc.me2(phase_space_points[i], p, current_minus);
        std::cout << "point " << i << ", gluon at index " << p
                  << " replaced: |ME|^2 = " << result << '\n';

        // compare against reference result
        if (!almost_equal(result, proc_results_pair.second[i], 1e-6)) {
          incorrect_result_found = true;
          std::cerr << "  ERROR: Incorrect result.\n";
        }

        // the sum above is symmetric in the two helicities, so also check
        // that the fixed current is used at all: a zero current must give a
        // vanishing |ME|^2
        if (proc.me2(phase_space_points[i], p, Pepper::CVec4 {}) != 0.0) {
          incorrect_result_found = true;
          std::cerr << "  ERROR: Non-zero result for a zero current.\n";
        }
      }

    }
  }

  if (incorrect_result_found)
    return EXIT_FAILURE;

  return EXIT_SUCCESS;
}
