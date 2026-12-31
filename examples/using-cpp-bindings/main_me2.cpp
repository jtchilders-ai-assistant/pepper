// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <pepper/pepper.h>

#include <iostream>

#include "reference_results.h"
#include "utilities.h"

int main(int argc, char* argv[])
{
  // initialize Pepper and register its finalization
  Pepper::Initialization_settings init_settings {argc, argv};
  init_settings.set_me2_only(true); // this is for the comparison below
  // use the same fixed alpha_s as for the reference results, instead of
  // taking it from the PDF set (if Pepper has been built with LHAPDF support)
  init_settings.set_alpha_s(0.118);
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

    // iterate through the phase space points and reference results
    for (size_t i {0}; i < phase_space_points.size(); i++) {
      const double result {proc.me2(phase_space_points[i])};
      std::cout << "point " << i << ": |ME|^2 = " << result << '\n';

      // compare against reference result
      if (!almost_equal(result, proc_results_pair.second[i], 1e-6)) {
        incorrect_result_found = true;
        std::cerr << "ERROR: Incorrect result.\n";
      }
    }
  }

  if (incorrect_result_found)
    return EXIT_FAILURE;

  return EXIT_SUCCESS;
}
