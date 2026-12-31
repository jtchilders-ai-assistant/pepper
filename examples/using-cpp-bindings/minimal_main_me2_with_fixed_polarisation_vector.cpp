// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <pepper/pepper.h>

#include <iostream>
#include <set>
#include <vector>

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

  // build a process
  Pepper::Process proc {"g g -> g g"};

  // create a test phase space point
  const std::vector<Pepper::Vec4> point {
    {7000, 0, 0, 7000},
    {7000, 0, 0, -7000},
    {6999.99999999996271,  5889.16289634903751,  1312.21386630352526,  3549.06398214329283},
    {6999.9999999999809,  -5889.16289634900113, -1312.21386630352208, -3549.06398214331102}
  };

  // the known helicity-summed result calculated with comix
  const double comix_reference_result {77.42359737943518};

  // the particle index, at which we intend to set a fixed external current
  const int p {0};

  // to have meaningful external currents for a closure test, we just get the
  // ones Pepper would create during evaluation of the |ME|^2 for the gluon at
  // position p
  proc.precalculate_all_external_states(point);
  Pepper::CVec4 c_plus {proc.external_state(p, '+')};
  Pepper::CVec4 c_minus {proc.external_state(p, '-')};

  // now calculate |ME|^2, by explicitly summing over the two polarization
  // vectors
  double result {0.0};
  result += proc.me2(point, {p}, {c_plus});
  result += proc.me2(point, {p}, {c_minus});
  std::cout << "|ME|^2 = " << result << '\n';

  // compare against reference result
  bool incorrect_result_found {false};
  if (!almost_equal(result, comix_reference_result, 1e-6)) {
    incorrect_result_found = true;
    std::cerr << "ERROR: Incorrect result.\n";
  }

  if (incorrect_result_found)
    return EXIT_FAILURE;

  return EXIT_SUCCESS;
}
