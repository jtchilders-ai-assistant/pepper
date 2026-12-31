// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include <pepper/pepper.h>

#include <iostream>

#include "pepper/process.h"
#include "utilities.h"

int main(int argc, char* argv[])
{
  // initialize Pepper and register its finalization
  Pepper::Initialization_settings init_settings {argc, argv};
  // We compare against a reference without PDF and flux factors below.
  init_settings.set_me2_only(true);
  // use the same fixed alpha_s as for the reference results, instead of
  // taking it from the PDF set (if Pepper has been built with LHAPDF support)
  init_settings.set_alpha_s(0.118);
  init_settings.set_e_cms(14000);
  // Chili's mapping from random numbers to physical momenta
  // depends on the transverse momentum jet cuts.
  init_settings.set_pt_min(30.0);
  Pepper::initialize(init_settings);
  std::atexit(Pepper::finalize);

  Pepper::Process proc {"g g -> g g"};

  // Define input data (random numbers) and the corresponding reference results
  // for the phase-space weight, the squared helicity- and color-summed matrix
  // element. This data has been generated using the
  // weight_from_random_numbers_reference.ini runcard.
  //
  // NOTE: The random numbers are here used by the default phase-space
  // generator, i.e. the internal Basic Chili implementation, which maps the
  // random numbers to a phase-space point, and calculates the corresponding
  // weight (i.e. the Jacobian for the transformation); since the API as used
  // here does not do any optimization, there is no VEGAS remapping involved.

  std::vector<double> random_numbers {
      0.786820954868,
      0.250480340688,
      0.710671228979,
      0.946667800961,
  };
  const double reference_weight {0.00101386833847};
  double reference_me2 {7133866.59027};

  // define how the random numbers should be used by Pepper; if helicities
  // are summed over, then the random numbers are to be used
  // for the phase space only
  using Rn_sets = Pepper::Random_number_sets;
  std::vector<Rn_sets> sets {Pepper::Random_number_sets::phase_space};

  // if helicities are sampled, we need an additional random number to select the helicity configuration
  if (proc.helicity_treatment() == Pepper::Helicity_treatment::sampled) {
    random_numbers.push_back(0.022712438628);
    reference_me2 = 10712819.0705;
    sets.push_back(Rn_sets::helicity_configuration_selection);
  }

  // calculate reference result
  const double reference_result {reference_weight * reference_me2};

  // now calculate the event weight
  const double result {proc.weight_from_random_numbers(sets, random_numbers)};
  std::cout << "weight = " << result << '\n';

  // obtain momenta
  const auto mom {proc.momenta()};
  for (size_t p {0}; p < mom.size(); ++p) {
    std::cerr << p << ": p = " << mom[p] << '\n';
  }

  // compare against reference result
  if (!almost_equal(result, reference_result, 1e-6)) {
    std::cerr << "ERROR: Incorrect result.\n";
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
