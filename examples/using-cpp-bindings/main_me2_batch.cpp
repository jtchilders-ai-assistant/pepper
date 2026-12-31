// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

// This example shows how to let Pepper evaluate matrix elements for many
// phase-space points at once, as e.g. needed by a fixed-order calculation.
// The momenta are passed in a flat host buffer, and the results are written
// into another one. Optionally, the helicities of some or all legs can be
// fixed, or the external states of one or two legs can be replaced by
// caller-provided currents, e.g. to calculate spin-correlated matrix
// elements. Both may differ from point to point.

#include <pepper/pepper.h>

#include <algorithm>
#include <complex>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "reference_results.h"
#include "utilities.h"

int main(int argc, char* argv[])
{
  // initialize Pepper and register its finalization
  Pepper::Initialization_settings init_settings {argc, argv};
  init_settings.set_me2_only(true); // pure |ME|^2, without PDF and flux factors
  init_settings.set_batch_size(16); // use larger values on GPUs
  // use the same fixed alpha_s as for the reference results, instead of
  // taking it from the PDF set (if Pepper has been built with LHAPDF support)
  init_settings.set_alpha_s(0.118);
  // A fixed-order calculation usually applies its own cuts, and needs matrix
  // elements also close to unresolved limits, so we disable Pepper's cuts.
  init_settings.disable_cuts();
  Pepper::initialize(init_settings);
  std::atexit(Pepper::finalize);

  // flatten the phase-space points into a single buffer, with the layout
  // momenta[(point * n_ptcl + leg) * 4 + mu]
  const std::size_t n_points {phase_space_points.size()};
  std::vector<double> momenta;
  for (const auto& point : phase_space_points)
    for (const auto& p : point)
      momenta.insert(momenta.end(), p.begin(), p.end());

  bool incorrect_result_found {false};
  for (const auto& [proc_spec, reference] : me2_results_comix) {
    Pepper::Process proc {proc_spec};
    std::cout << proc_spec << '\n';

    // evaluate all points in one call
    std::vector<double> me2(n_points);
    proc.me2_batch(n_points, momenta.data(), me2.data());
    for (std::size_t i {0}; i < n_points; ++i) {
      std::cout << "  point " << i << ": |ME|^2 = " << me2[i] << '\n';
      if (!almost_equal(me2[i], reference[i], 1e-6)) {
        incorrect_result_found = true;
        std::cerr << "  ERROR: Incorrect result.\n";
      }
    }

    // Fix the (physical) helicities of the first three legs, and let Pepper
    // sum over the helicities of the remaining one, denoted by '*'. Both the
    // fixed legs and their helicities could differ from point to point; here,
    // we use the same ones for all points, and loop over all eight
    // assignments. Summing the results must reproduce the unpolarized |ME|^2.
    std::vector<double> helicity_sum(n_points, 0.0);
    for (int assignment {0}; assignment < 8; ++assignment) {
      std::string point_helicities;
      for (int leg {0}; leg < 3; ++leg)
        point_helicities += ((assignment >> leg) & 1) != 0 ? '-' : '+';
      point_helicities += '*';
      // one helicity per point and leg, with the layout
      // helicities[point * n_ptcl + leg]
      std::string helicities;
      for (std::size_t i {0}; i < n_points; ++i)
        helicities += point_helicities;
      std::vector<double> me2_fixed(n_points);
      proc.me2_batch(n_points, momenta.data(), helicities.data(),
                     me2_fixed.data());
      for (std::size_t i {0}; i < n_points; ++i)
        helicity_sum[i] += me2_fixed[i];
    }
    for (std::size_t i {0}; i < n_points; ++i) {
      std::cout << "  point " << i
                << ", summed over the helicities of legs 0, 1 and 2: |ME|^2 = "
                << helicity_sum[i] << '\n';
      if (!almost_equal(helicity_sum[i], reference[i], 1e-6)) {
        incorrect_result_found = true;
        std::cerr << "  ERROR: Incorrect result.\n";
      }
    }

    // For each gluon in the process, replace its external state by each of
    // its polarization vectors in turn. Summing the two results must
    // reproduce the unpolarized |ME|^2. In a real application, the currents
    // would come from the host program, e.g. a transverse momentum to
    // calculate spin correlations in a collinear limit.
    std::istringstream process_iss {proc_spec};
    std::vector<std::string> legs {std::istream_iterator<std::string> {process_iss},
                                   std::istream_iterator<std::string> {}};
    legs.erase(std::find(legs.begin(), legs.end(), "->"));
    for (int gluon {0}; gluon < static_cast<int>(legs.size()); ++gluon) {
      if (legs[gluon] != "g")
        continue;

      std::vector<double> sum(n_points, 0.0);
      for (const char hel : {'+', '-'}) {
        // one current per point, with the layout
        // currents[(point * n_fixed + f) * 4 + mu]
        std::vector<std::complex<double>> currents;
        for (const auto& point : phase_space_points) {
          proc.precalculate_all_external_states(point);
          const Pepper::CVec4 eps {proc.external_state(gluon, hel)};
          currents.insert(currents.end(), eps.begin(), eps.end());
        }
        std::vector<double> me2_fixed(n_points);
        proc.me2_batch(n_points, momenta.data(), {gluon}, currents.data(),
                       me2_fixed.data());
        for (std::size_t i {0}; i < n_points; ++i)
          sum[i] += me2_fixed[i];
      }
      for (std::size_t i {0}; i < n_points; ++i) {
        std::cout << "  point " << i << ", gluon at index " << gluon
                  << " summed over fixed polarizations: |ME|^2 = " << sum[i]
                  << '\n';
        if (!almost_equal(sum[i], reference[i], 1e-6)) {
          incorrect_result_found = true;
          std::cerr << "  ERROR: Incorrect result.\n";
        }
      }
    }
  }

  if (incorrect_result_found)
    return EXIT_FAILURE;

  return EXIT_SUCCESS;
}
