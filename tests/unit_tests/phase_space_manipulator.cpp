// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "pepper/config.h"

#include "src/event_handle.h"
#include "src/generator.h"
#include "src/phase_space_manipulator.h"
#include "src/sm.h"
#include "src/vec4.h"

#include "phase_space_points.h"

#include <algorithm>
#include <cmath>
#include <limits>

using Pepper::Helicity_treatment;

namespace {

// Minimal settings to set up a W+jet generator whose event data we can bias.
Settings bias_test_settings()
{
  Settings s {settings};
  s.helicity_settings.treatment = Helicity_treatment::summed;
  s.batch_size = 1;
  s.mc_targets.n_min_batches = 1;
  s.me2_only = true;
  s.event_output_disabled = true;
  s.phase_space.generator = "Rambo";
  s.phase_space.use_cached_results_if_possible = false;
  s.cuts.ll_m2_min = 0.0;
  s.cuts.ll_m2_max = std::numeric_limits<double>::infinity();
  s.cuts.ll_pT_min = 0.0;
  s.sm_params.ew_scheme = Electroweak_scheme::none;
  s.sm_params.alpha_em = 1.0 / 128.802223295;
  s.sm_params.masses[Z] = 91.1876;
  s.sm_params.masses[W] = 80.379;
  s.sm_params.decay_widths[Z] = 2.4952;
  s.sm_params.decay_widths[W] = 2.085;
  s.fixed_alpha_s = 0.118;
  return s;
}

// Independent reference implementation of the Sherpa-like enhance observable
// log10(max(H_T'_jets, m_T,V)) clamped to [1, 3.3], evaluated on the host.
double reference_log_max_ht_vpt(const Event_handle& evt)
{
  double h_t {0.0};
  Vec4 v_mom {0.0, 0.0, 0.0, 0.0};
  for (int p {2}; p < evt.h.n_ptcl; ++p) {
    const Vec4 mom {evt.h.p(0, p)};
    if (is_lepton(evt.h.ptcl(p)))
      v_mom += mom;
    else
      h_t += mom.p_perp();
  }
  const double scale {std::max(h_t, v_mom.m_perp())};
  return std::min(std::max(std::log10(std::max(scale, 1.0e-9)), 1.0), 3.3);
}

}  // namespace

DOCTEST_TEST_CASE("log_max_ht_vpt phase-space biaser")
{
  Settings s {bias_test_settings()};
  s.process_specs = {"d ub -> e- nueb g"};  // legs: 2=e-, 3=nueb, 4=g (jet)
  Generator gen {s};
  gen.process_group().set_fixed_momenta(phase_space_points_n5_w_ht_scale[0]);
  gen.generate_batches();

  Event_handle evt {gen.event_data()};
  const auto biaser {create_phase_space_manipulator("log(max(ht,vpt))")};

  // (Re)evaluate the biasing factor for the current host momenta.
  const auto biasing_factor = [&]() {
    evt.h.w(0) = 1.0;  // ensure the event is treated as non-zero
    evt.push_weights_to_device();
    evt.push_momenta_to_device();
    biaser->fill_biasing_factor(evt);
    evt.pull_biases_from_device();
    return evt.h.ps_bias(0);
  };

  evt.pull_momenta_from_device();

  DOCTEST_SUBCASE("matches the reference observable on a physical point")
  {
    const double expected {reference_log_max_ht_vpt(evt)};
    // Make sure the point actually exercises the un-clamped regime.
    DOCTEST_REQUIRE(expected > 1.0);
    DOCTEST_REQUIRE(expected < 3.3);
    DOCTEST_CHECK(biasing_factor() == doctest::Approx(expected));
  }

  DOCTEST_SUBCASE("is clamped from above at 3.3")
  {
    // A very hard jet pushes log10(max(...)) above the upper clamp.
    evt.h.set_p(0, 4, Vec4 {1.0e4, 1.0e4, 0.0, 0.0});
    DOCTEST_CHECK(biasing_factor() == doctest::Approx(3.3));
  }

  DOCTEST_SUBCASE("is clamped from below at 1.0")
  {
    // A very soft final state pushes log10(max(...)) below the lower clamp.
    evt.h.set_p(0, 2, Vec4 {2.0, 0.5, 0.0, 0.0});
    evt.h.set_p(0, 3, Vec4 {2.0, 0.5, 0.0, 0.0});
    evt.h.set_p(0, 4, Vec4 {1.0, 0.3, 0.0, 0.0});
    DOCTEST_CHECK(biasing_factor() == doctest::Approx(1.0));
  }
}

DOCTEST_TEST_CASE("max_ht_ttpt phase-space biaser")
{
  Settings s {bias_test_settings()};
  s.process_specs = {"g g -> t tb g"};  // legs: 2=t, 3=tb, 4=g (jet)
  s.sm_params.masses[TOP_QUARK] = 173.21;
  Generator gen {s};
  gen.process_group().set_fixed_momenta(phase_space_points_gg_ttg[0]);
  gen.generate_batches();

  Event_handle evt {gen.event_data()};
  const auto biaser {create_phase_space_manipulator("max(ht2,ttpt2)")};
  evt.pull_momenta_from_device();

  const auto biasing_factor = [&]() {
    evt.h.w(0) = 1.0;  // ensure the event is treated as non-zero
    evt.push_weights_to_device();
    evt.push_momenta_to_device();
    biaser->fill_biasing_factor(evt);
    evt.pull_biases_from_device();
    return evt.h.ps_bias(0);
  };

  // The factor is (max(H_T, <p_T,t>) / 30 GeV)^2, with the mean transverse
  // momentum of the two top quarks, <p_T,t>.
  const auto pt = [&](int p) { return Vec4 {evt.h.p(0, p)}.p_perp(); };
  const double mean_top_pt {(pt(2) + pt(3)) / 2.0};

  DOCTEST_SUBCASE("uses the top quarks if they are harder than the jets")
  {
    DOCTEST_REQUIRE(mean_top_pt > pt(4));
    DOCTEST_CHECK(biasing_factor() ==
                  doctest::Approx(std::pow(mean_top_pt / 30.0, 2)));
  }

  DOCTEST_SUBCASE("uses the jets if they are harder than the top quarks")
  {
    evt.h.set_p(0, 4, Vec4 {1.0e4, 6.0e3, 8.0e3, 0.0});
    DOCTEST_REQUIRE(mean_top_pt < 1.0e4);
    DOCTEST_CHECK(biasing_factor() ==
                  doctest::Approx(std::pow(1.0e4 / 30.0, 2)));
  }
}
