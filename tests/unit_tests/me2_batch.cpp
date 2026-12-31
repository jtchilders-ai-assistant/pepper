// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/generator.h"
#include "src/library_interface.h"

#include "phase_space_points.h"

#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Pepper::Helicity_treatment;

namespace {

constexpr int batch_size {4};

Settings me2_batch_settings()
{
  Settings s {settings};
  s.helicity_settings.treatment = Helicity_treatment::summed;
  s.helicity_settings.summing_options = Helicity_summing_option::simple;
  s.batch_size = batch_size;
  s.mc_targets.n_min_batches = 1;
  s.me2_only = true;
  s.event_output_disabled = true;
  s.phase_space.generator = "Rambo";
  s.phase_space.use_cached_results_if_possible = false;
  s.phase_space.write_cached_results = false;
  s.cuts.ll_m2_min = 0.0;
  s.cuts.ll_m2_max = std::numeric_limits<double>::infinity();
  s.cuts.ll_pT_min = 0.0;
  s.fixed_alpha_s = 0.118;
  return s;
}

/// Return n (public-convention) phase-space points, obtained by rotating the
/// five-particle reference points around the beam axis. The rotations leave
/// the cuts unaffected, such that the single-point me2() is non-zero, too.
std::vector<std::vector<Pepper::Vec4>> points_n5(int n)
{
  std::vector<std::vector<Pepper::Vec4>> points;
  for (int k {0}; static_cast<int>(points.size()) < n; ++k) {
    const auto& base {phase_space_points_n5[k % phase_space_points_n5.size()]};
    const double phi {0.37 * k};
    const double c {std::cos(phi)};
    const double s {std::sin(phi)};
    std::vector<Pepper::Vec4> point;
    for (size_t ptcl {0}; ptcl < base.size(); ++ptcl) {
      const Vec4& p {base[ptcl]};
      // the reference points use all-outgoing momenta
      const double sign {(ptcl < 2) ? -1.0 : 1.0};
      point.emplace_back(sign * p[0], sign * (c * p[1] - s * p[2]),
                         sign * (s * p[1] + c * p[2]), sign * p[3]);
    }
    points.push_back(point);
  }
  return points;
}

std::vector<double> flatten(const std::vector<std::vector<Pepper::Vec4>>& pts)
{
  std::vector<double> flat;
  for (const auto& point : pts)
    for (const auto& p : point)
      flat.insert(flat.end(), p.begin(), p.end());
  return flat;
}

std::vector<double> me2_batch(Library_interface& lib, const std::vector<double>& p,
                              size_t n_points,
                              const std::vector<int>& fixed_legs = {},
                              const std::vector<std::complex<double>>& c = {})
{
  std::vector<double> result(n_points, -1.0);
  lib.me2_batch(n_points, p.data(), fixed_legs, c.data(), result.data());
  return result;
}

/// Evaluate with the helicities given as '+', '-' or '*' for each point and
/// leg.
std::vector<double> me2_batch(Library_interface& lib, const std::vector<double>& p,
                              size_t n_points, const std::string& helicities)
{
  std::vector<double> result(n_points, -1.0);
  lib.me2_batch(n_points, p.data(), helicities.data(), result.data());
  return result;
}

/// Return the helicities of a point with n_ptcl legs, where the given legs are
/// fixed according to the assignment index, the bit f of which gives the
/// helicity of the f-th fixed leg (0: '+', 1: '-'), and all others are summed.
std::string helicities(int n_ptcl, const std::vector<int>& legs, int assignment)
{
  std::string h(n_ptcl, '*');
  for (size_t f {0}; f < legs.size(); ++f)
    h[legs[f]] = ((assignment >> f) & 1) != 0 ? '-' : '+';
  return h;
}

std::string to_string(const std::vector<int>& legs)
{
  std::string str;
  for (int leg : legs)
    str += (str.empty() ? "" : ",") + std::to_string(leg);
  return str;
}

} // namespace

DOCTEST_TEST_CASE("me2_batch reproduces single-point me2")
{
  sm_properties::getInstance().configure(me2_batch_settings());
  for (const std::string proc : {"g g -> g g g", "u ub -> g g g"}) {
    Settings s {me2_batch_settings()};
    s.process_specs = {proc};
    Generator gen {s};
    Library_interface lib {gen};
    gen.find_active_helicity_configurations();

    // test an empty input, a partial batch, a full batch, and several batches
    // with a partial last one
    for (const int n_points : {0, 1, batch_size, (2 * batch_size) + 3}) {
      const auto points {points_n5(n_points)};
      const auto result {me2_batch(lib, flatten(points), n_points)};
      DOCTEST_REQUIRE(result.size() == static_cast<size_t>(n_points));
      for (int i {0}; i < n_points; ++i) {
        const double reference {lib.me2(points[i])};
        DOCTEST_REQUIRE(reference > 0.0);
        DOCTEST_CHECK_MESSAGE(result[i] == doctest::Approx(reference).epsilon(1e-12),
                              proc, ", point ", i, " of ", n_points);
      }
    }
  }
}

DOCTEST_TEST_CASE("me2_batch applies cuts like single-point me2")
{
  sm_properties::getInstance().configure(me2_batch_settings());
  Settings s {me2_batch_settings()};
  s.process_specs = {"g g -> g g g"};
  // The softest jet has pT of about 1010 GeV for the first reference point
  // (and thus for all even point indices returned by points_n5), and of about
  // 1350 GeV for the second one (and thus for all odd indices).
  s.cuts.pT_min = 1200.0;
  Generator gen {s};
  Library_interface lib {gen};
  gen.find_active_helicity_configurations();

  const int n_points {(2 * batch_size) + 3};
  const auto points {points_n5(n_points)};
  const auto result {me2_batch(lib, flatten(points), n_points)};
  for (int i {0}; i < n_points; ++i) {
    DOCTEST_CHECK_MESSAGE(result[i] == doctest::Approx(lib.me2(points[i])).epsilon(1e-12), "point ", i);
    if (i % 2 == 0)
      DOCTEST_CHECK(result[i] == 0.0);
    else
      DOCTEST_CHECK(result[i] > 0.0);
  }
}

DOCTEST_TEST_CASE("me2_batch with fixed currents")
{
  sm_properties::getInstance().configure(me2_batch_settings());
  Settings s {me2_batch_settings()};
  s.process_specs = {"g g -> g g g"};
  Generator gen {s};
  Library_interface lib {gen};
  gen.find_active_helicity_configurations();

  const int n_points {(2 * batch_size) + 1};
  const auto points {points_n5(n_points)};
  const auto p {flatten(points)};
  const auto unpolarized {me2_batch(lib, p, n_points)};

  // polarization vectors of all legs, for each point
  std::vector<std::vector<std::array<Pepper::CVec4, 2>>> eps(n_points);
  for (int i {0}; i < n_points; ++i) {
    lib.precalculate_all_external_states(points[i]);
    for (int ptcl {0}; ptcl < 5; ++ptcl)
      eps[i].push_back({lib.external_state(ptcl, Helicity::plus),
                        lib.external_state(ptcl, Helicity::minus)});
  }

  // Return the fixed-current buffer, where for each point and each fixed leg
  // f the polarization vector with helicity index (hel(point) >> f) & 1 is
  // used.
  const auto currents {[&](const std::vector<int>& legs, auto hel) {
    std::vector<std::complex<double>> c;
    for (int i {0}; i < n_points; ++i)
      for (size_t f {0}; f < legs.size(); ++f) {
        const auto& e {eps[i][legs[f]][(hel(i) >> f) & 1]};
        c.insert(c.end(), e.begin(), e.end());
      }
    return c;
  }};

  const std::vector<std::vector<int>> leg_sets {{0}, {2}, {4}, {1, 3}, {2, 4}, {0, 1}};
  for (const std::vector<int>& legs : leg_sets) {
    const int n_combinations {1 << legs.size()};

    // Summing over the polarizations of all fixed legs must reproduce the
    // unpolarized result. Keep the per-combination results for below.
    std::vector<std::vector<double>> per_combination;
    std::vector<double> sum(n_points, 0.0);
    for (int h {0}; h < n_combinations; ++h) {
      per_combination.push_back(me2_batch(
          lib, p, n_points, legs, currents(legs, [h](int) { return h; })));
      for (int i {0}; i < n_points; ++i)
        sum[i] += per_combination.back()[i];
    }
    for (int i {0}; i < n_points; ++i) {
      DOCTEST_CHECK_MESSAGE(sum[i] == doctest::Approx(unpolarized[i]).epsilon(1e-10),
                            "legs ", to_string(legs), ", point ", i);
    }

    // The currents must be used per point: mix the polarization combinations
    // across the points of each batch.
    const auto mixed {me2_batch(
        lib, p, n_points, legs,
        currents(legs, [n_combinations](int i) { return i % n_combinations; }))};
    for (int i {0}; i < n_points; ++i) {
      DOCTEST_CHECK(mixed[i] == doctest::Approx(per_combination[i % n_combinations][i])
                                    .epsilon(1e-12));
    }

    // Compare with the single-point API.
    for (int h {0}; h < n_combinations; ++h) {
      for (int i {0}; i < n_points; ++i) {
        std::vector<Pepper::CVec4> point_currents;
        for (size_t f {0}; f < legs.size(); ++f)
          point_currents.push_back(eps[i][legs[f]][(h >> f) & 1]);
        const double reference {lib.me2(points[i], legs, point_currents)};
        DOCTEST_CHECK(per_combination[h][i] ==
                      doctest::Approx(reference).epsilon(1e-12));
      }
    }

    // A vanishing current must give a vanishing result.
    const std::vector<std::complex<double>> zero(static_cast<size_t>(n_points) *
                                                 legs.size() * 4);
    for (double r : me2_batch(lib, p, n_points, legs, zero))
      DOCTEST_CHECK(r == 0.0);
  }

  // Fixed currents must not leak into subsequent calls.
  const auto again {me2_batch(lib, p, n_points)};
  for (int i {0}; i < n_points; ++i)
    DOCTEST_CHECK(again[i] == unpolarized[i]);
}

DOCTEST_TEST_CASE("me2_batch with fixed helicities")
{
  sm_properties::getInstance().configure(me2_batch_settings());
  for (const std::string proc : {"g g -> g g g", "u ub -> g g g"}) {
    DOCTEST_CAPTURE(proc);
    Settings s {me2_batch_settings()};
    s.process_specs = {proc};
    Generator gen {s};
    Library_interface lib {gen};
    gen.find_active_helicity_configurations();

    const int n_ptcl {5};
    const int n_points {(2 * batch_size) + 1};
    const auto points {points_n5(n_points)};
    const auto p {flatten(points)};
    const auto unpolarized {me2_batch(lib, p, n_points)};

    // Summing nothing reproduces the unpolarized result.
    const auto all_summed {
        me2_batch(lib, p, n_points, std::string(n_points * n_ptcl, '*'))};
    for (int i {0}; i < n_points; ++i)
      DOCTEST_CHECK(all_summed[i] ==
                    doctest::Approx(unpolarized[i]).epsilon(1e-12));

    // For each set of fixed legs, and each assignment of their helicities,
    // evaluate all points with the same fixed helicities.
    const std::vector<std::vector<int>> leg_sets {
        {0}, {3}, {2, 4}, {0, 2, 4}, {1, 2, 3}, {4, 0, 2}, {0, 1, 2, 3, 4}};
    std::vector<std::vector<std::vector<double>>> results;
    for (const std::vector<int>& legs : leg_sets) {
      DOCTEST_CAPTURE(to_string(legs));
      const int n_assignments {1 << legs.size()};
      results.emplace_back();
      std::vector<double> sum(n_points, 0.0);
      for (int a {0}; a < n_assignments; ++a) {
        std::string h;
        for (int i {0}; i < n_points; ++i)
          h += helicities(n_ptcl, legs, a);
        results.back().push_back(me2_batch(lib, p, n_points, h));
        for (int i {0}; i < n_points; ++i)
          sum[i] += results.back().back()[i];
      }
      // Summing over the helicities of all fixed legs must reproduce the
      // unpolarized result.
      for (int i {0}; i < n_points; ++i)
        DOCTEST_CHECK_MESSAGE(
            sum[i] == doctest::Approx(unpolarized[i]).epsilon(1e-10),
            "point ", i);
      // Compare with the single-point API.
      for (int a {0}; a < n_assignments; ++a)
        for (int i {0}; i < 2; ++i)
          DOCTEST_CHECK(lib.me2(points[i], helicities(n_ptcl, legs, a)) ==
                        doctest::Approx(results.back()[a][i]).epsilon(1e-12));
    }

    // Both the fixed legs and their helicities must be used per point: assign
    // different leg sets and helicities to the points, such that each batch
    // mixes them.
    std::string mixed_h;
    std::vector<double> expected;
    for (int i {0}; i < n_points; ++i) {
      const size_t set {i % leg_sets.size()};
      const int a {(3 * i) % (1 << leg_sets[set].size())};
      mixed_h += helicities(n_ptcl, leg_sets[set], a);
      expected.push_back(results[set][a][i]);
    }
    const auto mixed {me2_batch(lib, p, n_points, mixed_h)};
    for (int i {0}; i < n_points; ++i)
      DOCTEST_CHECK_MESSAGE(
          mixed[i] == doctest::Approx(expected[i]).epsilon(1e-12), "point ", i);

    // Fixed helicities must not leak into subsequent calls.
    const auto again {me2_batch(lib, p, n_points)};
    for (int i {0}; i < n_points; ++i)
      DOCTEST_CHECK(again[i] == unpolarized[i]);
  }
}

DOCTEST_TEST_CASE("Fixed helicities are physical helicities")
{
  // Check the helicity convention, in particular for the incoming legs, using
  // amplitudes that vanish for massless particles. Pepper treats all
  // particles as outgoing internally, i.e. the helicities of the incoming
  // ones are flipped internally.
  sm_properties::getInstance().configure(me2_batch_settings());
  const auto points {points_n5(3)};
  const auto check {[&points](const std::string& proc,
                              const std::string& vanishing,
                              const std::string& non_vanishing) {
    DOCTEST_CAPTURE(proc);
    Settings s {me2_batch_settings()};
    s.process_specs = {proc};
    Generator gen {s};
    Library_interface lib {gen};
    gen.find_active_helicity_configurations();
    for (const auto& point : points) {
      const double unpolarized {lib.me2(point)};
      DOCTEST_CHECK(std::abs(lib.me2(point, vanishing)) < 1e-10 * unpolarized);
      DOCTEST_CHECK(lib.me2(point, non_vanishing) > 1e-7 * unpolarized);
    }
  }};
  // With all particles outgoing, g g g g g amplitudes with less than two
  // negative helicities vanish, i.e. for physical helicities, those where the
  // incoming gluons have the same helicity as all but at most one of the
  // outgoing ones.
  check("g g -> g g g", "--+++", "+++++");
  check("g g -> g g g", "---++", "++-++");
  // A massless quark and antiquark can only annihilate with opposite
  // helicities.
  check("u ub -> g g g", "++***", "+-***");
  check("u ub -> g g g", "--***", "-+***");
  // Only left-handed fermions and right-handed antifermions couple to the W,
  // which also fixes the overall sign of the helicity labels.
  check("d ub -> e- veb g", "+--+*", "-+-+*");
  check("d ub -> e- veb g", "+-***", "-+***");
  check("d ub -> e- veb g", "**+-*", "**-+*");
}

DOCTEST_TEST_CASE("The fixed_helicities setting uses physical helicities")
{
  // Use the same W-process check as above, but for the fixed helicity
  // treatment of the main event generation, as configured using the
  // main.fixed_helicities setting.
  sm_properties::getInstance().configure(me2_batch_settings());
  const auto generate {[](const std::string& helicities) {
    Settings s {me2_batch_settings()};
    s.process_specs = {"d ub -> e- veb"};
    s.batch_size = 64;
    s.helicity_settings.treatment = Helicity_treatment::fixed;
    s.helicity_settings.fixed_helicities = helicities;
    Generator gen {s};
    gen.find_active_helicity_configurations();
    return gen.generate_batches();
  }};
  const MC_result non_vanishing {generate("-+-+")};
  DOCTEST_CHECK(non_vanishing.n_nonzero > 0);
  DOCTEST_CHECK(non_vanishing.sum > 0.0);
  for (const std::string helicities : {"+--+", "+-+-", "-+--", "--++"}) {
    DOCTEST_CAPTURE(helicities);
    const MC_result vanishing {generate(helicities)};
    DOCTEST_CHECK(vanishing.sum == 0.0);
  }
}

DOCTEST_TEST_CASE("Helicity optimization without accepted points")
{
  // The Chili phase-space generator can not generate jets without a minimum
  // transverse momentum, such that all points get a zero weight. Instead of
  // looping forever, the helicity configuration optimization must give up.
  sm_properties::getInstance().configure(me2_batch_settings());
  Settings s {me2_batch_settings()};
  s.process_specs = {"d d -> d d"};
  s.phase_space.generator = "Basic Chili";
  s.cuts.pT_min = 0.0;
  Generator gen {s};
  try {
    gen.find_active_helicity_configurations();
    DOCTEST_FAIL("no exception thrown");
  }
  catch (const std::runtime_error& e) {
    const std::string what {e.what()};
    DOCTEST_CHECK(what.find("did not find any phase-space point") !=
                  std::string::npos);
  }
}

DOCTEST_TEST_CASE("me2 and me2_batch argument and settings validation")
{
  sm_properties::getInstance().configure(me2_batch_settings());
  const auto points {points_n5(1)};
  const auto p {flatten(points)};
  const std::vector<std::complex<double>> c(3 * 4);
  const std::complex<double>* no_c {nullptr};
  const char* no_h {nullptr};
  double result {0.0};

  {
    Settings s {me2_batch_settings()};
    s.process_specs = {"g g -> g g g"};
    Generator gen {s};
    Library_interface lib {gen};
    gen.find_active_helicity_configurations();
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, nullptr, {}, no_c, &result),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), {}, no_c, nullptr),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), {2}, no_c, &result),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), {5}, c.data(), &result),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), {-1}, c.data(), &result),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), {2, 2}, c.data(), &result),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(
        lib.me2_batch(1, p.data(), {0, 1, 2}, c.data(), &result),
        std::invalid_argument);
    // nothing is read or written for zero points
    DOCTEST_CHECK_NOTHROW(lib.me2_batch(0, nullptr, {2}, no_c, nullptr));

    // helicities: '+', '-' or '*' for each leg
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), no_h, &result),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), "+*-x+", &result),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), "+*-0+", &result),
                            std::invalid_argument);
    DOCTEST_CHECK_NOTHROW(lib.me2_batch(1, p.data(), "+-+-+", &result));
    DOCTEST_CHECK_NOTHROW(lib.me2_batch(0, nullptr, no_h, nullptr));

    // the single-point API validates its arguments, too
    std::vector<Pepper::Vec4> too_few {points[0]};
    too_few.pop_back();
    DOCTEST_CHECK_THROWS_AS(lib.me2(too_few), std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.precalculate_all_external_states(too_few),
                            std::invalid_argument);
    const Pepper::CVec4 zero {};
    const std::vector<Pepper::CVec4> no_currents;
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], {}, no_currents),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], {2}, no_currents),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], std::string {}),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], "+-**"),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], "+-***+"),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], "+-*x*"),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], {2}, {zero, zero}),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], {5}, {zero}),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], {-1}, {zero}),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], {2, 2}, {zero, zero}),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(
        lib.me2(points[0], {0, 1, 2}, {zero, zero, zero}),
        std::invalid_argument);
  }

  const auto check_logic_error {[&](Settings s,
                                    const std::vector<int>& legs) {
    Generator gen {s};
    Library_interface lib {gen};
    gen.find_active_helicity_configurations();
    DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), legs, c.data(), &result),
                            std::logic_error);
    // the single-point API has the same requirements
    if (legs.empty()) {
      DOCTEST_CHECK_THROWS_AS(lib.me2(points[0]), std::logic_error);
    }
    else {
      const std::string h {helicities(5, legs, 0)};
      DOCTEST_CHECK_THROWS_AS(lib.me2_batch(1, p.data(), h.data(), &result),
                              std::logic_error);
      DOCTEST_CHECK_THROWS_AS(
          lib.me2(points[0], legs, std::vector<Pepper::CVec4>(legs.size())),
          std::logic_error);
      DOCTEST_CHECK_THROWS_AS(lib.me2(points[0], h), std::logic_error);
      // summing over all helicities is still fine
      DOCTEST_CHECK_NOTHROW(lib.me2(points[0], "*****"));
    }
  }};
  {
    Settings s {me2_batch_settings()};
    s.process_specs = {"g g -> g g g"};
    s.helicity_settings.treatment = Helicity_treatment::sampled;
    check_logic_error(s, {});
  }
  {
    Settings s {me2_batch_settings()};
    s.process_specs = {"g g -> g g g"};
    s.me2_only = false;
    check_logic_error(s, {});
  }
  {
    Settings s {me2_batch_settings()};
    s.process_specs = {"g g -> g g g", "u ub -> g g g"};
    check_logic_error(s, {});
  }
  for (const auto opt :
       {Helicity_summing_option::cached, Helicity_summing_option::parity_symmetric}) {
    Settings s {me2_batch_settings()};
    s.process_specs = {"g g -> g g g"};
    s.helicity_settings.summing_options = opt;
    check_logic_error(s, {2});
  }
}

