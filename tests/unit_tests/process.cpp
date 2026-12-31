// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2025 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/flavour_process_spec.h"
#include "src/monte_carlo.h"
#include "src/process.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

DOCTEST_TEST_CASE("generate from process file")
{
  Settings s {settings};
  s.process_specs = {"ppee"};
  Process proc {s};
  DOCTEST_CHECK_EQ(proc.uid(), "z0j");
  DOCTEST_CHECK_EQ(proc.n_ptcl(), 4);
  DOCTEST_CHECK_EQ(proc.n_lepton_pairs(), 1);
  DOCTEST_CHECK_EQ(proc.n_lepton_antilepton_pairs(), 1);
  DOCTEST_CHECK_EQ(proc.n_lepton_neutrino_pairs(), 0);
  DOCTEST_CHECK_EQ(proc.max_n_perm(), 1);
  DOCTEST_CHECK_EQ(proc.max_n_perm_qcd(), 1);
  DOCTEST_CHECK_EQ(proc.max_n_active_helicities(), 16);
  DOCTEST_CHECK_EQ(proc.total_n_active_helicities(), 2*16);
  DOCTEST_CHECK_EQ(proc.current(), -1);
  DOCTEST_CHECK_EQ(proc.n_procs(), 2);
}

DOCTEST_TEST_CASE("generate from process file (one additional jet)")
{
  Settings s {settings};
  s.process_specs = {"ppeej"};
  Process proc {s};
  DOCTEST_CHECK_EQ(proc.uid(), "z1j");
  DOCTEST_CHECK_EQ(proc.n_ptcl(), 5);
  DOCTEST_CHECK_EQ(proc.n_lepton_pairs(), 1);
  DOCTEST_CHECK_EQ(proc.n_lepton_antilepton_pairs(), 1);
  DOCTEST_CHECK_EQ(proc.n_lepton_neutrino_pairs(), 0);
  DOCTEST_CHECK_EQ(proc.max_n_perm(), 2);
  DOCTEST_CHECK_EQ(proc.max_n_perm_qcd(), 1);
  DOCTEST_CHECK_EQ(proc.max_n_active_helicities(), 32);
  DOCTEST_CHECK_EQ(proc.total_n_active_helicities(), 6*32);
  DOCTEST_CHECK_EQ(proc.current(), -1);
  DOCTEST_CHECK_EQ(proc.n_procs(), 6);
}

DOCTEST_TEST_CASE("process file names from process specifiers")
{
  DOCTEST_CHECK_EQ(process_file_name("ppjj"), "2j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppjjjjjj"), "6j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppee"), "z0j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppeejjj"), "z3j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppZjj"), "z2j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppvvj"), "vv1j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppevjj"), "w2j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppWj"), "w1j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppW-j"), "wm1j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppW+j"), "wp1j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppwmjjj"), "wm3j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppwpjjj"), "wp3j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppzbbjj"), "zbb2j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppttjjjj"), "tt4j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppeemumu"), "eemumu0j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppeemumujj"), "eemumu2j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppeeee"), "eeee0j.csv");
  DOCTEST_CHECK_EQ(process_file_name("ppeeeejjjjj"), "eeee5j.csv");
  DOCTEST_CHECK_EQ(process_file_name("eemumu2j.csv"), "eemumu2j.csv");
  DOCTEST_CHECK_EQ(process_file_name("z6j_max_n_quarks_4.csv"),
                   "z6j_max_n_quarks_4.csv");
}

DOCTEST_TEST_CASE("generate from process file (two lepton pairs)")
{
  Settings s {settings};
  s.process_specs = {"ppeemumu"};
  Process proc {s};
  DOCTEST_CHECK_EQ(proc.uid(), "eemumu0j");
  DOCTEST_CHECK_EQ(proc.n_ptcl(), 6);
  DOCTEST_CHECK_EQ(proc.n_lepton_pairs(), 2);
}

DOCTEST_TEST_CASE("normalized qcd-only process ID")
{
  // Processes differing only by an order-preserving quark flavor relabeling
  // share an ID; the up/down type does not matter
  DOCTEST_CHECK_EQ(
      Flavour_process_spec {"c cb -> b bb"}.normalized_qcd_only_uid(),
      Flavour_process_spec {"d db -> u ub"}.normalized_qcd_only_uid());
  DOCTEST_CHECK_EQ(
      Flavour_process_spec {"c cb -> b bb"}.normalized_qcd_only_uid(),
      "2_2__d__db__u__ub");
  DOCTEST_CHECK_EQ(
      Flavour_process_spec {"s sb -> b bb"}.normalized_qcd_only_uid(),
      "2_2__d__db__u__ub");

  // The relative PDG ordering of the flavors is preserved, since the Melia
  // basis construction iterates quark pairs in PDG order; hence
  // "u ub -> s sb" (u < s) must not share an ID with "u ub -> d db" (u > d)
  DOCTEST_CHECK_EQ(
      Flavour_process_spec {"u ub -> s sb"}.normalized_qcd_only_uid(),
      "2_2__d__db__u__ub");
  DOCTEST_CHECK_EQ(
      Flavour_process_spec {"u ub -> d db"}.normalized_qcd_only_uid(),
      "2_2__u__ub__d__db");

  // The pattern of equal and distinct flavors is preserved
  DOCTEST_CHECK_EQ(
      Flavour_process_spec {"u ub -> u ub"}.normalized_qcd_only_uid(),
      "2_2__d__db__d__db");

  // Regression test: these two have the same equal/distinct flavor pattern,
  // but a different relative flavor ordering (d < t, but u > s), and their
  // color factor matrices indeed differ; they must not share an ID
  DOCTEST_CHECK_NE(
      Flavour_process_spec {"db db -> t tb db db"}.normalized_qcd_only_uid(),
      Flavour_process_spec {"sb sb -> u ub sb sb"}.normalized_qcd_only_uid());

  // Color-neutral particles are excluded, gluons are kept as-is
  DOCTEST_CHECK_EQ(
      Flavour_process_spec {"s sb -> e- e+ g"}.normalized_qcd_only_uid(),
      "2_1__d__db__g");
}

DOCTEST_TEST_CASE("equivalent qcd-only process IDs")
{
  // All order-preserving flavor relabelings are listed, such that color factor
  // files can be found no matter which flavors were used to generate them
  const auto uids =
      Flavour_process_spec {"g g -> t tb g g g g"}.equivalent_qcd_only_uids();

  // The normalized ID comes first, since it uses the smallest flavors
  DOCTEST_CHECK_EQ(uids.front(), "2_6__g__g__d__db__g__g__g__g");

  // One entry per choice of a single canonical flavor, including the ID of the
  // process itself
  DOCTEST_CHECK_EQ(uids.size(), 6);
  DOCTEST_CHECK_EQ(std::count(uids.begin(), uids.end(),
                              "2_6__g__g__t__tb__g__g__g__g"),
                   1);

  // Two distinct flavors: one entry per ordered pair of canonical flavors
  DOCTEST_CHECK_EQ(
      Flavour_process_spec {"u ub -> s sb"}.equivalent_qcd_only_uids().size(),
      15);

  // Processes without quarks have a single ID
  const auto gluonic_uids =
      Flavour_process_spec {"g g -> g g"}.equivalent_qcd_only_uids();
  DOCTEST_CHECK_EQ(gluonic_uids.size(), 1);
  DOCTEST_CHECK_EQ(gluonic_uids.front(), "2_2__g__g__g__g");

  // Equivalent processes list the very same IDs
  DOCTEST_CHECK_EQ(
      Flavour_process_spec {"g g -> c cb g g g g"}.equivalent_qcd_only_uids(),
      uids);
}

DOCTEST_TEST_CASE("check max. no. of quark pairs")
{
  Settings s {settings};
  s.n_max_quark_pairs = 2;
  s.process_specs = {"d u -> d u s sb", "d u -> g g d u", "d db -> g g g g"};
  Process proc {s};
  DOCTEST_CHECK_EQ(proc.n_procs(), 2);
}


DOCTEST_TEST_CASE("set up with fixed helicities")
{
  Settings s {settings};
  s.process_specs = {"d u -> d u"};
  s.helicity_settings.treatment = Pepper::Helicity_treatment::fixed;
  s.helicity_settings.fixed_helicities = "+-+-";
  Process proc {s};
  // There is no need to optimise when the helicity configuration
  // is fixed.
  DOCTEST_CHECK(proc.has_optimised_active_helicities());
}

DOCTEST_TEST_CASE("optimise process selection weights")
{
  Settings s {settings};
  s.process_specs = {"d db -> e- e+", "u ub -> e- e+"};
  Process proc {s};
  DOCTEST_CHECK_EQ(proc.n_procs(), 2);
  proc.survey_data.start_optimisation(proc.n_procs());

  // initially, the selection weights are uniform
  DOCTEST_CHECK_EQ(proc.sampling_factor(0), 2.0);
  DOCTEST_CHECK_EQ(proc.sampling_factor(1), 2.0);

  // as long as not every process has nonzero points, the weights must not be
  // updated
  MC_result& res0 {proc.survey_data.partial_results[0]};
  MC_result& res1 {proc.survey_data.partial_results[1]};
  res0.n_trials = 100;
  res0.n_nonzero = 50;
  res0.sum = 100.0;
  res0.sum2 = 400.0;
  proc.set_selection_weights_from_variances();
  DOCTEST_CHECK_EQ(proc.sampling_factor(0), 2.0);
  DOCTEST_CHECK_EQ(proc.sampling_factor(1), 2.0);

  // with nonzero points for all processes, the weights are proportional to
  // the partial integrand standard deviations to the power of 2/3
  res1.n_trials = 100;
  res1.n_nonzero = 50;
  res1.sum = 200.0;
  res1.sum2 = 3200.0;
  proc.set_selection_weights_from_variances();
  const double w0 {std::pow(res0.integrand_stddev(), 2.0 / 3.0)};
  const double w1 {std::pow(res1.integrand_stddev(), 2.0 / 3.0)};
  DOCTEST_CHECK_EQ(proc.sampling_factor(0),
                   doctest::Approx((w0 + w1) / w0));
  DOCTEST_CHECK_EQ(proc.sampling_factor(1),
                   doctest::Approx((w0 + w1) / w1));
}

namespace {

std::vector<double> get_selection_weights(Process& proc)
{
  std::stringstream s;
  proc.write_selection_weights_to_stream(s);
  std::vector<double> weights;
  for (double w; s >> w;)
    weights.push_back(w);
  return weights;
}

void set_selection_weights(Process& proc, const std::vector<double>& weights)
{
  std::stringstream s;
  s.precision(17);
  for (const double w : weights)
    s << w << '\n';
  proc.set_selection_weights_from_stream(s);
}

// Whatever floor is asked for, the outcome must stay a usable distribution:
// Process::advance() needs a total of one, and no process may be starved.
void check_selection_weights_are_sane(const std::vector<double>& weights,
                                      double requested_min)
{
  const double guaranteed_min {
      std::min(requested_min, 1.0 / static_cast<double>(weights.size()))};
  double sum {0.0};
  for (const double w : weights) {
    DOCTEST_CHECK_GT(w, 0.0);
    DOCTEST_CHECK_GE(w, guaranteed_min * (1.0 - 1e-5));
    sum += w;
  }
  DOCTEST_CHECK_EQ(sum, doctest::Approx(1.0).epsilon(1e-5));
}

} // namespace

DOCTEST_TEST_CASE("minimum selection weight")
{
  Settings s {settings};
  s.process_specs = {"ppeej"};
  Process proc {s};
  DOCTEST_REQUIRE_EQ(proc.n_procs(), 6);

  const std::vector<std::pair<std::string, std::vector<double>>> inputs {
      {"uniform", {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}},
      {"mild spread", {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}},
      {"one dominant", {1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 0.995}},
      {"one starved", {1e-9, 0.2, 0.2, 0.2, 0.2, 0.2}},
      {"one exactly zero", {0.0, 0.2, 0.2, 0.2, 0.2, 0.2}},
      {"just below the floor", {0.01, 0.17, 0.18, 0.20, 0.22, 0.22}},
      {"all but one negligible", {1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1.0}},
  };

  // 1/6 is the equal share, 0.16 sits just below it, and the last two are the
  // unsatisfiable floors a large batch size with few points produces.
  const std::vector<double> floors {1e-6,      0.05, 0.16, 1.0 / 6.0,
                                    0.5, 999.96, 1e9};

  for (const auto& input_case : inputs) {
    const std::string& name {input_case.first};
    const std::vector<double>& input {input_case.second};
    for (const double floor : floors) {
      DOCTEST_CAPTURE(name);
      DOCTEST_CAPTURE(floor);
      set_selection_weights(proc, input);
      proc.enforce_minimum_selection_weight(floor);
      check_selection_weights_are_sane(get_selection_weights(proc), floor);
    }
  }
}

DOCTEST_TEST_CASE("minimum selection weight leaves sane weights untouched")
{
  Settings s {settings};
  s.process_specs = {"ppeej"};
  Process proc {s};
  DOCTEST_REQUIRE_EQ(proc.n_procs(), 6);

  // every weight is already above the floor, so none of them may move
  const std::vector<double> spread {0.12, 0.14, 0.16, 0.18, 0.19, 0.21};
  set_selection_weights(proc, spread);
  proc.enforce_minimum_selection_weight(0.1);
  auto weights {get_selection_weights(proc)};
  for (int i {0}; i < 6; ++i)
    DOCTEST_CHECK_EQ(weights[i], doctest::Approx(spread[i]));

  // an equal share exactly meets a floor of 1/6, so that is a no-op too
  const std::vector<double> uniform(6, 1.0 / 6.0);
  set_selection_weights(proc, uniform);
  proc.enforce_minimum_selection_weight(1.0 / 6.0);
  weights = get_selection_weights(proc);
  for (int i {0}; i < 6; ++i)
    DOCTEST_CHECK_EQ(weights[i], doctest::Approx(1.0 / 6.0));
}

DOCTEST_TEST_CASE("minimum selection weight of zero is a no-op")
{
  Settings s {settings};
  s.process_specs = {"ppee"};
  Process proc {s};
  set_selection_weights(proc, {1.0, 3.0});
  proc.enforce_minimum_selection_weight(0.0);
  const auto weights {get_selection_weights(proc)};
  DOCTEST_CHECK_EQ(weights[0], doctest::Approx(0.25));
  DOCTEST_CHECK_EQ(weights[1], doctest::Approx(0.75));
}

DOCTEST_TEST_CASE("minimum selection weight repairs degenerate input")
{
  Settings s {settings};
  s.process_specs = {"ppee"};
  Process proc {s};

  // an all-zero input makes the normalisation in
  // set_selection_weights_from_stream divide by zero, so these arrive as NaN
  set_selection_weights(proc, {0.0, 0.0});
  proc.enforce_minimum_selection_weight(0.1);
  const auto weights {get_selection_weights(proc)};
  DOCTEST_CHECK_EQ(weights[0], doctest::Approx(0.5));
  DOCTEST_CHECK_EQ(weights[1], doctest::Approx(0.5));
}
