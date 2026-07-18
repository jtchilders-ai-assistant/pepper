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

#include <cmath>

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
