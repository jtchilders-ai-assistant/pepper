// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "process_survey_data.h"

#include <algorithm>

void Process_survey_data::read_optimisation_data(
    std::istream& stream, int n)
{
  // read efficiency
  stream >> expected_efficiency;
  // resize storage
  partial_results.resize(n);
  unbiased_partial_results.resize(n);
  partial_abs_results.resize(n);
  partial_mean_abs_weights.resize(n);
  for (int i {0}; i < n; ++i) {
    // read partial results
    stream >> partial_results[i].raw();
    stream >> partial_abs_results[i].raw();
  }
  update_partial_mean_abs_weights();
}

void Process_survey_data::write_optimisation_data(
    std::ostream& stream)
{
  const auto precision {stream.precision(18)};
  stream << expected_efficiency << '\n';
  const size_t n {partial_abs_results.size()};
  for (size_t i {0}; i < n; ++i) {
    stream << partial_results[i].raw() << '\n';
    stream << partial_abs_results[i].raw() << '\n';
  }
  stream.precision(precision);
}

void Process_survey_data::read_integration_data(
    std::istream& stream, int n)
{
  // read efficiency
  stream >> expected_efficiency;
  // resize storage
  partial_results.resize(n);
  partial_max_weights.resize(n);
  for (int i {0}; i < n; ++i) {
    // read partial results
    stream >> partial_results[i].raw();
  }
  for (int i {0}; i < n; ++i) {
    stream >> partial_max_weights[i];
  }
}

void Process_survey_data::write_integration_data(
    std::ostream& stream)
{
  const auto precision {stream.precision(18)};
  stream << expected_efficiency << '\n';
  const size_t n {partial_results.size()};
  for (size_t i {0}; i < n; ++i)
    stream << partial_results[i].raw() << '\n';
  stream.precision(precision);
}

void Process_survey_data::start_optimisation(int n)
{
  result.clear();
  unbiased_result.clear();
  partial_results.resize(n);
  unbiased_partial_results.resize(n);
  partial_abs_results.resize(n);
  partial_mean_abs_weights.resize(n);
}

void Process_survey_data::stop_optimisation()
{
  update_partial_mean_abs_weights();
  phasespace_efficiency = static_cast<double>(iter_result.n_nonzero) /
                          static_cast<double>(iter_result.n_trials);
  // since optimisation precedes integration (which might not even be enabled),
  // the expected efficiency is for now equal to the phase-space efficiency;
  // this might later be updated, when there is additional information
  expected_efficiency = phasespace_efficiency;
}

void Process_survey_data::start_integration(int n)
{
  result.clear();
  unbiased_result.clear();
  partial_results.clear();
  unbiased_partial_results.clear();
  partial_abs_results.clear();
  partial_results.resize(n);
  unbiased_partial_results.resize(n);
  partial_abs_results.resize(n);
  partial_max_weights.resize(n, std::numeric_limits<double>::lowest());
}

void Process_survey_data::stop_integration()
{
  const double mean_weight {result.sum / static_cast<double>(result.n_nonzero)};
  const double overall_w_max {*std::max_element(partial_max_weights.cbegin(),
                                                partial_max_weights.cend())};
  const double unweighting_efficiency = mean_weight / overall_w_max;
  expected_efficiency = phasespace_efficiency * unweighting_efficiency;
}

void Process_survey_data::start_iteration(int n)
{
  if (partial_iter_results.empty()) {
    partial_iter_results.resize(n);
    unbiased_partial_iter_results.resize(n);
  }
  else {
    for (auto& res : partial_iter_results)
      res.clear();
    for (auto& res : unbiased_partial_iter_results)
      res.clear();
  }
  if (partial_iter_abs_results.empty())
    partial_iter_abs_results.resize(n);
  else
    for (auto& res : partial_iter_abs_results)
      res.clear();
  iter_result.clear();
  unbiased_iter_result.clear();
}

void Process_survey_data::stop_iteration()
{
  const size_t n {partial_results.size()};
  for (size_t i {0}; i < n; ++i) {
    partial_iter_results[i].all_mpi_sum();
    partial_results[i] += partial_iter_results[i];
    unbiased_partial_iter_results[i].all_mpi_sum();
    unbiased_partial_results[i] += unbiased_partial_iter_results[i];
    partial_iter_abs_results[i].all_mpi_sum();
    partial_abs_results[i] += partial_iter_abs_results[i];
  }

  iter_result.all_mpi_sum();
  unbiased_iter_result.all_mpi_sum();
  result += iter_result;
  unbiased_result += unbiased_iter_result;
}

void Process_survey_data::update_iter_stats(int i, int n_trials, int n_passed)
{
  partial_iter_results[i].n_trials += n_trials;
  partial_iter_results[i].n_nonzero_after_cuts += n_passed;
  partial_iter_results[i].n_nonzero += n_passed;

  unbiased_partial_iter_results[i].n_trials += n_trials;
  unbiased_partial_iter_results[i].n_nonzero_after_cuts += n_passed;
  unbiased_partial_iter_results[i].n_nonzero += n_passed;

  partial_iter_abs_results[i].n_trials += n_trials;
  partial_iter_abs_results[i].n_nonzero_after_cuts += n_passed;
  partial_iter_abs_results[i].n_nonzero += n_passed;

  iter_result.n_trials += n_trials;
  iter_result.n_nonzero_after_cuts += n_passed;
  iter_result.n_nonzero += n_passed;

  unbiased_iter_result.n_trials += n_trials;
  unbiased_iter_result.n_nonzero_after_cuts += n_passed;
  unbiased_iter_result.n_nonzero += n_passed;
}

void Process_survey_data::update_partial_iter_weights(int i, double w,
                                                      double ps_bias)
{
  const double w_biased {w * ps_bias};
  partial_iter_results[i].sum += w_biased;
  partial_iter_results[i].sum2 += w_biased * w_biased;
  unbiased_partial_iter_results[i].sum += w;
  unbiased_partial_iter_results[i].sum2 += w * w;
  partial_iter_abs_results[i].sum += std::abs(w_biased);
  partial_iter_abs_results[i].sum2 += w_biased * w_biased;
}

void Process_survey_data::update_iter_weights(double w, double ps_bias)
{
  const double w_biased {w * ps_bias};
  iter_result.sum += w_biased;
  iter_result.sum2 += w_biased * w_biased;

  unbiased_iter_result.sum += w;
  unbiased_iter_result.sum2 += w * w;
}

void Process_survey_data::update_partial_max_weights(int i, double w,
                                                     double ps_bias)
{
  partial_max_weights[i] = std::max(partial_max_weights[i], std::abs(w * ps_bias));
}

void Process_survey_data::update_partial_mean_abs_weights()
{
  const size_t n {partial_abs_results.size()};
  for (size_t i {0}; i < n; ++i) {
    partial_mean_abs_weights[i] =
        partial_abs_results[i].sum /
        static_cast<double>(partial_abs_results[i].n_nonzero);
  }
}
