// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "integration_results.h"

void Integration_results::read_optimisation_data(
    std::istream& stream, int n)
{
  // read efficiency
  stream >> expected_efficiency;
  // resize storage
  partial.resize(n);
  partial_abs.resize(n);
  partial_mean_abs_weights.resize(n);
  for (int i {0}; i < n; ++i) {
    // read partial results
    stream >> partial[i].raw();
    stream >> partial_abs[i].raw();
  }
  update_partial_mean_abs_weights();
}

void Integration_results::write_optimisation_data(
    std::ostream& stream)
{
  const auto precision {stream.precision(18)};
  stream << expected_efficiency << '\n';
  const size_t n {partial_abs.size()};
  for (size_t i {0}; i < n; ++i) {
    stream << partial[i].raw() << '\n';
    stream << partial_abs[i].raw() << '\n';
  }
  stream.precision(precision);
}

void Integration_results::read_integration_data(
    std::istream& stream, int n)
{
  // read efficiency
  stream >> expected_efficiency;
  // resize storage
  partial.resize(n);
  partial_max_weights.resize(n);
  for (int i {0}; i < n; ++i) {
    // read partial results
    stream >> partial[i].raw();
    stream >> partial_max_weights[i];
  }
}

void Integration_results::write_integration_data(
    std::ostream& stream)
{
  const auto precision {stream.precision(18)};
  stream << expected_efficiency << '\n';
  const size_t n {partial.size()};
  for (size_t i {0}; i < n; ++i)
    stream << partial[i].raw() << '\n';
  stream.precision(precision);
}

void Integration_results::start_optimisation(int n)
{
  total.clear();
  partial.resize(n);
  partial_abs.resize(n);
  partial_mean_abs_weights.resize(n);
}

void Integration_results::stop_optimisation()
{
  update_partial_mean_abs_weights();
  phasespace_efficiency = static_cast<double>(total.n_nonzero) /
                          static_cast<double>(total.n_trials);
  // since optimisation precedes integration (which might not even be enabled),
  // the expected efficiency is for now equal to the phase-space efficiency;
  // this might later be updated, when there is additional information
  expected_efficiency = phasespace_efficiency;
}

void Integration_results::start_integration(int n)
{
  total.clear();
  partial.clear();
  partial_abs.clear();
  partial.resize(n);
  partial_abs.resize(n);
  partial_max_weights.resize(n, std::numeric_limits<double>::lowest());
}

void Integration_results::stop_integration()
{
  const double mean_weight {total.sum / static_cast<double>(total.n_nonzero)};
  const double overall_w_max {*std::max_element(partial_max_weights.cbegin(),
                                                partial_max_weights.cend())};
  const double unweighting_efficiency = mean_weight / overall_w_max;
  expected_efficiency = phasespace_efficiency * unweighting_efficiency;
}

void Integration_results::start_iteration(int n)
{
  if (partial_iter.empty())
    partial_iter.resize(n);
  else
    for (auto& res : partial_iter)
      res.clear();
  if (partial_iter_abs.empty())
    partial_iter_abs.resize(n);
  else
    for (auto& res : partial_iter_abs)
      res.clear();
  iter.clear();
}

void Integration_results::stop_iteration()
{
  const size_t n {partial.size()};
  for (size_t i {0}; i < n; ++i) {
    partial_iter[i].all_mpi_sum();
    partial[i] += partial_iter[i];
    partial_iter_abs[i].all_mpi_sum();
    partial_abs[i] += partial_iter_abs[i];
  }

  iter.all_mpi_sum();
  total += iter;
}

void Integration_results::update_iter_stats(int i, int n_trials, int n_passed)
{
  partial_iter[i].n_trials += n_trials;
  partial_iter[i].n_nonzero_after_cuts += n_passed;
  partial_iter[i].n_nonzero += n_passed;

  partial_iter_abs[i].n_trials += n_trials;
  partial_iter_abs[i].n_nonzero_after_cuts += n_passed;
  partial_iter_abs[i].n_nonzero += n_passed;

  iter.n_trials += n_trials;
  iter.n_nonzero_after_cuts += n_passed;
  iter.n_nonzero += n_passed;
}

void Integration_results::update_partial_iter_weights(int i, double w)
{
  partial_iter[i].sum += w;
  partial_iter[i].sum2 += w * w;
  partial_iter_abs[i].sum += std::abs(w);
  partial_iter_abs[i].sum2 += w * w;
}

void Integration_results::update_iter_weights(double w)
{
  iter.sum += w;
  iter.sum2 += w * w;
}

void Integration_results::update_partial_max_weights(int i, double w)
{
  partial_max_weights[i] = std::max(partial_max_weights[i], std::abs(w));
}

void Integration_results::update_partial_mean_abs_weights()
{
  const size_t n {partial_abs.size()};
  for (size_t i {0}; i < n; ++i) {
    partial_mean_abs_weights[i] =
        partial_abs[i].sum /
        static_cast<double>(partial_abs[i].n_nonzero);
  }
}
