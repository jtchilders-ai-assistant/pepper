// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "monte_carlo.h"

#include "mpi.h"
#include "print.h"
#include "settings.h"
#include <array>
#include <limits>

double MC_result::mean() const
{
  if (n_trials == 0)
    return 0.0;
  return sum / n_trials;
}

double MC_result::variance() const
{
  if (n_trials == 0)
    return std::numeric_limits<double>::infinity();
  const double integ_var {integrand_variance()};
  if (n_trials < 2)
    return integ_var;
  return integ_var / (n_trials - 1);
}

double MC_result::stddev() const
{
  if (n_trials == 0)
    return std::numeric_limits<double>::infinity();
  const double _mean {mean()};
  if (n_trials < 2)
    return std::abs(_mean);
  return std::sqrt((sum2 / n_trials - _mean * _mean) / (n_trials - 1));
}

double MC_result::integrand_variance() const
{
  if (n_trials == 0)
    return std::numeric_limits<double>::infinity();
  const double _mean {mean()};
  if (n_trials < 2)
    return _mean * _mean;
  return sum2 / n_trials - _mean * _mean;
}

double MC_result::integrand_stddev() const
{
  if (n_trials == 0)
    return std::numeric_limits<double>::infinity();
  const double _mean {mean()};
  if (n_trials < 2)
    return std::abs(_mean);
  return std::sqrt(sum2 / n_trials - _mean * _mean);
}

double MC_result::efficiency() const { return (double)n_nonzero / n_trials; }

double MC_result::cut_efficiency() const
{
  return (double)n_nonzero_after_cuts / n_trials;
}

double MC_result::unweighting_efficiency() const
{
  return (double)n_nonzero / n_nonzero_after_cuts;
}

double MC_result::kish_sample_size() const { return sum * sum / sum2; }

void MC_result::all_mpi_sum()
{
#if MPI_FOUND
  std::array<double, 2> sums {sum, sum2};
  Mpi::all_sum_d(sums);
  sum = sums[0];
  sum2 = sums[1];

  std::array<long, 3> n_events {n_trials, n_nonzero_after_cuts, n_nonzero};
  Mpi::all_sum_i(n_events);
  n_trials = n_events[0];
  n_nonzero_after_cuts = n_events[1];
  n_nonzero = n_events[2];
#endif
}

MC_result& MC_result::operator+=(const MC_result& rhs)
{
  sum += rhs.sum;
  sum2 += rhs.sum2;
  n_trials += rhs.n_trials;
  n_nonzero_after_cuts += rhs.n_nonzero_after_cuts;
  n_nonzero += rhs.n_nonzero;
  return *this;
}

std::ostream& operator<<(std::ostream& os, const MC_result& res)
{
  double rel_unc {1.0};
  if (res.mean() != 0.0)
    rel_unc = res.stddev() / res.mean();

  double rel_nonzero {1.0};
  if (res.n_trials != 0.0)
    rel_nonzero = double(res.n_nonzero) / res.n_trials;

  os << Msg::green << res.mean() << " +- " << res.stddev() << " pb"
     << Msg::reset << " (" << rel_unc * 100.0 << " %"
     << ")\n";
  os << res.n_nonzero << " of " << res.n_trials << " events are non-zero ("
     << 100.0 * rel_nonzero << " %)";
  return os;
}

std::ostream& operator<<(std::ostream& os, const MC_result::Raw_printer& raw)
{
  return os << raw.data.sum << ' ' << raw.data.sum2 << ' ' << raw.data.n_trials
            << ' ' << raw.data.n_nonzero_after_cuts << ' '
            << raw.data.n_nonzero;
}

std::istream& operator>>(std::istream& os, MC_result::Raw_printer raw)
{
  return os >> raw.data.sum >> raw.data.sum2 >> raw.data.n_trials >>
         raw.data.n_nonzero_after_cuts >> raw.data.n_nonzero;
}

bool MC_targets::check(long batch, const MC_result& result) const
{
  long n_nonzero {result.n_nonzero};
  double stddev {result.stddev()};
  scale_comparison_data_for_mpi(batch, n_nonzero, stddev);
  return check(batch, n_nonzero, result.mean(), stddev);
}

bool MC_targets::check_total(long batch, const MC_result& result) const
{
  return check(batch, result.n_nonzero, result.mean(), result.stddev());
}

bool MC_targets::check(long batch, long n_nonzero, double mean,
                       double stddev) const
{
  if (batch < n_min_batches)
    return false;

  if (n_nonzero < n_min_nonzero)
    return false;

  if (!std::isinf(max_rel_stddev)) {
    if (mean == 0.0 || stddev / mean > max_rel_stddev)
      return false;
  }

  return true;
}

int MC_targets::estimate_n_batches(long batch, bool last_batch_was_zero,
                                   const MC_result& result) const
{
  if (n_min_nonzero > 0 && result.n_nonzero == 0)
    return std::numeric_limits<int>::quiet_NaN();

  const double mean {result.mean()};
  if (std::isinf(max_rel_stddev) && mean == 0)
    return std::numeric_limits<int>::quiet_NaN();

  if (last_batch_was_zero && should_finish_with_nonzero_batch &&
      result.n_trials == 0)
    return std::numeric_limits<int>::quiet_NaN();

  long n_nonzero {result.n_nonzero};
  double stddev {result.stddev()};
  scale_comparison_data_for_mpi(batch, n_nonzero, stddev);
  const double batch_d {static_cast<double>(batch)};

  double estimate {static_cast<double>(n_min_batches)};

  if (n_min_nonzero > 0) {
    const double n_nonzero_estimate {
        batch_d /
        (static_cast<double>(n_nonzero) / static_cast<double>(n_min_nonzero))};
    estimate = std::max(estimate, n_nonzero_estimate);
  }

  if (std::isinf(max_rel_stddev)) {
    const double stddev_estimate {batch_d /
                                  (square(max_rel_stddev / (stddev / mean)))};
    estimate = std::max(estimate, stddev_estimate);
  }

  if (last_batch_was_zero && should_finish_with_nonzero_batch) {
    const double p_onezero = static_cast<double>(result.n_nonzero) /
                             static_cast<double>(result.n_trials);
    const double p_allzero =
        std::pow(p_onezero, static_cast<double>(result.n_trials) / batch_d);
    const double nonzero_batch_estimate {1.0 / (1.0 - p_allzero)};
    estimate = std::max(estimate, nonzero_batch_estimate);
  }

  return std::ceil(estimate / Mpi::n_ranks());
}

void MC_targets::replace_n_min_nonzero_with_n_min_batches_target(
    double expected_n_nonzero_per_batch)
{
  // Estimate number of trials needed
  const double n_batches {static_cast<double>(n_min_nonzero) /
                         expected_n_nonzero_per_batch};
  n_min_batches = std::max(
      n_min_batches, static_cast<long>(std::ceil(n_batches)));
  n_min_nonzero = 0;
}

void MC_targets::scale_comparison_data_for_mpi(long& batch, long& n_nonzero,
                                               double& stddev)
{
  // Modify statistical criteria to take into account MPI parallelisation.
  // Note that for n_nonzero and for the relative standard deviation,
  // we assume that the statistics are the same across all ranks,
  // which is of course only an estimate.
  const int n_ranks {Mpi::n_ranks()};
  batch *= n_ranks;
  n_nonzero *= n_ranks;
  stddev /= std::sqrt(n_ranks);
}


std::ostream& operator<<(std::ostream& os, const MC_targets& targets)
{
  int n_conditions {0};
  bool is_fuzzy {false};
  if (targets.n_min_batches > 0) {
    os << "no. of batches >= " << targets.n_min_batches;
    ++n_conditions;
  }
  if (targets.n_min_nonzero > 0) {
    if (n_conditions > 0)
      os << " and ";
    os << "no. of non-zero events >= " << targets.n_min_nonzero;
    ++n_conditions;
    if (!is_fuzzy)
      is_fuzzy = Mpi::n_ranks() > 0;
  }
  if (!std::isinf(targets.max_rel_stddev)) {
    if (n_conditions > 0)
      os << " and ";
    os << "rel. std. dev. < " << targets.max_rel_stddev;
    ++n_conditions;
    if (!is_fuzzy)
      is_fuzzy = Mpi::n_ranks() > 0;
  }
  if (n_conditions == 0)
    os << "<no target defined>";
  if (is_fuzzy)
    os << " (approximately)";
  return os;
}

bool MC_batch_generation_data::done() const
{
  return targets.check(batch, result);
}

void MC_batch_generation_data::next()
{
  ++batch;
  if (targets.should_finish_with_nonzero_batch && n_zero_batches_since_last_write > 0 &&
      targets.n_min_batches == batch) {
    targets.n_min_batches = batch + 1;
    did_continue_due_to_zero_batch = true;
  }
  else {
    did_continue_due_to_zero_batch = false;
  }
}

int MC_batch_generation_data::estimate_n_batches() const
{
  return targets.estimate_n_batches(batch, did_continue_due_to_zero_batch,
                                    result);
}
