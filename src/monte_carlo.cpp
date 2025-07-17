// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "monte_carlo.h"

#include "mpi.h"
#include "print.h"
#include "settings.h"
#include <array>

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

MC_targets::MC_targets(const Settings& s) :
  n_min_batches {s.n_min_batches},
  n_min_nonzero {s.n_min_nonzero},
  max_stddev {s.max_rel_stddev}
{
}

bool MC_targets::check(int batch, const MC_result& result) const
{
  // Modify statistical criteria to take into account MPI parallelisation.
  // Note that for n_nonzero and stddev we assume that the statistics
  // are the same across all ranks, which is of course only an estimate.
  const int n_ranks {Mpi::n_ranks()};
  batch *= n_ranks;
  long n_nonzero = result.n_nonzero * n_ranks;
  // TODO: guard against results.mean() == 0
  double stddev = result.stddev() / result.mean() / std::sqrt(n_ranks);
  return (batch >= n_min_batches && n_nonzero >= n_min_nonzero &&
          stddev < max_stddev);
};

int MC_targets::estimate_n_batches(int batch, const MC_result& result) const
{
  // TODO: remove duplication with previous function's n_ranks handling
  const int n_ranks {Mpi::n_ranks()};
  batch *= n_ranks;
  long n_nonzero = result.n_nonzero * n_ranks;
  // TODO: guard against results.mean() == 0
  double stddev = result.stddev() / result.mean() / std::sqrt(n_ranks);

  double estimate =
      std::max((double)n_min_batches,
               std::ceil(batch / ((double)n_nonzero / (double)n_min_nonzero)));
  estimate =
      std::max(estimate, std::ceil(batch / (square(max_stddev / stddev))));

  if (should_finish_with_nonzero_batch) {
    double p_onezero = (double)result.n_nonzero / (double)result.n_trials;
    double p_allzero = std::pow(p_onezero, result.n_trials / batch);
    estimate = std::max(estimate, 1.0 / (1.0 - p_allzero));
  }

  return static_cast<int>(estimate);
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
  if (targets.max_stddev < std::numeric_limits<double>::max()) {
    if (n_conditions > 0)
      os << " and ";
    os << "std. dev. < " << targets.max_stddev;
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

bool MC_batch_stepper::done(const MC_result& result) const
{
  return targets.check(current, result);
}

void MC_batch_stepper::next()
{
  ++current;
  if (targets.should_finish_with_nonzero_batch && n_zero_since_last_write > 0 &&
      targets.n_min_batches == current) {
    targets.n_min_batches = current + 1;
    did_continue_due_to_zero_batch = true;
  }
  else {
    did_continue_due_to_zero_batch = false;
  }
}
