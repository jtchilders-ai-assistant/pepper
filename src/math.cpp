// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "math.h"
#include "mpi.h"
#include "print.h"
#include <array>
#include <sstream>

double MC_result::mean() const
{
  if (n_trials == 0)
    return 0.0;
  return sum / n_trials;
}

double MC_result::variance() const
{
  const double integ_var {integrand_variance()};
  if (n_trials < 2)
    return integ_var;
  return integ_var / (n_trials - 1);
}

double MC_result::stddev() const
{
  const double _mean {mean()};
  if (n_trials < 2)
    return std::abs(_mean);
  return std::sqrt((sum2 / n_trials - _mean * _mean) / (n_trials - 1));
}

double MC_result::integrand_variance() const
{
  const double _mean {mean()};
  if (n_trials < 2)
    return _mean * _mean;
  return sum2 / n_trials - _mean * _mean;
}

double MC_result::integrand_stddev() const
{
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

std::vector<int> revert_perm(const std::vector<int>& perm)
{
  const size_t n {perm.size()};
  std::vector<int> rperm(n);
  for (size_t i {0}; i < n; ++i) {
    rperm[perm[i]] = i;
  }
  return rperm;
}

std::vector<int> concat_perms(const std::vector<int>& a,
                              const std::vector<int>& b,
                              const std::vector<int>& c)
{
  size_t size {a.size()};
  std::vector<int> combined(c.size(), -1);
  for (size_t i {0}, j {0}; i < size; ++i) {
    if (a[i] == -1 || b[a[i]] == -1) {
      j++;
      continue;
    }
    combined[c[b[a[i]]]] = j;
    j++;
  }
  return combined;
}


void Common_mean_estimator::update_estimators() const
{
  if (!needs_evaluation)
    return;
  _mean = weighted_sum / sum_of_weights;
  _stddev = sqrt(1.0 / sum_of_weights);
  _chi2 = 0.0;
  // the number of observations, which is also the number of degrees of
  // freedom for evaluating the Q value
  const int n_obs {static_cast<int>(means.size())};
  if (n_obs > 0) {
    for (int i {0}; i < n_obs; ++i) {
      _chi2 += square(_mean - means[i]) * inverse_variances[i];
    }
  }
  _dof = n_obs;
  _qvalue = NAN;
  if (n_obs > 0 && _chi2 >= 0)
    _qvalue = gammaQ((double)n_obs / 2.0, _chi2 / 2.0);
  needs_evaluation = false;
}

double gammaQ(double a, double x, double rtol, int itmax)
{
  // Complement of normalized incomplete gamma function, Q(a,x).
  //
  // Q(a, x) = 1/Gamma(a) * \int_x^\infty dt exp(-t) t ** (a-1) = 1 - P(a, x)
  //
  // Code adapted from
  // https://github.com/gplepage/gvar/blob/main/src/gvar/_utilities.pyx
  assert(x >= 0);
  assert(a >= 0);
  if (x == 0)
    return 1.0;
  if (a == 0)
    return 0.0;
  if (x < a + 1.0)
    return 1.0 - gammaP_ser(a, x, rtol, itmax);
  return gammaQ_cf(a, x, rtol, itmax);
}

double gammaP_ser(double a, double x, double rtol, int itmax)
{
  // Power series expansion for P(a, x) (for x < a+1).
  //
  // P(a, x) = 1/Gamma(a) * \int_0^x dt exp(-t) t ** (a-1) = 1 - Q(a, x)
  //
  // Code adapted from
  // https://github.com/gplepage/gvar/blob/main/src/gvar/_utilities.pyx
  if (x == 0)
    return 0.0;
  double ans {0.0};
  double term {1.0 / x};
  for (int n {0}; n < itmax; n++) {
    term *= x / (a + n);
    ans += term;
    if (std::abs(term) < rtol * std::abs(ans))
      break;
    if (n + 1 == itmax) {
      WARN("gammaP convergence not complete -- want: ",
          std::abs(term), " << ", rtol * std::abs(ans));
    }
  }
  const double log_ans {std::log(ans) - x + (a * std::log(x)) - std::lgamma(a)};
  return std::exp(log_ans);
}

double gammaQ_cf(double a, double x, double rtol, int itmax)
{
  // Continuing fraction expansion for Q(a, x) (for x > a+1).
  //
  // Q(a, x) = 1/Gamma(a) * \int_x^\infty dt exp(-t) t ** (a-1) = 1 - P(a, x)
  // Uses Lentz's algorithm for continued fractions.
  //
  // Code adapted from
  // https://github.com/gplepage/gvar/blob/main/src/gvar/_utilities.pyx

  const double tiny {1e-30};

  double den {x + 1. - a};
  if (std::abs(den) < tiny) {
    den = tiny;
  }
  double Cj {x + 1.0 - a + (1.0 / tiny)};
  double Dj {1.0 / den};
  double fj {Cj * Dj * tiny};
  for (int j {1}; j < itmax; j++) {
      const double aj {- j * (j - a)};
      const double bj {x + (2 * j) + 1.0 - a};
      Dj = bj + aj * Dj;
      if (std::abs(Dj) < tiny) {
        Dj = tiny;
      }
      Dj = 1.0 / Dj;
      Cj = bj + aj / Cj;
      if (std::abs(Cj) < tiny) {
        Cj = tiny;
      }
      const double fac {Cj * Dj};
      fj = fac * fj;
      if (std::abs(fac - 1) < rtol) {
        break;
      }
  }
  return std::exp(std::log(fj) - x + (a * std::log(x)) - std::lgamma(a));
}
