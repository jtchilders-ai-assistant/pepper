/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_MATH_H
#define PEPPER_MATH_H

#define PEPPER_E         2.71828182845904523536028747135266250   /* e              */
#define PEPPER_LOG2E     1.44269504088896340735992468100189214   /* log2(e)        */
#define PEPPER_LOG10E    0.434294481903251827651128918916605082  /* log10(e)       */
#define PEPPER_LN2       0.693147180559945309417232121458176568  /* loge(2)        */
#define PEPPER_LN10      2.30258509299404568401799145468436421   /* loge(10)       */
#define PEPPER_PI        3.14159265358979323846264338327950288   /* pi             */
#define PEPPER_PI_2      1.57079632679489661923132169163975144   /* pi/2           */
#define PEPPER_PI_4      0.785398163397448309615660845819875721  /* pi/4           */
#define PEPPER_1_PI      0.318309886183790671537767526745028724  /* 1/pi           */
#define PEPPER_2_PI      0.636619772367581343075535053490057448  /* 2/pi           */
#define PEPPER_2_SQRTPI  1.12837916709551257389615890312154517   /* 2/sqrt(pi)     */
#define PEPPER_SQRT2     1.41421356237309504880168872420969808   /* sqrt(2)        */
#define PEPPER_SQRT1_2   0.707106781186547524400844362104849039  /* 1/sqrt(2)      */

#include "pepper/config.h"

#include <cassert>
#include <vector>

#include "Kokkos_Complex.hpp"
namespace Complex = Kokkos;
using namespace std::complex_literals;
namespace Kokkos{
  template<typename T>
  KOKKOS_INLINE_FUNCTION void swap(T& a, T& b){
    auto aa = a;
    a = b;
    b = aa;
  }
}

using C = Complex::complex<double>;

// fmadd drop-in for non-SIMD builds. On GPUs it uses their FMA instructions,
// like SIMD builds do on the CPU (see simd_complex.h); on the host, C keeps
// the regular x * y + z.
KOKKOS_INLINE_FUNCTION C fmadd(const C& x, const C& y, const C& z)
{
  KOKKOS_IF_ON_DEVICE((return C(Kokkos::fma(x.real(), y.real(),
                                            Kokkos::fma(-x.imag(), y.imag(),
                                                        z.real())),
                                Kokkos::fma(x.real(), y.imag(),
                                            Kokkos::fma(x.imag(), y.real(),
                                                        z.imag())));))
  KOKKOS_IF_ON_HOST((return x * y + z;))
}
KOKKOS_INLINE_FUNCTION C fmadd(const C& x, double y, const C& z)
{
  KOKKOS_IF_ON_DEVICE((return C(Kokkos::fma(x.real(), y, z.real()),
                                Kokkos::fma(x.imag(), y, z.imag()));))
  KOKKOS_IF_ON_HOST((return x * y + z;))
}

struct MC_result;

struct Value_with_error {
  double value {0.0};
  double error {0.0};
  void clear() {
    value = 0.0;
    error = 0.0;
  }
  friend std::ostream& operator<<(std::ostream& os, const Value_with_error& res)
  {
    return os << res.value << " +- " << res.error;
  }
};


template <typename T> KOKKOS_INLINE_FUNCTION T square(T x) { return x * x; }

KOKKOS_INLINE_FUNCTION int factorial(int n) noexcept
{
  assert(n >= 0);
  int ret {1};
  for (int i {1}; i < n + 1; ++i)
    ret *= i;
  return ret;
}

// Cf. https://stackoverflow.com/questions/44718971/calculate-binomial-coffeficient-very-reliably
constexpr inline size_t binom(size_t n, size_t k) noexcept
{
  return
    (        k> n  )? 0 :          // out of range
    (k==0 || k==n  )? 1 :          // edge
    (k==1 || k==n-1)? n :          // first
    (     k+k < n  )?              // recursive:
    (binom(n-1,k-1) * n)/k :       //  path to k=1   is faster
    (binom(n-1,k) * n)/(n-k);      //  path to k=n-1 is faster
}

std::vector<int> revert_perm(const std::vector<int>&);

// Concatenate permutations, allowing for a.size() >= b.size() >= c.size() =
// returned.size(). -1 can be used as a marker in the input permutations to
// denote entries that are permuted nowhere.
std::vector<int> concat_perms(const std::vector<int>& a,
                              const std::vector<int>& b,
                              const std::vector<int>& c);

template <typename T> struct Squared_multiplies {
  KOKKOS_INLINE_FUNCTION
  T operator()(const T& lhs, const T& rhs) const
  {
    return lhs * lhs * rhs * rhs;
  }
};

// Class for calculating a weighted mean of several observations as a maximum
// likelihood estimator of the mean of the probability distributions from which
// the observations have been drawn, under the assumption that they are
// independent and normally distributed with the same mean. Also see
// https://en.wikipedia.org/wiki/Weighted_arithmetic_mean, and
// https://vegas.readthedocs.io/en/latest/tutorial.html for the exact same
// application we are using this code as well.
//
// The weighted mean is given by
//
//   mu = sum mu_i * w_i / sum w_i,
//
// with the weights given by the inverse variances of the individual
// observations, i.e.
//
//   w_i = 1/sigma_i^2.
//
// The standard error of the weighted mean is:
//
//   sigma = sqrt(1/sum w_i).
//
class Common_mean_estimator {
public:
  void reserve(size_t n)
  {
    means.reserve(n);
    inverse_variances.reserve(n);
  }
  void add_observation(const MC_result&);
  void add_observation(double mean, double variance)
  {
    means.push_back(mean);
    inverse_variances.push_back(1 / variance);
    weighted_sum += mean / variance;
    sum_of_weights += 1.0 / variance;
    needs_evaluation = true;
  }
  double mean() const
  {
    update_estimators();
    return _mean;
  }
  double stddev() const
  {
    update_estimators();
    return _stddev;
  }
  int dof() const
  {
    update_estimators();
    return _dof;
  }
  double chi2() const
  {
    update_estimators();
    return _chi2;
  }
  double qvalue() const
  {
    update_estimators();
    return _qvalue;
  }

private:
  void update_estimators() const;
  // observations of means and the associated inverse variances (= weights)
  std::vector<double> means;
  std::vector<double> inverse_variances;
  // cumulative sums
  double weighted_sum {0.0};
  double sum_of_weights {0.0};
  // are the cached estimators up-to-date?
  mutable bool needs_evaluation {true};
  // cached estimators; need to be re-evaluated after data modification
  mutable double _mean {0.0};
  mutable double _stddev {0.0};
  mutable int _dof {0};
  mutable double _chi2 {0.0};
  mutable double _qvalue {NAN};
};

double gammaQ(double a, double x, double rtol=1e-5, int itmax=10000);
double gammaP_ser(double a, double x, double rtol, int itmax);
double gammaQ_cf(double a, double x, double rtol, int itmax);

// Class for detecting the convergence of a series of observations of an error
// measure that is being minimized iteratively, e.g. by a phase-space
// optimization. The series counts as converged when there has been no
// significant improvement for a given number of consecutive observations. An
// improvement is significant when the observed value undercuts the reference
// value by more than the given relative threshold; only then the reference
// value is updated (and the counter reset). Keeping the reference value
// anchored in between significant improvements lets slow improvements
// accumulate over several observations instead of being masked by comparing
// only consecutive observations.
//
// A non-positive threshold or number of observations disables the check, i.e.
// has_converged() then always returns false.
class Convergence_checker {
public:
  Convergence_checker(double rel_improvement_threshold, int n_observations)
      : threshold {rel_improvement_threshold}, n_required {n_observations}
  {
  }
  bool enabled() const { return threshold > 0.0 && n_required > 0; }
  void add_observation(double value);
  bool has_converged() const
  {
    return enabled() && n_without_improvement >= n_required;
  }

private:
  double threshold;
  int n_required;
  double reference {NAN};
  int n_without_improvement {0};
};

#endif
