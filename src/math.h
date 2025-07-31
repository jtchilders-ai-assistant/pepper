// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_MATH_H
#define PEPPER_MATH_H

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

struct MC_result {
  double sum {0.0};
  double sum2 {0.0};
  long n_trials {0};
  long n_nonzero_after_cuts {0};
  long n_nonzero {0};

  double mean() const;
  double efficiency() const;
  double cut_efficiency() const;
  double unweighting_efficiency() const;
  double kish_sample_size() const;

  // MC estimators for the variance/standard deviation of the estimated mean
  double variance() const;
  double stddev() const;

  // MC estimator for the variance/standard deviation of the function being
  // integrated
  double integrand_variance() const;
  double integrand_stddev() const;

  void all_mpi_sum();

  friend bool operator==(const MC_result& lhs, const MC_result& rhs)
  {
    return (lhs.sum == rhs.sum &&
            lhs.sum2 == rhs.sum2 &&
            lhs.n_trials == rhs.n_trials &&
            lhs.n_nonzero_after_cuts == rhs.n_nonzero_after_cuts &&
            lhs.n_nonzero == rhs.n_nonzero);
  }
  friend bool operator!=(const MC_result& lhs, const MC_result& rhs)
  {
    return !(lhs == rhs);
  }

  MC_result& operator+=(const MC_result&);
  friend MC_result operator+(MC_result lhs, const MC_result& rhs)
  {
    return lhs += rhs;
  }

  void clear() {
    sum = 0.0;
    sum2 = 0.0;
    n_trials = 0;
    n_nonzero_after_cuts = 0;
    n_nonzero = 0;
  }

  // (nicely formatted) stream operation, use the proxy returned by raw()
  // instead to print the data on one line, without any formatting
  friend std::ostream& operator<<(std::ostream& os, const MC_result&);

  // a raw printing wrapper; this is never instantiated explicitly, but only
  // used via the public raw() member function defined below
  struct Raw_printer {
    Raw_printer(MC_result& d) : data {d} {}
    friend std::ostream& operator<<(std::ostream& os, const Raw_printer&);
    friend std::istream& operator>>(std::istream& os, Raw_printer);
    MC_result& data;
  };

  // define raw data printing without any formatting, use it like this:
  // println(mc_result.raw());
  Raw_printer raw() { return Raw_printer {*this}; }
};

struct MC_batch_generation_data {
  MC_result result;
  int n_batches {0};
  int batch_size {0};
  int batch {0};
  int n_zero_batches_since_last_write {0};
  bool done() { return batch >= n_batches; }
};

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
  void add_observation(const MC_result& mc)
  {
    add_observation(mc.mean(), mc.variance());
  }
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

#endif
