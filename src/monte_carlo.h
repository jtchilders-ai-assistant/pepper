/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_MONTE_CARLO_H
#define PEPPER_MONTE_CARLO_H

#include <cmath>
#include <limits>
#include <iostream>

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

struct MC_targets {
  long n_min_batches {0};
  long n_min_nonzero {0};
  double max_rel_stddev {std::numeric_limits<double>::infinity()};
  // If you add a member variable, consider to also add it to serialize().

  bool should_finish_with_nonzero_batch {false};
  /// Check the targets using the result of this rank only, and assuming that
  /// the ones of the other ranks are similar.
  bool check(long batch, const MC_result&) const;
  /// Check the targets using the sum of the results of all ranks.
  bool check_total(long batch, const MC_result&) const;
  int estimate_n_batches(long batch, bool last_batch_was_zero,
                         const MC_result&) const;
  bool are_trivial() const
  {
    return (n_min_batches <= 0 && n_min_nonzero <= 0 &&
            std::isinf(max_rel_stddev));
  }
  void replace_n_min_nonzero_with_n_min_batches_target(
      double expected_n_nonzero_per_batch);

  friend std::ostream& operator<<(std::ostream& os, const MC_targets&);

  template <class Archive> void serialize(Archive& ar)
  {
    ar(n_min_batches, n_min_nonzero, max_rel_stddev);
  }

private:
  bool check(long batch, long n_nonzero, double mean, double stddev) const;
  static void scale_comparison_data_for_mpi(long& batch, long& n_nonzero,
                                            double& stddev);
};

struct MC_batch_generation_data {
  MC_batch_generation_data() {}
  MC_batch_generation_data(long _batch_size, MC_targets t)
      : batch_size {_batch_size},
        targets {t} {};
  MC_result result;
  long batch_size {0};
  long batch {0};
  long n_zero_batches_since_last_write {0};
  long n_trials_since_last_write {0};
  bool did_continue_due_to_zero_batch {false};
  bool event_input_depleted {false};
  MC_targets targets;
  bool done() const;
  void next();
  int estimate_n_batches() const;
};

#endif
