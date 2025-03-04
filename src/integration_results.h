// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "math.h"

/** \brief Process integration results class.
 *
 *  This struct stores and helps process the data on the optimisation and/or
 *  integration of a process.
 */
struct Integration_results {
  MC_result total;
  MC_result iter;
  std::vector<MC_result> partial;
  std::vector<MC_result> partial_abs;
  std::vector<MC_result> partial_iter;
  std::vector<MC_result> partial_iter_abs;
  std::vector<double> partial_mean_abs_weights;
  std::vector<double> partial_max_weights;
  double expected_efficiency {1.0};
  double phasespace_efficiency {1.0};
  void read_optimisation_data(std::istream&, int n);
  void write_optimisation_data(std::ostream&);
  void read_integration_data(std::istream&, int n);
  void write_integration_data(std::ostream&);
  void start_optimisation(int n);
  void stop_optimisation();
  void start_integration(int n);
  void stop_integration();
  void start_iteration(int n);
  void stop_iteration();
  void update_iter_stats(int i, int n_trials, int n_passed);
  void update_iter_weights(double w);
  void update_partial_iter_weights(int i, double w);
  void update_partial_max_weights(int i, double w);

private:
  void update_partial_mean_abs_weights();
};
