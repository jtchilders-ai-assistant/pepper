/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "monte_carlo.h"

#include <vector>

/** \brief Process survey data struct.
 *
 *  This struct stores and helps process the Monte-Carlo survey data (i.e. data
 *  obtained during optimisation and/or integration) of a process.
 */
struct Process_survey_data {
  MC_result result;
  MC_result unbiased_result;
  MC_result iter_result;
  MC_result unbiased_iter_result;
  std::vector<MC_result> partial_results;
  std::vector<MC_result> unbiased_partial_results;
  std::vector<MC_result> partial_abs_results;
  std::vector<MC_result> partial_iter_results;
  std::vector<MC_result> unbiased_partial_iter_results;
  std::vector<MC_result> partial_iter_abs_results;
  std::vector<double> partial_mean_abs_weights;
  std::vector<double> partial_max_weights;
  double expected_efficiency {1.0};
  double phase_space_efficiency {1.0};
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
  void update_iter_weights(double w, double ps_bias = 1.0);
  void update_partial_iter_weights(int i, double w, double ps_bias = 1.0);
  void update_partial_max_weights(int i, double w, double ps_bias = 1.0);
  void update_partial_mean_abs_weights();
  void update_phase_space_efficiency();
};
