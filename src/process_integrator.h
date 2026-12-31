/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "diagnostics.h"
#include "histogram.h"
#include <vector>

class Process;

class Process_integrator {
public:
  Process_integrator(Process&, Diagnostics);
  void start();
  void stop();
  void start_iteration();
  void stop_iteration();
  void add_weight(double w, double ps_bias);

  // Users can call this to decide if the integration should be stopped.
  // Non-saturation means that not all the processes have been sampled.
  bool has_saturated() const;

private:
  std::vector<Weight_histogram> weight_histograms, iter_weight_histograms;
  Process& proc;
  bool should_print_weight_histograms;
};
