// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023-2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "diagnostics.h"
#include "histogram.h"
#include <vector>

class Process;

class Process_integrator {
public:
  Process_integrator(Process&, Diagnostics);
  void start();
  void stop();
  void add_weight(double w, double ps_bias);

  // Users can call this to decide if the integration should be stopped.
  // Non-saturation means that not all the processes have been sampled.
  bool has_saturated() const;

private:
  std::vector<Weight_histogram> weight_histograms;
  Process& proc;
  bool should_print_weight_histograms;
};
