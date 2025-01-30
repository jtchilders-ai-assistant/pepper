// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "chili_outlier_filter.h"
#include "chili_outlier_filter_kernel.h"

#include "event_handle.h"
#include "kernel_macros.h"
#include "run_statistics.h"
#include "timing.h"

Chili_outlier_filter::Chili_outlier_filter(double _e_cms)
    : e_cms {_e_cms},
      d(Kokkos::ViewAllocateWithoutInitializing("d_chili_outlier_filter_data")),
      h(Kokkos::create_mirror_view(d))
{
  push_to_device();
}

Chili_outlier_filter::~Chili_outlier_filter()
{
  pull_from_device();
  using namespace Timing;
  register_duration(
      {Task::Event_generation, Task::Phase_space, Task::Chili_outlier_filter},
      kernel_duration);
  if (h().n_final_state_nan_energy > 0) {
    Run_statistics::register_occurences("Energy is nan in Chili final state",
                                        h().n_final_state_nan_energy);
  }
  if (h().n_initial_state_nan_energy > 0) {
    Run_statistics::register_occurences("Energy is nan in Chili initial state",
                                        h().n_initial_state_nan_energy);
  }
  if (h().n_initial_state_invariant_mass_violation > 0) {
    Run_statistics::register_occurences(
        "Invariant mass too large in Chili initial state",
        h().n_initial_state_invariant_mass_violation);
  }
}

void Chili_outlier_filter::run(Event_handle& evt) const
{
  Timer timer;
  const auto& _e_cms = e_cms;
  const auto& data = d;
  RUN_KERNEL(chili_outlier_filter_kernel, evt, _e_cms, data);
  Kokkos::fence(__func__);
  kernel_duration += timer.elapsed();
}

void Chili_outlier_filter::reset_diagnostics() const
{
  kernel_duration = 0.0;
  h().reset();
  push_to_device();
}

void Chili_outlier_filter::push_to_device() const { Kokkos::deep_copy(d, h); }
void Chili_outlier_filter::pull_from_device() const { Kokkos::deep_copy(h, d); }
