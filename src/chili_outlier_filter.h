// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_CHILI_OUTLIER_FILTER_H
#define PEPPER_CHILI_OUTLIER_FILTER_H

#include "pepper/config.h"

#include "diagnostics.h"
#include "Kokkos_Core.hpp"
#include <cstddef>

class Event_handle;

namespace detail {
struct Chili_outlier_filter_diagnostic_counters {
  mutable int n_initial_state_nan_energy {0};
  mutable int n_final_state_nan_energy {0};
  mutable int n_initial_state_invariant_mass_violation {0};
  void reset()
  {
    n_initial_state_nan_energy = 0;
    n_final_state_nan_energy = 0;
    n_initial_state_invariant_mass_violation = 0;
  }
};
} // namespace detail

struct Chili_outlier_filter {
  Chili_outlier_filter() = delete;
  Chili_outlier_filter(double _e_cms, Diagnostics);
  ~Chili_outlier_filter();
  void run(Event_handle&) const;
  void reset_diagnostics() const;
private:
  void push_counters_to_device() const;
  void pull_counters_from_device() const;
  double e_cms {0.0};
  bool diagnostic_counters_enabled {false};
  mutable double kernel_duration {0};
  mutable Kokkos::View<detail::Chili_outlier_filter_diagnostic_counters>
      device_counters;
  mutable Kokkos::View<detail::Chili_outlier_filter_diagnostic_counters,
                       Kokkos::HostSpace>
      host_counters;
};

#endif
