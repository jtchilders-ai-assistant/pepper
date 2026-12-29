/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_CHILI_OUTLIER_FILTER_H
#define PEPPER_CHILI_OUTLIER_FILTER_H

#include "pepper/config.h"

#include "diagnostics.h"
#include <cstddef>

#if defined(KOKKOS_ENABLE_SYCL) || defined(SYCL_LANGUAGE_VERSION) || defined(PEPPER_SYCL_ONLY)
#include <sycl/sycl.hpp>
#define PEPPER_HAS_NATIVE_SYCL 1
#else
#define PEPPER_HAS_NATIVE_SYCL 0
#include <Kokkos_Core.hpp>
#endif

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
#if PEPPER_HAS_NATIVE_SYCL
  mutable detail::Chili_outlier_filter_diagnostic_counters* device_counters {nullptr};
  mutable detail::Chili_outlier_filter_diagnostic_counters* host_counters {nullptr};
#else
  mutable Kokkos::View<detail::Chili_outlier_filter_diagnostic_counters>
      device_counters;
  mutable Kokkos::View<detail::Chili_outlier_filter_diagnostic_counters,
                       Kokkos::HostSpace>
      host_counters;
#endif
};

#endif
