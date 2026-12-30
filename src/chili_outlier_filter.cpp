// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "chili_outlier_filter.h"
#include "chili_outlier_filter_kernel.h"

#include "event_handle.h"
#include "kernel_macros.h"
#include "run_statistics.h"
#include "sycl_engine/sycl_chili_filter.h"
#include "timing.h"

Chili_outlier_filter::Chili_outlier_filter(double _e_cms,
                                           Diagnostics diagnostics)
    : e_cms {_e_cms},
      diagnostic_counters_enabled {diagnostics & Diagnostic::phase_space},
      device_counters(Kokkos::ViewAllocateWithoutInitializing(
          "d_chili_outlier_filter_diagnostic_counters")),
      host_counters(Kokkos::create_mirror_view(device_counters))
{
  if (diagnostic_counters_enabled)
    push_counters_to_device();
}

Chili_outlier_filter::~Chili_outlier_filter()
{
  using namespace Timing;
  register_duration(
      {Task::Event_generation, Task::Phase_space, Task::Chili_outlier_filter},
      kernel_duration);
  if (diagnostic_counters_enabled) {
    pull_counters_from_device();
    if (host_counters().n_final_state_nan_energy > 0) {
      Run_statistics::register_occurences(
          "Energy is nan in Chili final state",
          host_counters().n_final_state_nan_energy);
    }
    if (host_counters().n_initial_state_nan_energy > 0) {
      Run_statistics::register_occurences(
          "Energy is nan in Chili initial state",
          host_counters().n_initial_state_nan_energy);
    }
    if (host_counters().n_initial_state_invariant_mass_violation > 0) {
      Run_statistics::register_occurences(
          "Invariant mass too large in Chili initial state",
          host_counters().n_initial_state_invariant_mass_violation);
    }
  }
}

void Chili_outlier_filter::run(Event_handle& evt) const
{
  Timer timer;
  const auto& _e_cms = e_cms;
  const auto& _diagnostics_enabled = diagnostic_counters_enabled;
  const auto& data = device_counters;
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  static_assert(sizeof(detail::Chili_outlier_filter_diagnostic_counters) ==
                sizeof(pepper::sycl_engine::Chili_outlier_filter_counters),
                "counter layout mismatch");
  pepper::sycl_engine::chili_outlier_filter(
      d.e.data(), d.e.stride(0), d.e.stride(1),
      d.px.data(), d.px.stride(0), d.px.stride(1),
      d.py.data(), d.py.stride(0), d.py.stride(1),
      d.pz.data(), d.pz.stride(0), d.pz.stride(1),
      d.w.data(), d.ps_w.data(),
      evt.h.n_ptcl, _e_cms, _diagnostics_enabled,
      reinterpret_cast<pepper::sycl_engine::Chili_outlier_filter_counters*>(
          data.data()),
      static_cast<std::size_t>(evt.h.batch_size));
  pepper::sycl_engine::fence();  // no-op on in-order queue; host sync otherwise
#else
  RUN_KERNEL(chili_outlier_filter_kernel, evt, _e_cms, _diagnostics_enabled, data);
  Kokkos::fence(__func__);
#endif
  kernel_duration += timer.elapsed();
}

void Chili_outlier_filter::reset_diagnostics() const
{
  kernel_duration = 0.0;
  if (diagnostic_counters_enabled) {
    host_counters().reset();
    push_counters_to_device();
  }
}

void Chili_outlier_filter::push_counters_to_device() const
{
  Kokkos::deep_copy(device_counters, host_counters);
}
void Chili_outlier_filter::pull_counters_from_device() const
{
  Kokkos::deep_copy(host_counters, device_counters);
}
