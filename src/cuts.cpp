// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "cuts.h"

#include "pepper/config.h"

#include "cuts_kernel.h"
#include "event_handle.h"
#include "kernel_macros.h"
#include "sycl_engine/sycl_cuts.h"
#include "timing.h"

#if !PEPPER_HAS_NATIVE_SYCL
#include <Kokkos_Core.hpp>
#endif

Cuts::Cuts(const Cuts_settings& data)
    : settings_ {data}
{
}

Cuts::~Cuts()
{
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Phase_space, Task::Cuts},
                    kernel_duration);
}

void Cuts::fill(Event_handle& evt) const
{
  Timer timer;
#if PEPPER_HAS_NATIVE_SYCL
  {
    const auto& d = evt.device;
    const Cuts_settings& s = settings_;
    pepper::sycl_engine::cuts_kernel_native(
        d.w.data(), d.y.data(), d.phi.data(),
        d.e.data(), d.px.data(), d.py.data(), d.pz.data(), d.ptcl.data(),
        d.e.stride(0), d.e.stride(1), d.y.stride(0), d.y.stride(1),
        evt.h.n_ptcl,
        s.pT_min, s.y_max, s.dR_min, s.ll_m2_min, s.ll_m2_max, s.ll_pT_min,
        static_cast<std::size_t>(evt.h.batch_size));
  }
#else
  const Kokkos::View<Cuts_settings> data("cuts_data");
  data() = settings_;
  RUN_KERNEL(cuts_kernel, evt, data);
  // In-order SYCL queue: no host fence needed in the hot loop.
#endif
  kernel_duration += timer.elapsed();
}

int Cuts::fill_and_count(Event_handle& evt) const
{
#if PEPPER_HAS_NATIVE_SYCL
  Timer timer;
  const auto& d = evt.device;
  const Cuts_settings& s = settings_;
  const int n_nonzero = pepper::sycl_engine::cuts_kernel_native_count(
      d.w.data(), d.y.data(), d.phi.data(),
      d.e.data(), d.px.data(), d.py.data(), d.pz.data(), d.ptcl.data(),
      d.e.stride(0), d.e.stride(1), d.y.stride(0), d.y.stride(1),
      evt.h.n_ptcl,
      s.pT_min, s.y_max, s.dR_min, s.ll_m2_min, s.ll_m2_max, s.ll_pT_min,
      static_cast<std::size_t>(evt.h.batch_size));
  kernel_duration += timer.elapsed();
  return n_nonzero;
#else
  fill(evt);
  return evt.n_nonzero();
#endif
}
