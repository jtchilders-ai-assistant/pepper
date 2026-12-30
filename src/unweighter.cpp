// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "unweighter.h"
#include "event_handle.h"
#include "unweight_kernel.h"
#include "sycl_engine/sycl_unweighter.h"

void Unweighter::unweight(Event_handle& evt) const
{
  if (w_max <= 0.0)
    return;
  const auto& _w_max = w_max;
#if PEPPER_HAS_NATIVE_SYCL
  {
    auto& dev = evt.device;
    const std::size_t n_psrn {static_cast<std::size_t>(
        dev.n_phase_space_random_numbers)};
    const std::size_t batch_size {static_cast<std::size_t>(evt.h.batch_size)};
    pepper::sycl_engine::unweight(
        dev.w.data(), dev.ps_bias.data(),
        dev._r.data() + n_psrn * batch_size, _w_max,
        dev.n_overweight.data(), dev.max_overweight.data(), batch_size);
    return;
  }
#else
  RUN_KERNEL(unweight_kernel, evt, _w_max);
#endif
}
