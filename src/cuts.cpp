// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "cuts.h"

#include "pepper/config.h"

#include "cuts_kernel.h"
#include "event_handle.h"
#include "kernel_macros.h"
#include "timing.h"

Cuts::Cuts(const Cuts_settings& data)
    : d_data {Kokkos::ViewAllocateWithoutInitializing("cuts_data")},
      h_data {Kokkos::create_mirror_view(Kokkos::HostSpace(), d_data)}
{
  h_data() = data;
  Kokkos::deep_copy(d_data, h_data);
  VERBOSE("Invariant-mass cut for lepton pairs: ", data.ll_m2_min, " ≤ m^2 ≤ ",
          data.ll_m2_max);
  VERBOSE("Transverse-momentum cut for lepton pairs: p_T ≥ ", data.ll_pT_min);
  VERBOSE("Transverse-momentum cut for quarks/gluons: p_T ≥ ", data.pT_min);
  VERBOSE("Rapidity cut for quarks/gluons: |y| ≤ ", data.y_max);
  VERBOSE("Distance cut for quarks/gluons: ΔR ≥ ", data.dR_min);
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
  const auto& data = d_data;
  RUN_KERNEL(cuts_kernel, evt, data);
  Kokkos::fence(__func__);
  kernel_duration += timer.elapsed();
}
