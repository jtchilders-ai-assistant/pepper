// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2024 Joshua Isaacson
// SPDX-FileCopyrightText: © 2025 Carla Lopez
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "t_channel_integrator.h"

#include "citations.h"
#include "event_handle.h"
#include "flavour_process.h"
#include "phase_space.h"
#include "print.h"
#include "timing.h"
#include "t_channel_kernel.h"
#include "sycl_engine/sycl_t_channel.h"
#include "vegas.h"
#include "utilities.h"

using namespace Pepper;

T_channel::T_channel(const Flavour_process& proc, const Settings& s)
  : Phase_space_generator {s.e_cms},
    n_ptcl {proc.n_ptcl()},
    resonance {NO_PTCL},
    optimiser { create_phase_space_optimiser(s.phase_space, n_random_numbers()) },
    d_data(Kokkos::ViewAllocateWithoutInitializing("cuts_data")),
    h_data(Kokkos::create_mirror_view(d_data)),
    d_etmin(Kokkos::ViewAllocateWithoutInitializing("etmin"),0),
    d_ms(Kokkos::ViewAllocateWithoutInitializing("ms"),0)
{
  Citations::register_citation("Chili", "Bothmann:2023siu");
  h_data() = s.cuts;
  Kokkos::deep_copy(d_data,h_data);
  
  should_optimise = true;
  if (s.phase_space.bias != "None") {
    should_bias_phase_space = true;
    biaser = create_phase_space_manipulator(s.phase_space.bias);
  }


  const auto& smprops = sm_properties::getInstance();

  // fill masses and et's
  for(int i{0}; i<n_ptcl; ++i) {
    const int p = std::abs(proc[i]);
    if(is_colour_charged(p)) {
      const double m = smprops.hmass(p);
      const double et = std::max(m,s.cuts.pT_min);
      etmin.push_back(et);
      ms.push_back(m*m);
    } else {
      // This is probably not correct for ew particles
      etmin.push_back(0);
      ms.push_back(0);
    }
  }

  if (proc.n_lepton_neutrino_pairs() == 1)
    resonance = W;
  else if (proc.n_lepton_antilepton_pairs() == 1)
    resonance = Z;

  Kokkos::resize(d_etmin,etmin.size());
  Kokkos::View<double*,Kokkos::HostSpace> h_etmin(&etmin[0],etmin.size());
  Kokkos::deep_copy(d_etmin,h_etmin);

  Kokkos::resize(d_ms,ms.size());
  Kokkos::View<double*,Kokkos::HostSpace> h_ms(&ms[0],ms.size());
  Kokkos::deep_copy(d_ms,h_ms);
}

void T_channel::fill_p_and_do_first_ps_w_update(Event_handle& evt) const
{
  optimiser->map_random_numbers(evt);
  const auto& _e_cms = e_cms;
  const auto& _d_etmin = d_etmin;
  const auto& _d_ms = d_ms;
  const auto& _d_data = d_data;
  const auto& smprops = sm_properties::getInstance();
  const auto& _resonance = resonance;
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  const int bs = static_cast<int>(evt.h.batch_size);
  const int abs_res = _resonance < 0 ? -static_cast<int>(_resonance)
                                     : static_cast<int>(_resonance);
  const double mass_res = (_resonance != 0) ? smprops.H_MASSES[abs_res] : 0.0;
  const double width_res = (_resonance != 0) ? smprops.H_WIDTHS[abs_res] : 0.0;
  pepper::sycl_engine::t_channel_fill_p_and_do_first_ps_w_update_native(
      d.e.data(), d.e.stride(0), d.e.stride(1),
      d.px.data(), d.px.stride(0), d.px.stride(1),
      d.py.data(), d.py.stride(0), d.py.stride(1),
      d.pz.data(), d.pz.stride(0), d.pz.stride(1),
      d._r.data(), d.ps_w.data(), d.x1.data(), d.x2.data(),
      _d_etmin.data(), _d_ms.data(), h_data().ll_m2_min,
      mass_res, width_res,
      static_cast<int>(_resonance), _e_cms, evt.h.n_ptcl,
      static_cast<std::size_t>(bs));
#else
  RUN_KERNEL(t_channel_fill_p_and_do_first_ps_w_update_kernel, evt, _e_cms,
             _d_etmin, _d_ms, _d_data, _resonance, smprops);
#endif
}

void T_channel::add_training_data(Event_handle& evt)
{
  optimiser->add_training_data(evt);
}

void T_channel::optimise()
{
  optimiser->optimise();
}

void T_channel::do_second_ps_w_update(Event_handle& evt) const
{
  Kokkos::Profiling::pushRegion("T_channel::update_weights");
  optimiser->fill_weights(evt);
  Kokkos::Profiling::popRegion();
}

void T_channel::stop_optimisation()
{
  should_optimise = false;
}

void T_channel::bias_phase_space(Event_handle& evt)
{
  if(should_bias_phase_space)
    biaser->fill_biasing_factor(evt);
}
