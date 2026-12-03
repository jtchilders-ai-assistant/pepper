// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2024 Joshua Isaacson
// SPDX-FileCopyrightText: © 2025 Carla Lopez
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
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
#include "eemumu_channel_kernel.h"
#include "eeee_channel_kernel.h"
#include "vegas.h"
#include "utilities.h"

using namespace Pepper;
using namespace Pepper_t_channel;

bool T_channel::detect_same_flavour_diboson(const Flavour_process& proc)
{
  // Four charged leptons at outgoing slots 2..5 (and none beyond), all of the
  // same generation -> e+ e- e+ e-. This is the multi-channel eeee case; the
  // opposite-sign/adjacency validation happens in the constructor body.
  if (proc.n_ptcl() < 6)
    return false;
  for (int i {2}; i < 6; ++i)
    if (!is_charged_lepton(proc[i]))
      return false;
  for (int i {6}; i < proc.n_ptcl(); ++i)
    if (is_charged_lepton(proc[i]))
      return false;
  return std::abs(proc[2]) == std::abs(proc[3]) &&
         std::abs(proc[2]) == std::abs(proc[4]) &&
         std::abs(proc[2]) == std::abs(proc[5]);
}

T_channel::T_channel(const Flavour_process& proc, const Settings& s)
  : Phase_space_generator {s.e_cms},
    n_ptcl {proc.n_ptcl()},
    resonance {NO_PTCL},
    same_flavour_diboson {detect_same_flavour_diboson(proc)},
    optimiser { create_phase_space_optimiser(s.phase_space, n_random_numbers()) },
    d_data(Kokkos::ViewAllocateWithoutInitializing("cuts_data")),
    h_data(Kokkos::create_mirror_view(Kokkos::HostSpace(), d_data)),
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

  // Di-boson (ZZ -> four charged leptons) channel, detected directly here as
  // n_lepton_antilepton_pairs still assumes at most one pair. Distinct-flavour
  // (e+ e- mu+ mu-) uses the single-channel eemumu sampler; same-flavour
  // (e+ e- e+ e-) uses the multi-channel eeee sampler, which additionally
  // enhances the crossed lepton pairing.
  int n_charged_leptons {0};
  for (int i {2}; i < n_ptcl; ++i)
    if (is_charged_lepton(proc[i]))
      ++n_charged_leptons;
  if (n_charged_leptons == 4) {
    // Both samplers pair Z1 -> (2,3), Z2 -> (4,5), so check once that both are
    // opposite-sign same-flavour pairs instead of mis-pairing.
    const auto is_os_sf_pair = [&](int a, int b) {
      return is_charged_lepton(proc[a]) && proc[a] == -proc[b];
    };
    if (!(is_os_sf_pair(2, 3) && is_os_sf_pair(4, 5)))
      throw std::invalid_argument {
          "The di-boson (ZZ -> 4 lepton) phase-space channel requires each Z to "
          "decay to an adjacent opposite-sign same-flavor lepton pair at "
          "outgoing positions (2,3) and (4,5), e.g. `-> e+ e- mu+ mu-` or "
          "`-> e+ e- e+ e-`. Please reorder the final state accordingly."};
    resonance = Z;
    resonance2 = Z;
    // same_flavour_diboson was already set in the initialiser list (via
    // detect_same_flavour_diboson) so that n_random_numbers() is correct at
    // optimiser construction; nothing to do here.
  }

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
  Kokkos::fence(__func__);
  const auto& _e_cms = e_cms;
  const auto& _d_etmin = d_etmin;
  const auto& _d_ms = d_ms;
  const auto& _d_data = d_data;
  const auto& smprops = sm_properties::getInstance();
  const auto& _resonance = resonance;
  const auto& _resonance2 = resonance2;
  if (resonance2 != NO_PTCL) {
    if (same_flavour_diboson) {
      RUN_KERNEL(Pepper_eeee_channel::eeee_fill_p_and_do_first_ps_w_update_kernel,
                 evt, _e_cms, _d_etmin, _d_ms, _d_data, _resonance, _resonance2,
                 smprops);
    } else {
      RUN_KERNEL(Pepper_eemumu_channel::eemumu_fill_p_and_do_first_ps_w_update_kernel,
                 evt, _e_cms, _d_etmin, _d_ms, _d_data, _resonance, _resonance2,
                 smprops);
    }
  } else {
    RUN_KERNEL(t_channel_fill_p_and_do_first_ps_w_update_kernel, evt, _e_cms,
               _d_etmin, _d_ms, _d_data, _resonance, smprops);
  }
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
  Kokkos::fence("T_channel::update_weights");
  Kokkos::Profiling::popRegion();
}

void T_channel::bias_phase_space(Event_handle& evt)
{
  if(should_bias_phase_space)
    biaser->fill_biasing_factor(evt);
}
