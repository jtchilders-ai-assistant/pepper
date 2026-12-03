// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
// SPDX-FileContributor: Stefan Höche
// SPDX-FileContributor: Walter Giele
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "recursion.h"
#include "cvec4.h"
#include "event_handle.h"
#include "helicity.h"
#include "helicity_configurations.h"
#include "permutations.h"
#include "print.h"
#include "recursion_kernel.h"
#include "sm.h"
#include "timing.h"
#include "vec4.h"
#include "Kokkos_Core.hpp"

#ifdef PEPPER_SIMD_ENABLED
#include "simd_event_data.h"
#include <type_traits>
#endif

using Pepper::Helicity_treatment;

namespace {
// Select the neutral gauge boson (or combined pseudo-particle) that combines
// lepton-antilepton pairs, based on which neutral bosons are active:
//   Z and photon -> PHOTON_AND_Z (coherently summed gamma/Z, uses per-current
//                                 auxiliary photon storage)
//   Z only       -> Z
//   photon only  -> PHOTON
// The per-current auxiliary photon storage (see event_data) makes the combined
// mode work for any number of simultaneous lepton pairs (di-boson and beyond),
// so no special-casing on the pair count is needed.
Ptcl_num select_neutral_gauge_boson()
{
  const auto& smprops = sm_properties::getInstance();
  const bool z_active {smprops.hactive_particle(Z)};
  const bool photon_active {smprops.hactive_particle(PHOTON)};
  if (z_active && photon_active)
    return PHOTON_AND_Z;
  return z_active ? Z : PHOTON;
}
} // namespace

BG_recursion::BG_recursion()
    : active_neutral_gauge_boson {select_neutral_gauge_boson()}
{
}

void BG_recursion::configure_neutral_gauge_boson([[maybe_unused]] int n_lepton_pairs)
{
  active_neutral_gauge_boson = select_neutral_gauge_boson();
}

BG_recursion::~BG_recursion()
{
  using namespace Timing;
  register_duration(
      {Task::Event_generation, Task::Recursion, Task::Momenta_preparation},
      prepare_momenta_duration);
  register_duration(
      {Task::Event_generation, Task::Recursion, Task::Currents_preparation},
      prepare_currents_duration);
  register_duration(
      {Task::Event_generation, Task::Recursion, Task::Internal_currents_reset},
      reset_internal_currents_duration);
  register_duration({Task::Event_generation, Task::Recursion,
                     Task::Internal_particle_information_reset},
                    reset_internal_particle_information_duration);
  register_duration(
      {Task::Event_generation, Task::Recursion, Task::Calculate_currents},
      perform_duration);
  register_duration({Task::Event_generation, Task::Recursion, Task::ME_reset},
                    reset_me_duration);
  register_duration({Task::Event_generation, Task::Recursion, Task::ME_update},
                    update_me_duration);
}

void BG_recursion::prepare(Event_handle& evt,
                           const Helicity_configurations& hel_conf,
                           const Permutations& perm, const int& perm_idx) const
{
  Kokkos::Profiling::pushRegion("BG_recursion::prepare");
  Timer timer;
  const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                      Helicity_treatment::summed};

  // Recompute this permutation's auxiliary-photon slot row and upload it;
  // scan and copy are negligible next to the kernel launches of a pass.
  if (perm.n_aux() > 0) {
    perm.fill_aux_slot_row(perm_idx, aux_slot_row);
    const Kokkos::View<const int*, Kokkos::HostSpace> row_view(
        aux_slot_row.data(), aux_slot_row.size());
    Kokkos::deep_copy(evt.device.aux_slot_map, row_view);
  }

  const auto& _perm = perm.h_or_d();
  const auto& perm_size = perm.perm_size();
  RUN_KERNEL_SIMD(prepare_momenta_kernel, evt, perm_idx, _perm, perm_size);
  Kokkos::fence("BG_recursion::prepare:prepare_momenta_kernel::fence");
  prepare_momenta_duration += timer.elapsed();

  timer.reset();
  const auto& smprops = sm_properties::getInstance();
  RUN_KERNEL_SIMD(prepare_currents_kernel, evt, perm_idx,
                  should_resolve_helicity, _perm, perm_size, smprops);
  Kokkos::fence("BG_recursion::prepare:prepare_currents_kernel::fence");
  prepare_currents_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
}

void BG_recursion::reset_internal_currents(Event_handle& evt)
{
  Kokkos::Profiling::pushRegion("BG_recursion::reset_internal_currents");
  Timer currents_timer;
  RUN_KERNEL_SIMD(reset_internal_currents_kernel, evt);
  Kokkos::fence("BG_recursion::reset_internal_currents:currents::fence");
  reset_internal_currents_duration += currents_timer.elapsed();

  Timer ptcl_timer;
  RUN_HELICITY_BLOCK_KERNEL(reset_internal_particles_kernel, evt);
  Kokkos::fence("BG_recursion::reset_internal_currents:particles::fence");
  reset_internal_particle_information_duration += ptcl_timer.elapsed();

  // After resetting everything to zero, there will be nothing left to re-use.
  min_row = 0;
  min_column = 0;
  Kokkos::Profiling::popRegion();
}

void BG_recursion::perform(Event_handle& evt) const
{
  Timer timer;
  const auto& smprops = sm_properties::getInstance();
  const auto& _min_row = min_row;
  const auto& _min_column = min_column;
  const auto& _active_neutral_gauge_boson = active_neutral_gauge_boson;
  RUN_KERNEL_SIMD(perform_kernel, evt, _min_row, _min_column,
                  _active_neutral_gauge_boson, smprops);
  Kokkos::fence(__func__);

  perform_duration += timer.elapsed();
}

void BG_recursion::reset_matrix_elements(
    Event_handle& evt, const Helicity_configurations& hel_conf,
    int qcd_perm_idx) const
{
  Kokkos::Profiling::pushRegion(__func__);
  Timer timer;

  if (hel_conf.settings().cached_summing()) {
    evt.reset_alt_me(qcd_perm_idx);
  }
  evt.reset_me(qcd_perm_idx);

  reset_me_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
}

void BG_recursion::update_matrix_elements(
    Event_handle& evt, const Helicity_configurations& hel_conf,
    const Permutations& perm, int perm_idx, int qcd_perm_idx) const
{
  Kokkos::Profiling::pushRegion("BG_recursion::update_matrix_elements");
  Timer timer;

  const int final_idx {perm.get_final(perm_idx)};
  const Ptcl_num pb {evt.h.ptcl(final_idx)};
  // signs are stored per full permutation (they include the identical-lepton
  // antisymmetrisation sign, which varies between QED insertions of one QCD
  // permutation), so index by the full permutation index, not the QCD one.
  const double perm_sign {perm.sign(perm_idx)};
  const auto& smprops = sm_properties::getInstance();
  if (hel_conf.settings().cached_summing()) {
    RUN_KERNEL_SIMD(update_matrix_element_with_cached_summing_kernel, evt,
                    qcd_perm_idx, perm_sign, final_idx, pb, smprops);
  }
  else {
    const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                        Helicity_treatment::summed};
    RUN_KERNEL_SIMD(update_matrix_element_kernel, evt, qcd_perm_idx, perm_sign,
                    final_idx, pb, should_resolve_helicity, smprops);
  }

  Kokkos::fence("BG_recursion::update_matrix_elements::fence");
  update_me_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
}
