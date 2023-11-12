// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "recursion.h"
#include "cvec4.h"
#include "event_data.h"
#include "helicity.h"
#include "helicity_configurations.h"
#include "permutations.h"
#include "print.h"
#include "recursion_kernel.h"
#include "timing.h"
#include "vec4.h"

BG_recursion::BG_recursion(int n_ptcl, const SM_parameters& sm)
    : h {n_ptcl, sm.ew.g_right() / sm.ew.g(), sm.ew.g_left_1() / sm.ew.g(),
         sm.ew.g_left_2() / sm.ew.g()},
      active_neutral_gauge_boson {sm.ew.z_enabled ? PHOTON_AND_Z : PHOTON}
{
#if CUDA_FOUND
  CUDA_CALL(cudaMalloc((void**)&d, sizeof(detail::BG_recursion_data)));
  CUDA_CALL(cudaMemcpy(d, &h, sizeof(detail::BG_recursion_data),
                       cudaMemcpyHostToDevice));
#else
  d = &h;
#endif
}

BG_recursion::~BG_recursion()
{
  CUDA_CALL(cudaFree(d));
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

void BG_recursion::prepare(Event_data& evt,
                           const Helicity_configurations& hel_conf,
                           const Permutations& perm, int perm_idx) const
{
  Timer timer;
  const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                      Helicity_treatment::summed};
  RUN_KERNEL(prepare_momenta_kernel, evt, perm_idx, *perm.h_or_d(), *d);
  CUDA_CALL(cudaDeviceSynchronize());
  prepare_momenta_duration += timer.elapsed();

  timer.reset();
  RUN_KERNEL(prepare_currents_kernel, evt, perm_idx,
             should_resolve_helicity, *perm.h_or_d(), *d);
  CUDA_CALL(cudaDeviceSynchronize());
  prepare_currents_duration += timer.elapsed();
}

void BG_recursion::reset_internal_currents(Event_data& evt)
{
  Timer currents_timer;
  RUN_KERNEL(reset_internal_currents_kernel, evt, *d);
  reset_internal_currents_duration += currents_timer.elapsed();

  Timer ptcl_timer;
  RUN_HELICITY_BLOCK_KERNEL(reset_internal_particles_kernel, evt, *d);
  reset_internal_particle_information_duration += ptcl_timer.elapsed();

  CUDA_CALL(cudaDeviceSynchronize());

  // After resetting everything to zero, there will be nothing left to re-use.
  min_row = 0;
  min_column = 0;
}

void BG_recursion::perform(Event_data& evt) const
{
  Timer timer;

  RUN_KERNEL(perform_kernel, evt, *d, min_row, min_column,
             active_neutral_gauge_boson);
  CUDA_CALL(cudaDeviceSynchronize());

  perform_duration += timer.elapsed();
}

void BG_recursion::reset_matrix_elements(
    Event_data& evt, const Helicity_configurations& hel_conf,
    int qcd_perm_idx) const
{
  Timer timer;

  if (hel_conf.settings().cached_summing()) {
    evt.reset_alt_me(qcd_perm_idx);
  }
  evt.reset_me(qcd_perm_idx);

  reset_me_duration += timer.elapsed();
}

void BG_recursion::update_matrix_elements(
    Event_data& evt, const Helicity_configurations& hel_conf,
    const Permutations& perm, int qcd_perm_idx) const
{
  Timer timer;

  const int final_idx {perm.get_final()};
  const Ptcl_num pb {evt.ptcl(final_idx)};
  const double perm_sign {perm.sign(qcd_perm_idx)};

  if (hel_conf.settings().cached_summing()) {
    RUN_KERNEL(update_matrix_element_with_cached_summing_kernel, evt,
               qcd_perm_idx, perm_sign, final_idx, pb, *d);
  }
  else {
    const bool should_resolve_helicity {hel_conf.settings().treatment ==
                                        Helicity_treatment::summed};
    RUN_KERNEL(update_matrix_element_kernel, evt, qcd_perm_idx, perm_sign,
               final_idx, pb, should_resolve_helicity, *d);
  }

  CUDA_CALL(cudaDeviceSynchronize());
  update_me_duration += timer.elapsed();
}
