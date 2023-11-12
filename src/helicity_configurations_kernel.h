// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_HELICITY_CONFIGURATIONS_KERNEL_H
#define PEPPER_HELICITY_CONFIGURATIONS_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "external_state_builders.h"
#include "helicity.h"
#include "kernel_macros.h"
#include "rng.h"
#include "sm.h"
#include "weyl.h"

#include <cassert>

CUDA_CALLABLE inline void
set_random_helicities_kernel(KERNEL_EVT_DATA_T& evt, int b)
{
  int active_hel_conf_idx = -1;
  double sum = 0;
  for (int i {0}; i < evt.n_active_helicities(); ++i) {
    sum += evt.helicity_selection_weight(i);
    if(evt.r_hel(b) < sum){
      active_hel_conf_idx = i;
      break;
    }
  }
  assert(active_hel_conf_idx >= 0);

  evt.set_hel_conf_idx(b, evt.active_hel(active_hel_conf_idx));
  evt.set_active_hel_conf_idx(b, active_hel_conf_idx);
}
DEFINE_CUDA_KERNEL_NARGS_0(set_random_helicities_kernel);

CUDA_CALLABLE inline void
construct_external_state_kernel(KERNEL_EVT_DATA_T& evt, int i, int p,
                                Ptcl_num ptcl, Helicity storage_helicity)
{

  Helicity physics_helicity {storage_helicity};
  if (storage_helicity == Helicity::unset) {
    // Resolve randomly sampled helicity for the current helicity block
    const int block {i / HELICITY_BLOCK_SIZE};
    physics_helicity = evt.helicity(block, p);
  }
  if (ptcl == GLUON) {
    const CVec4 j {
        build_massless_polarisation_vector(evt.p(i, p), physics_helicity)};
    evt.set_c(i, p, j, storage_helicity);
  }
  else {
    if (mass(ptcl) > 0.0) {
      const CVec4 s {build_massive_spinor(evt.p(i, p), physics_helicity, ptcl)};
      evt.set_c(i, p, s, storage_helicity);
    }
    else {
      const Weyl s {build_massless_spinor(evt.p(i, p), physics_helicity, ptcl)};
      evt.c0(i, p, storage_helicity) = s[0];
      evt.c1(i, p, storage_helicity) = s[1];
    }
  }
}
DEFINE_CUDA_KERNEL_NARGS_3(construct_external_state_kernel,
                           int, p,
                           Ptcl_num, ptcl,
                           Helicity, helicity);

#endif
