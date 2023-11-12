// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_HELICITY_CONFIGURATIONS_KERNEL_H
#define PEPPER_HELICITY_CONFIGURATIONS_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"

CUDA_CALLABLE inline void
update_helicity_weights_kernel(KERNEL_EVT_DATA_T& evt, int i)
{
  if (evt.w(i) == 0.0)
    return;
  const int block {i / HELICITY_BLOCK_SIZE};
  const int hel {evt.active_hel_conf_idx(block)};
  const double sel_wgt {evt.helicity_selection_weight(hel)};
  evt.w(i) *= 1.0 / (sel_wgt * evt.n_active_helicities());
}
DEFINE_CUDA_KERNEL_NARGS_0(update_helicity_weights_kernel);

#endif
