// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PHASE_SPACE_MANIPULATOR_KERNEL_H
#define PHASE_SPACE_MANIPULATOR_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"

CUDA_CALLABLE
inline void zpt_phase_space_bias(KERNEL_EVT_DATA_T& evt, int i)
{
  const double px = evt.px(i,2) + evt.px(i,3);
  const double py = evt.py(i,2) + evt.py(i,3);
  const double zpt = px*px + py*py;
  // following the biasing in:
  // https://inspirehep.net/literature/2146367, Listing 1
  evt.ps_bias(i) = zpt / 40;
  //evt.ps_bias(i) = 1.0;
}
DEFINE_CUDA_KERNEL_NARGS_0(zpt_phase_space_bias)



#endif
