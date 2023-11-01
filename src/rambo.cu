// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "device_event_data.cuh"
#include "event_data.h"
#include "rambo.h"

#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
PEPPER_SUPPRESS_COMMON_WARNINGS_POP

void Rambo::fill_fixed_momenta(Event_data& evt) const
{
  // Copy fixed momenta into device memory
  for (size_t p {0}; p < fixed_momenta.size(); ++p) {
    thrust::fill(evt.d->e.begin() + p * evt.batch_size(),
                 evt.d->e.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][0]);
    thrust::fill(evt.d->px.begin() + p * evt.batch_size(),
                 evt.d->px.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][1]);
    thrust::fill(evt.d->py.begin() + p * evt.batch_size(),
                 evt.d->py.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][2]);
    thrust::fill(evt.d->pz.begin() + p * evt.batch_size(),
                 evt.d->pz.begin() + (p + 1) * evt.batch_size(),
                 fixed_momenta[p][3]);
  }
  evt.push_weights_to_device();
}
