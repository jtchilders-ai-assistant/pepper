// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "rng.h"
#include "config.h"

#if CUDA_FOUND && !FORCE_HOST_RNG

#include "mpi.h"
#include <stdio.h>
#include <stdlib.h>

Rng::Rng(int _seed_offset) : seed_offset {_seed_offset}
{
  CURAND_CALL(curandCreateGenerator(&curand_gen, CURAND_RNG_PSEUDO_DEFAULT));
  reset();
}

void Rng::reset()
{
  // first reset the host rng
  gen.seed(5489ULL + seed_offset + Mpi::rank());

  // now reset the device rng
  CURAND_CALL(curandSetPseudoRandomGeneratorSeed(
        curand_gen, 1234ULL + seed_offset + Mpi::rank()));
  CURAND_CALL(curandSetGeneratorOffset(curand_gen, 0ULL));
}

Rng::~Rng()
{
  CURAND_CALL(curandDestroyGenerator(curand_gen));
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Rng}, fill_d_duration);
}

#endif

#if CUDA_FOUND

#include "event_data.h"
#include "device_event_data.cuh"

void Rng::fill(Event_data& evt)
{
  fill_d(evt.d->r);
}

#endif
