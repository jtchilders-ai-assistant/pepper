// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "rng.h"
#include "event_data.h"
#include "mpi.h"

CUDA_CALLABLE int ri(double r, int min, int max)
{
  const double diff {static_cast<double>(max - min)};
  return (int)((diff + 1.0) * r) + min;
}

#if !CUDA_FOUND

void Rng::fill(Event_data& evt)
{
  fill_d(evt.h.r);
}

#endif

#if !CUDA_FOUND || FORCE_HOST_RNG

Rng::Rng(int _seed_offset) : seed_offset {_seed_offset} { reset(); }

Rng::~Rng()
{
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Rng}, fill_d_duration);
}

// It should be sufficient to use subsequent seeds, cf.
// http://dx.doi.org/10.5194/ars-12-75-2014
void Rng::reset() { gen.seed(5489ULL + seed_offset + Mpi::rank()); }

#endif

double Rng::d() { return dis(gen); }
