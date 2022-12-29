#include "config.h"

#if CUDA_FOUND && !FORCE_HOST_RNG

#include "rng.h"
#include <stdio.h>
#include <stdlib.h>

Rng::Rng()
{
  CURAND_CALL(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
}

void Rng::reset()
{
  CURAND_CALL(curandSetPseudoRandomGeneratorSeed(gen, 1234ULL));
  CURAND_CALL(curandSetGeneratorOffset(gen, 0ULL));
}

Rng::~Rng()
{
  CURAND_CALL(curandDestroyGenerator(gen));
  Timing::register_duration("Random number generation", fill_d_duration);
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
