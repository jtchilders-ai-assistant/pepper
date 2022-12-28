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
  VERBOSE("Rng loop duration: ", fill_d_duration.count() * 1e-6, " s");
}

#endif

#if CUDA_FOUND

void Rng::fill(Event_data& evt)
{
  fill_d(evt.d->r);
}

#endif
