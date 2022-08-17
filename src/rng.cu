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
}

Rng::~Rng()
{
  CURAND_CALL(curandDestroyGenerator(gen));
}

#endif
