#include "cuda_utilities.h"
#include "sm.h"

__constant__ double D_MASSES[LAST_PTCL + 1];

void push_masses_to_device()
{
  CUDA_CALL(cudaMemcpyToSymbol(D_MASSES, &MASSES[0], sizeof(double) * (LAST_PTCL + 1)));
}
