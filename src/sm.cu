#include "cuda_utilities.h"
#include "sm.h"

__constant__ double D_MASSES[LAST_PTCL + 1];
__constant__ double D_WIDTHS[LAST_PTCL + 1];
__constant__ double D_CHARGES[LAST_PTCL + 1];

void push_particle_properties_to_device()
{
  CUDA_CALL(cudaMemcpyToSymbol(D_MASSES, &MASSES[0], sizeof(double) * (LAST_PTCL + 1)));
  CUDA_CALL(cudaMemcpyToSymbol(D_WIDTHS, &WIDTHS[0], sizeof(double) * (LAST_PTCL + 1)));
  CUDA_CALL(cudaMemcpyToSymbol(D_CHARGES, &CHARGES[0], sizeof(double) * (LAST_PTCL + 1)));
}
