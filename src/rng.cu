#include "config.h"

#if CUDA_FOUND && !FORCE_HOST_RNG

#include "rng.h"
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CALL(x)                                                           \
  do {                                                                         \
    if ((x) != cudaSuccess) {                                                  \
      printf("Error at %s:%d\n", __FILE__, __LINE__);                          \
      abort();                                                                 \
    }                                                                          \
  } while (0)

#define CURAND_CALL(x)                                                         \
  do {                                                                         \
    if ((x) != CURAND_STATUS_SUCCESS) {                                        \
      printf("Error at %s:%d\n", __FILE__, __LINE__);                          \
      abort();                                                                 \
    }                                                                          \
  } while (0)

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

void Rng::fill_d(std::vector<double>& v)
{
  const size_t n = v.size();
  double *devData, *hostData = &v[0];

  /* Allocate n doubles on device */
  CUDA_CALL(cudaMalloc((void**)&devData, n * sizeof(double)));

  /* Generate n doubles on device */
  CURAND_CALL(curandGenerateUniformDouble(gen, devData, n));

  /* Copy device memory to host */
  // TODO: Remove this when the next kernel in the pipeline is implemented for
  // on-device execution, directly write to device data within evt then.
  CUDA_CALL(
      cudaMemcpy(hostData, devData, n * sizeof(double), cudaMemcpyDeviceToHost));

  /* Cleanup */
  CUDA_CALL(cudaFree(devData));
}

#endif
