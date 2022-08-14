#include "config.h"

#if CUDA_FOUND

#include "event_data.h"
#include <cuda.h>
#include <curand.h>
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

curandGenerator_t gen;

void init_random_seed()
{
  /* Create pseudo-random number generator */
  // TODO: Destroy the generator:
  //   CURAND_CALL(curandDestroyGenerator(gen));
  // TODO: The RNG should be created independent of the init_random_seed call.
  CURAND_CALL(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));

  /* Set seed */
  CURAND_CALL(curandSetPseudoRandomGeneratorSeed(gen, 1234ULL));
}

void fill_random_numbers(Event_data& evt)
{
  const size_t n = evt.r().size();
  double *devData, *hostData = &evt.r()[0];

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
