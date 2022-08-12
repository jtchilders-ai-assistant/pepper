#if CUDA_ENABLED

#include <cuda.h>
#include <curand.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CALL(x)                                                           \
  do {                                                                         \
    if ((x) != cudaSuccess) {                                                  \
      printf("Error at %s:%d\n", __FILE__, __LINE__);                          \
      return EXIT_FAILURE;                                                     \
    }                                                                          \
  } while (0)

#define CURAND_CALL(x)                                                         \
  do {                                                                         \
    if ((x) != CURAND_STATUS_SUCCESS) {                                        \
      printf("Error at %s:%d\n", __FILE__, __LINE__);                          \
      return EXIT_FAILURE;                                                     \
    }                                                                          \
  } while (0)

void fill_random_numbers(Event_data& evt)
{
  const size_t n = evt.r().size();
  size_t i;
  curandGenerator_t gen;
  double *devData, *hostData = &evt.r();

  /* Allocate n floats on device */
  CUDA_CALL(cudaMalloc((void**)&devData, n * sizeof(double)));

  /* Create pseudo-random number generator */
  CURAND_CALL(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));

  /* Set seed */
  CURAND_CALL(curandSetPseudoRandomGeneratorSeed(gen, 1234ULL));

  /* Generate n doubles on device */
  CURAND_CALL(curandGenerateUniformDouble(gen, devData, n));

  /* Copy device memory to host */
  // TODO: Remove this when the next kernel in the pipeline is implemented for
  // on-device execution, directly write to device data within evt then.
  CUDA_CALL(
      cudaMemcpy(hostData, devData, n * sizeof(float), cudaMemcpyDeviceToHost));

  /* Show result */
  // TODO: Remove this as soon as we are done debugging this kernel.
  for (i = 0; i < n; i++) {
    printf("%1.4f ", hostData[i]);
  }
  printf("\n");

  /* Cleanup */
  CURAND_CALL(curandDestroyGenerator(gen));
  CUDA_CALL(cudaFree(devData));
}

#endif
