#ifndef CUDA_UTILITIES_H
#define CUDA_UTILITIES_H

#if CUDA_FOUND

#define CUDA_PREFER_DEVICE __device__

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

#endif

#endif
