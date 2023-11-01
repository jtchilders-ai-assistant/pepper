// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_CUDA_UTILITIES_H
#define PEPPER_CUDA_UTILITIES_H

#include "config.h"
#include <stdio.h>

#ifdef  __CUDA_ARCH__
#define CUDA_CALLABLE __host__ __device__
#else
#define CUDA_CALLABLE
#endif

int n_cuda_devices();
void cuda_set_device(int);

#if CUDA_FOUND

#include <cuda.h>
#include <cuda_runtime_api.h>

inline void cuda_assert(cudaError_t code, const char* file, int line,
                        bool abort = true)
{
  if (code != cudaSuccess) {
    fprintf(stderr, "CUDA ERROR: %s %s %d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

#define CUDA_CALL(ans)                                                         \
  {                                                                            \
    cuda_assert((ans), __FILE__, __LINE__);                                    \
  }

#define CURAND_CALL(x)                                                         \
  do {                                                                         \
    if ((x) != CURAND_STATUS_SUCCESS) {                                        \
      printf("Error at %s:%d\n", __FILE__, __LINE__);                          \
      abort();                                                                 \
    }                                                                          \
  } while (0)

#else

#define CUDA_CALL(x)
#define CURAND_CALL(x)

#endif

#endif
