#ifndef PEPPER_CUDA_UTILITIES_H
#define PEPPER_CUDA_UTILITIES_H

#include "config.h"

#if __CUDA_ARCH__ && PEPPER_CUDA_FOUND
#define CUDA_CALLABLE __host__ __device__
#else
#define CUDA_CALLABLE
#include "Kokkos_Complex.hpp"
namespace Kokkos{
  KOKKOS_INLINE_FUNCTION void swap(Kokkos::complex<double>& a, Kokkos::complex<double>& b){
    Kokkos::complex<double> tmp = a;
    a = b;
    b = tmp;
  }
  KOKKOS_INLINE_FUNCTION void swap(int& a, int& b){
    int tmp = a;
    a = b;
    b = tmp;
  }
}

#endif

void cuda_set_device(int);

#if PEPPER_CUDA_FOUND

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

#else

#define CUDA_CALL(x)
#define CURAND_CALL(x)

#endif

#endif
