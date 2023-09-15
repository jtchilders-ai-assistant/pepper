#include "cuda_utilities.h"
#include "mpi.h"

int n_cuda_devices()
{
  int n {0};
#if CUDA_FOUND
  CUDA_CALL(cudaGetDeviceCount(&n));
#endif
  return n;
}

void cuda_set_device(int i)
{
#if CUDA_FOUND
  
#if MPI_FOUND
  const int n_devices {n_cuda_devices()};
  if (Mpi::n_ranks() > 1 && n_devices > 1) {
    CUDA_CALL(cudaSetDevice(Mpi::rank() % n_devices));
  }
  else {
    CUDA_CALL(cudaSetDevice(i));
  }
#else 
  CUDA_CALL(cudaSetDevice(i));
#endif

#else
  (void)i;
#endif
}
