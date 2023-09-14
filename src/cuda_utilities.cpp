#include "cuda_utilities.h"
#include "mpi.h"

void cuda_set_device(int i)
{
  (void)i;
#if CUDA_FOUND
  
#if MPI_FOUND
  auto local_rank = Mpi::rank();
  int num_devices = 0;
  CUDA_CALL(cudaGetDeviceCount(&num_devices));
  if(Mpi::n_ranks()>1) {
    CUDA_CALL(cudaSetDevice(local_rank % num_devices));
  } else {
    CUDA_CALL(cudaSetDevice(i));
  }
#else 
  CUDA_CALL(cudaSetDevice(i));
#endif

#endif
}
