#include "cuda_utilities.h"

void cuda_set_device(int i)
{
  (void)i;
#if CUDA_FOUND
  CUDA_CALL(cudaSetDevice(i));
#endif
}
