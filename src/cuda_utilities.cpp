#include "cuda_utilities.h"

void cuda_set_device(int i)
{
  (void)i;
  CUDA_CALL(cudaSetDevice(1));
}
