#include "cuda_utilities.h"

void cuda_set_device(int i)
{
  (void)i;
#if __CUDA_ARCH__ && PEPPER_CUDA_FOUND
  CUDA_CALL(cudaSetDevice(i));
#endif
}
