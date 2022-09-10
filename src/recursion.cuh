#ifndef RECURSION_CUH
#define RECURSION_CUH

#include "device_event_data.cuh"
#include "event_data.h"
#include "recursion_kernel.h"

__global__ void d_copy_external_momenta(D_device_event_data& evt, int offset,
                                        int from, int to)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};
  const size_t i {t + offset};
  copy_external_momenta_kernel(evt, i, from, to);
}

#endif
