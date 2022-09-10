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

__global__ void d_calculate_internal_momenta_sums(D_device_event_data& evt,
                                                  int offset, int from1,
                                                  int from2, int to)
{
  const size_t t {threadIdx.x + blockDim.x * blockIdx.x};
  const size_t i {t + offset};
  calculate_internal_momenta_sums_kernel(evt, i, from1, from2, to);
}

#endif
