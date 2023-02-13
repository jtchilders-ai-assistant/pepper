#ifndef GENERATOR_KERNEL_H
#define GENERATOR_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"

CUDA_CALLABLE inline void unweight_kernel(KERNEL_EVT_DATA_T& evt, int i,
                                          double w_max, double weight_factor)
{
  if (evt.w(i) == 0.0) {
    return;
  }
  double rel_w {evt.w(i) * evt.me2(i) / w_max};
  if (rel_w > 1.0) {
    // TODO: It would be nice to also keep track of the cross section of the
    // overweight events, but right now I am confused about the weight_factor
    // division below and need to check in with Max.
    evt.record_overweight(rel_w);
  }
  if (rel_w > 1.0 || evt.r_unweighting(i) < rel_w) {
    evt.w(i) = std::max(1.0, rel_w) * w_max / evt.me2(i) / weight_factor;
  }
  else {
    evt.w(i) = 0.0;
  }
}
DEFINE_CUDA_KERNEL_NARGS_1(unweight_kernel, double, w_max);

#endif
