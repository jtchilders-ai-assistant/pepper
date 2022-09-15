#ifndef COLOUR_SUMMER_KERNEL_H
#define COLOUR_SUMMER_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"

CUDA_CALLABLE inline void update_me2_kernel(KERNEL_EVT_DATA_T& evt, int i,
                                            int i1, int i2, double c,
                                            bool cached_summing)
{
  double me2 {0.0};
  if (i1 == i2) {
    me2 += evt.me_real(i, i1) * evt.me_real(i, i1) * c;
    me2 += evt.me_imag(i, i1) * evt.me_imag(i, i1) * c;
  }
  else {
    me2 += 2.0 * evt.me_real(i, i1) * evt.me_real(i, i2) * c;
    me2 += 2.0 * evt.me_imag(i, i1) * evt.me_imag(i, i2) * c;
  }
  if (cached_summing) {
    if (i1 == i2) {
      me2 += evt.alt_me_real(i, i1) * evt.alt_me_real(i, i1) * c;
      me2 += evt.alt_me_imag(i, i1) * evt.alt_me_imag(i, i1) * c;
    }
    else {
      me2 +=
          2.0 * evt.alt_me_real(i, i1) * evt.alt_me_real(i, i2) * c;
      me2 +=
          2.0 * evt.alt_me_imag(i, i1) * evt.alt_me_imag(i, i2) * c;
    }
  }
  evt.me2(i) += me2;
}
DEFINE_CUDA_KERNEL_NARGS_4(update_me2_kernel, int, i1, int, i2, double, c, bool,
                           cached_summing)

#endif
