#ifndef PEPPER_COLOUR_SUMMER_KERNEL_H
#define PEPPER_COLOUR_SUMMER_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"

template<typename event_data>
KOKKOS_INLINE_FUNCTION void update_me2_kernel(const event_data& evt, int i,
                                            int n_perm,
                                            const Kokkos::View<double*>& colour_factors,
                                            bool cached_summing,
                                            double prefactor)
{
  if (evt.w(i) == 0.0)
    return;

  int coulor_counter {0};
  for (int i1 {0}; i1 < n_perm; ++i1) {
    for (int i2 {i1}; i2 < n_perm; ++i2) {
      const double& c {colour_factors[coulor_counter]};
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
      evt.me2(i) += prefactor * me2;
      coulor_counter++;
    }
  }
}
DEFINE_CUDA_KERNEL_NARGS_4(update_me2_kernel, int, n_perm, const Kokkos::View<double*>&, c,
                           bool, cached_summing, double, prefactor)

#endif
