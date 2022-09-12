#ifndef RECURSION_KERNEL_H
#define RECURSION_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "helicity.h"
#include "kernel_macros.h"
#include "sm.h"

CUDA_CALLABLE inline void copy_external_momenta_kernel(KERNEL_EVT_DATA_T& evt,
                                                       int i, int from, int to)
{
  if (evt.w(i) == 0.0)
    return;
  evt.internal_e(i, to) = evt.e(i, from);
  evt.internal_px(i, to) = evt.px(i, from);
  evt.internal_py(i, to) = evt.py(i, from);
  evt.internal_pz(i, to) = evt.pz(i, from);
}
DEFINE_CUDA_KERNEL_NARGS_2(copy_external_momenta_kernel, int, from, int, to)

CUDA_CALLABLE inline void
calculate_internal_momenta_sums_kernel(KERNEL_EVT_DATA_T& evt, int i, int from1,
                                       int from2, int to)
{
  if (evt.w(i) == 0.0)
    return;
  evt.internal_e(i, to) =
      evt.internal_e(i, from1) + evt.internal_e(i, from2);
  evt.internal_px(i, to) =
      evt.internal_px(i, from1) + evt.internal_px(i, from2);
  evt.internal_py(i, to) =
      evt.internal_py(i, from1) + evt.internal_py(i, from2);
  evt.internal_pz(i, to) =
      evt.internal_pz(i, from1) + evt.internal_pz(i, from2);
}
DEFINE_CUDA_KERNEL_NARGS_3(calculate_internal_momenta_sums_kernel, int, from1,
                           int, from2, int, to)

CUDA_CALLABLE inline void
copy_external_helicity_states_kernel(KERNEL_EVT_DATA_T& evt, int i,
                                     Ptcl_num ptcl, int from, int to,
                                     Helicity h_for_access)
{
  if (evt.w(i) == 0.0)
    return;
  if (ptcl == GLUON) {
    evt.set_internal_c(i, to, evt.c(i, from, h_for_access));
  }
  else {
    // For efficiency reasons, massless non-zero spinor components are
    // always stored in the first two components (then we do never need to
    // access the other components).
    evt.internal_c0(i, to) = evt.c0(i, from, h_for_access);
    evt.internal_c1(i, to) = evt.c1(i, from, h_for_access);
    if (mass(ptcl) == 0.0) {
      evt.internal_c2(i, to) = 0.0;
      evt.internal_c3(i, to) = 0.0;
    }
    else {
      evt.internal_c2(i, to) = evt.c2(i, from, h_for_access);
      evt.internal_c3(i, to) = evt.c3(i, from, h_for_access);
    }
  }
}
DEFINE_CUDA_KERNEL_NARGS_4(copy_external_helicity_states_kernel, Ptcl_num, ptcl,
                           int, from, int, to, Helicity, h_for_access)

CUDA_CALLABLE
inline void reset_internal_currents_kernel(KERNEL_EVT_DATA_T& evt, int i,
                                           int to)
{
  if (evt.w(i) == 0.0)
    return;
  evt.internal_c0(i, to) = 0.0;
  evt.internal_c1(i, to) = 0.0;
  evt.internal_c2(i, to) = 0.0;
  evt.internal_c3(i, to) = 0.0;
}
DEFINE_CUDA_KERNEL_NARGS_1(reset_internal_currents_kernel, int, to)

// TODO: Adopt the new kernel definition and call pattern using macros to all
// kernels everywhere.

#endif
