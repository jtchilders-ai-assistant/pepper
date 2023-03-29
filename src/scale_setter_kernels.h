#ifndef SCALE_SETTER_KERNEL_H
#define SCALE_SETTER_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"

CUDA_CALLABLE
inline void fixed_scale_setter_kernel(KERNEL_EVT_DATA_T& evt, int i, double mu2)
{
  evt.mu2(i) = mu2;
}
DEFINE_CUDA_KERNEL_NARGS_1(fixed_scale_setter_kernel, double, mu2)

CUDA_CALLABLE
inline void ht_scale_setter_kernel(KERNEL_EVT_DATA_T& evt, int i)
{
  const int n_ptcl {evt.n_ptcl()};
  if (evt.w(i) == 0.0)
    return;
  double h_t {0.0};
  Vec4 z_mom {0.0, 0.0, 0.0, 0.0};
  for (int p {2}; p < n_ptcl; p++) {
    if (is_lepton(evt.ptcl(p)))
      z_mom += evt.p(i, p);
    else
      h_t += evt.p(i, p).p_perp();
  }
  h_t += z_mom.m_perp();
  evt.mu2(i) = h_t * h_t;
}
DEFINE_CUDA_KERNEL_NARGS_0(fixed_scale_setter_kernel)

#endif
