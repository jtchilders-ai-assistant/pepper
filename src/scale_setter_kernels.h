#ifndef SCALE_SETTER_KERNEL_H
#define SCALE_SETTER_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"

template<typename event_data>
KOKKOS_INLINE_FUNCTION void fixed_scale_setter_kernel(const event_data& evt, int i, double mu2)
{
  evt.mu2(i) = mu2;
}
DEFINE_CUDA_KERNEL_NARGS_1(fixed_scale_setter_kernel, double, mu2)

template<typename event_data>
KOKKOS_INLINE_FUNCTION void htp2_scale_setter_kernel(const event_data& evt, int i)
{
  const int n_ptcl {evt.n_ptcl};
  if (evt.w(i) == 0.0)
    return;
  double h_tp {0.0};
  Vec4 z_mom {0.0, 0.0, 0.0, 0.0};
  for (int p {2}; p < n_ptcl; p++) {
    if (is_lepton(evt.ptcl(p)))
      z_mom += evt.p(i, p);
    else
      h_tp += evt.p(i, p).p_perp();
  }
  h_tp += z_mom.m_perp();
  evt.mu2(i) = h_tp * h_tp;
}
DEFINE_CUDA_KERNEL_NARGS_0(htp2_scale_setter_kernel)

#endif
