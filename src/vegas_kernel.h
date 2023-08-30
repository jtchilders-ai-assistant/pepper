#ifndef VEGAS_KERNEL_H
#define VEGAS_KERNEL_H

#include "device_event_data.cuh"
#include "event_data.h"
#include "compiler_warning_macros.h"
#include "kernel_macros.h"

#if CUDA_FOUND
CUDA_CALLABLE
inline void map_random_numbers(KERNEL_EVT_DATA_T& evt, int i, double *p_xi,
                               int m_nd, int m_dim) {
  for (int j=0;j<m_dim;++j) {

    double xx = evt.r(i,j)*(double)m_nd;
    int ia = (int)xx;
    if (ia>=m_nd) ia=m_nd-1;
    if (ia==0) {
      evt.set_r(i,j,xx*p_xi[j*m_nd+0]);
    }
    else {
      double r_new = p_xi[j*m_nd+ia-1];
      r_new += (xx-ia)*(p_xi[j*m_nd+ia]-p_xi[j*m_nd+ia-1]);
      evt.set_r(i,j,r_new);
    }
  }
}

DEFINE_CUDA_KERNEL_NARGS_3(map_random_numbers, double*, p_xi, int, m_nd, int, m_dim)

CUDA_CALLABLE
inline void generate_weight(KERNEL_EVT_DATA_T& evt, int i, double *p_xi,
                            int m_nd, int m_dim, double m_nc) {
  evt.w(i) *= m_nc;
  for (int j=0;j<m_dim;++j) {
    size_t l(0), r(m_nd-1), c((l+r)/2);
    double a(p_xi[j*m_nd+c]);
    while (r-l>1) {
      if (evt.r(i,j)<a) r=c;
      else l=c;
      c=(l+r)/2;
      a=p_xi[j*m_nd+c];
    }
    if (evt.r(i,j)<p_xi[j*m_nd+l]) r=l;
    int k(r);
    if (k==0) evt.w(i)*=p_xi[j*m_nd+k];
    else evt.w(i) *=p_xi[j*m_nd+k]-p_xi[j*m_nd+k-1];
  }
}

DEFINE_CUDA_KERNEL_NARGS_4(generate_weight, double*, p_xi, int, m_nd, int, m_dim,
                           double, m_nc)

#endif
#endif
