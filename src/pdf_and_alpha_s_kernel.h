#ifndef PDF_AND_ALPHA_S_KERNEL_H
#define PDF_AND_ALPHA_S_KERNEL_H

#include "device_event_data.cuh"
#include "event_data.h"
#include "compiler_warning_macros.h"
#include "kernel_macros.h"

CUDA_CALLABLE
inline void fill_pdf_data_kernel(KERNEL_EVT_DATA_T& evt, int i,
                                 double *x1, double *x2, double *scale) {
  x1[i] = evt.x1(i);
  x2[i] = evt.x2(i);
  scale[i] = evt.mu2(i);
}
DEFINE_CUDA_KERNEL_NARGS_3(fill_pdf_data_kernel, double*, x1, double*, x2, double*, scale)

CUDA_CALLABLE
inline void reset_xfx_products(KERNEL_EVT_DATA_T& evt, int i,
                               double* xfx_prods) {
  xfx_prods[i] = 0;
}
DEFINE_CUDA_KERNEL_NARGS_1(reset_xfx_products, double*, xfx_prods)


CUDA_CALLABLE
inline void combine_xfx_products(KERNEL_EVT_DATA_T& evt, int i,
                                 double *xfx1, double *xfx2, double* xfx_prods) {
  xfx_prods[i] += xfx1[i]*xfx2[i];
}
DEFINE_CUDA_KERNEL_NARGS_3(combine_xfx_products, double*, xfx1, double*, xfx2, double*, xfx_prods)

CUDA_CALLABLE
inline void apply_pdf_to_weight(KERNEL_EVT_DATA_T& evt, int i,
                               double* xfx_prods) {
  if(evt.w(i) != 0)
    evt.w(i) *= xfx_prods[i] / (evt.x1(i)*evt.x1(i)*evt.x2(i)*evt.x2(i));
}
DEFINE_CUDA_KERNEL_NARGS_1(apply_pdf_to_weight, double*, xfx_prods)

#endif
