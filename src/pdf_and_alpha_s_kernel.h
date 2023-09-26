#ifndef PDF_AND_ALPHA_S_KERNEL_H
#define PDF_AND_ALPHA_S_KERNEL_H

#include "Kokkos_Core.hpp"
#include "event_data.h"
#include "kernel_macros.h"

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void prepare_pdf_data_kernel(const event_data& evt, int i,
				    double *x1, double *x2, double *scale, double* xfx_prods) {
  x1[i] = evt.x1(i);
  x2[i] = evt.x2(i);
  scale[i] = evt.mu2(i);
  xfx_prods[i] = 0;
}
DEFINE_CUDA_KERNEL_NARGS_4(prepare_pdf_data_kernel, double*, x1, double*, x2, double*, scale,
			   double*, xfx_prods)

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void combine_xfx_products(const event_data&, int i,
                                 double *xfx1, double *xfx2, double* xfx_prods) {
  xfx_prods[i] += xfx1[i]*xfx2[i];
}
DEFINE_CUDA_KERNEL_NARGS_3(combine_xfx_products, double*, xfx1, double*, xfx2, double*, xfx_prods)

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void apply_pdf_to_weight(const event_data& evt, int i,
                               double* xfx_prods) {
  if(evt.w(i) != 0)
    evt.w(i) *= xfx_prods[i] / (evt.x1(i)*evt.x1(i)*evt.x2(i)*evt.x2(i));
}
DEFINE_CUDA_KERNEL_NARGS_1(apply_pdf_to_weight, double*, xfx_prods)

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void fill_alphas_data(const event_data& evt, int i,
			     double* scales) {
  scales[i] = evt.mu2(i);
  
}
DEFINE_CUDA_KERNEL_NARGS_1(fill_alphas_data, double*, scales)

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void fill_fixed_scale(const event_data& evt, int i, double *scales,
			     double fixed_scale) {
  // TODO: Currently, these fill_alphas_data/fill_fixed_scale are a bit of a
  // mess, we should clean this up.
  (void)scales;
  evt.mu2(i) = fixed_scale;
  //scales[i] = fixed_scale;
}
DEFINE_CUDA_KERNEL_NARGS_2(fill_fixed_scale, double*, scales, double, fixed_scale)

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void compute_coupling_factor_kernel(const event_data& evt, int i,
					   double *alphas, double g_em,
					   int _n_lepton_pairs) {
  // directly taken from Flavour_process::coupling_factor
  const double g_s {sqrt(4.0*M_PI*alphas[i])};
  const double fac1 {std::pow(g_s, 2 * (evt.n_ptcl() - 2 * _n_lepton_pairs) - 4)};
  const double fac {fac1*std::pow(g_em, 4 * _n_lepton_pairs)};


  // TODO: remove once LHAPDF is properly debugged
  if(isnan(fac)||isinf(fac)) {
    return;
  }
  if(evt.w(i) != 0)
    evt.w(i) *= fac;

  // TODO: Should add this to device event data
  // evt.alpha_s(i) = alphas[i];
}
DEFINE_CUDA_KERNEL_NARGS_3(compute_coupling_factor_kernel, double*, alphas,
			   double, g_em, int, _n_lepton_pairs)


template<typename event_data>
KOKKOS_INLINE_FUNCTION
void compute_fixed_coupling_factor_kernel(const event_data& evt, int i,
						 double alphas, double g_em, 
						 int _n_lepton_pairs) {
  // directly taken from Flavour_process::coupling_factor
  const double g_s {sqrt(4.0*M_PI*alphas)};
  const double fac1 {std::pow(g_s, 2 * (evt.n_ptcl() - 2 * _n_lepton_pairs) - 4)};
  const double fac {fac1*std::pow(g_em, 4 * _n_lepton_pairs)};

  // TODO: remove once LHAPDF is properly debugged
  if(isnan(fac)||isinf(fac)) {
    return;
  }
  if(evt.w(i) != 0)
    evt.w(i) *= fac;

  // TODO: Should add this to device event data
  // evt.alpha_s(i) = alphas[i];
}
DEFINE_CUDA_KERNEL_NARGS_3(compute_fixed_coupling_factor_kernel, double, alphas,
			   double, g_em, int, _n_lepton_pairs)

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void reset_flavour_channel(const event_data& evt, int i) {
  evt.set_flav_channel(i,-1);
}
DEFINE_CUDA_KERNEL_NARGS_0(reset_flavour_channel)

#endif
