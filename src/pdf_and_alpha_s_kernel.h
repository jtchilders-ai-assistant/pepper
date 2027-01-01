/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2026 Beltran Fernandez Barbadillo
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PDF_AND_ALPHA_S_KERNEL_H
#define PDF_AND_ALPHA_S_KERNEL_H

#include "Kokkos_Core.hpp"
#include "event_data.h"
#include "kernel_macros.h"

struct Combine_xfx_products {
  KOKKOS_INLINE_FUNCTION
  void operator()(double& a, double b, double c) { a += b * c; }
};

struct Combine_abs_xfx_products {
  KOKKOS_INLINE_FUNCTION
  void operator()(double& a, double b, double c) { a += Kokkos::abs(b * c); }
};

// LHAPDF-Kokkos evaluates every event of the batch. Zero-weight events can
// carry unset x (the initial value 1, the last knot of the PDF grid, for which
// its interpolator reads out of bounds), so evaluate them at a safe x instead;
// their PDF values are discarded.
template<typename event_data, typename x_type>
KOKKOS_INLINE_FUNCTION
void fill_pdf_x12(const event_data& evt, int i, const x_type& x1,
                  const x_type& x2) {
  const bool skipped {evt.w(i) == 0.0};
  x1(i) = skipped ? 0.5 : evt.x1(i);
  x2(i) = skipped ? 0.5 : evt.x2(i);
}

template<typename event_data, typename mu2_type>
KOKKOS_INLINE_FUNCTION
void fill_scaled_mu2(const event_data& evt, int i, const mu2_type& mu2_out,
                     const double scale_factor) {
  const bool skipped {evt.w(i) == 0.0};
  mu2_out(i) = (skipped ? 1.0 : evt.mu2(i)) * scale_factor;
}

template<typename event_data, typename xfx_type>
KOKKOS_INLINE_FUNCTION
void combine_xfxs(const event_data& evt, int i, const xfx_type& xfx_products) {
  xfx_products(i) += evt.xfx1(i)*evt.xfx2(i);
}

template<typename event_data, typename xfx_type>
KOKKOS_INLINE_FUNCTION
void combine_abs_xfxs(const event_data& evt, int i,
                      const xfx_type& abs_xfx_products) {
  abs_xfx_products(i) += Kokkos::abs(evt.xfx1(i)*evt.xfx2(i));
}


template<typename event_data, typename xfx_type, typename abs_xfx_type>
KOKKOS_INLINE_FUNCTION
void apply_pdf_to_me2_and_prepare_flavour_channel_selection(
      const event_data& evt, int i,
      const xfx_type& xfx_prods,
      const abs_xfx_type& abs_xfx_prods)
{
  if (evt.w(i) != 0.0) {
    // Apply PDF weight
    evt.me2(i) *=
        xfx_prods(i) / (evt.x1(i) * evt.x1(i) * evt.x2(i) * evt.x2(i));
    // Prepare flavour channel selection
    abs_xfx_prods(i) *= evt.r_flav_proc(i);
    evt.flav_channels(i) = -1;
  }
}

template<typename event_data, typename abs_xfx_type>
KOKKOS_INLINE_FUNCTION
void flavour_channel_selection_kernel(const event_data& evt, int i,
                                      abs_xfx_type& abs_xfx_prods, int channel_idx)
{
  if (evt.w(i) != 0.0 && evt.flav_channels(i) == -1) {
    abs_xfx_prods(i) -= Kokkos::abs(evt.xfx1(i) * evt.xfx2(i));
    if (abs_xfx_prods[i] < 0.0) {
      evt.flav_channels(i) = channel_idx;
    }
  }
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void compute_coupling_factor_kernel(const event_data& evt, int i,
                                    const double g_em, const int _n_lepton_pairs)
{
  if(evt.w(i) == 0.0)
    return;

  // directly taken from Flavour_process::coupling_factor
  const double g_s {Kokkos::sqrt(4.0 * PEPPER_PI * evt.alpha_s(i))};
  const double fac1 {Kokkos::pow(g_s, 2 * (evt.n_ptcl - 2 * _n_lepton_pairs) - 4)};
  const double fac {fac1*Kokkos::pow(g_em, 4 * _n_lepton_pairs)};

  evt.me2(i) *= fac;
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void reset_flavour_channel(const event_data& evt, int i)
{
  evt.flav_channels(i) = -1;
}

#endif
