/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PHASE_SPACE_MANIPULATOR_KERNEL_H
#define PHASE_SPACE_MANIPULATOR_KERNEL_H

#include "kernel_macros.h"
#include "sm.h"
#include "vec4.h"

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void zpt_phase_space_bias(event_data& evt, int i)
{
  if(evt.w(i) == 0.0) {
    evt.ps_bias(i) = 0.;
    return;
  }
  Vec4 z_mom {0.0, 0.0, 0.0, 0.0};
  const int n_ptcl {evt.n_ptcl};
  for (int p {2}; p < n_ptcl; p++)
    if (is_charged_lepton(evt.ptcl(p)))
      z_mom += evt.p(i, p);
  evt.ps_bias(i) = z_mom.m_perp2() / 400;
}
DEFINE_CUDA_KERNEL_NARGS_0(zpt_phase_space_bias)

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void max_htp_zpt_phase_space_bias(event_data& evt, int i)
{
  if(evt.w(i) == 0.0) {
    evt.ps_bias(i) = 0.;
    return;
  }
  double h_tp {0.0};
  Vec4 z_mom {0.0, 0.0, 0.0, 0.0};
  const int n_ptcl {evt.n_ptcl};
  for (int p {2}; p < n_ptcl; p++) {
    if (is_charged_lepton(evt.ptcl(p)))
      z_mom += evt.p(i, p);
    else
      h_tp += evt.p(i, p).p_perp();
  }
  const double htp2 = h_tp * h_tp;
  const double zpt2 = z_mom.m_perp2();
  const double bias = (htp2 > zpt2) ? htp2 : zpt2;
  evt.ps_bias(i) = bias / 400;
}
DEFINE_CUDA_KERNEL_NARGS_0(max_htp_zpt_phase_space_bias)

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void max_htp_ttpt_phase_space_bias(event_data& evt, int i)
{
  if(evt.w(i) == 0.0) {
    evt.ps_bias(i) = 0.;
    return;
  }
  double h_tp {0.0};
  double tt_pt {0.0};
  const int n_ptcl {evt.n_ptcl};
  for (int p {2}; p < n_ptcl; p++) {
    if (Kokkos::abs(evt.ptcl(p)) == TOP_QUARK) {
      tt_pt += evt.p(i, p).p_perp();
    }
    else {
      h_tp += evt.p(i, p).p_perp();
    }
  }
  const double htp2 = h_tp * h_tp;
  const double tt_mean_pt2 = tt_pt * tt_pt / 4.0;
  const double bias = (htp2 > tt_mean_pt2) ? htp2 : tt_mean_pt2;
  evt.ps_bias(i) = bias * bias / 900;
}
DEFINE_CUDA_KERNEL_NARGS_0(max_htp_ttpt_phase_space_bias)

#endif
