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
void vpt_phase_space_bias(event_data& evt, int i)
{
  if(evt.w(i) == 0.0) {
    evt.ps_bias(i) = 0.;
    return;
  }
  Vec4 v_mom {0.0, 0.0, 0.0, 0.0};
  const int n_ptcl {evt.n_ptcl};
  for (int p {2}; p < n_ptcl; p++)
    if (is_lepton(evt.ptcl(p)))
      v_mom += evt.p(i, p);
  evt.ps_bias(i) = v_mom.p_perp2() / 400;
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void max_ht_vpt_phase_space_bias(event_data& evt, int i)
{
  if(evt.w(i) == 0.0) {
    evt.ps_bias(i) = 0.;
    return;
  }
  double h_t {0.0};
  Vec4 v_mom {0.0, 0.0, 0.0, 0.0};
  const int n_ptcl {evt.n_ptcl};
  for (int p {2}; p < n_ptcl; p++) {
    if (is_lepton(evt.ptcl(p)))
      v_mom += evt.p(i, p);
    else
      h_t += evt.p(i, p).p_perp();
  }
  const double h_t2 {h_t * h_t};
  const double vpt2 = v_mom.p_perp2();
  const double bias {(h_t2 > vpt2) ? h_t2 : vpt2};
  evt.ps_bias(i) = bias / 400;
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void log_max_ht_vpt_phase_space_bias(event_data& evt, int i)
{
  if(evt.w(i) == 0.0) {
    evt.ps_bias(i) = 0.;
    return;
  }
  double h_t {0.0};
  Vec4 v_mom {0.0, 0.0, 0.0, 0.0};
  const int n_ptcl {evt.n_ptcl};
  for (int p {2}; p < n_ptcl; p++) {
    if (is_lepton(evt.ptcl(p)))
      v_mom += evt.p(i, p);
    else
      h_t += evt.p(i, p).p_perp();
  }
  // Sherpa enhance observable: log10(max(H_T, m_{T,V})), clamped to [1, 3.3].
  // In contrast to `max_ht_vpt`, the transverse scales enter linearly inside a
  // logarithm. This keeps the biasing factor bounded and avoids the heavy
  // weight tail that the quadratic form produces for V+jets at large scales,
  // which otherwise renders the cross section unstable at large batch sizes.
  const double m_perp {v_mom.m_perp()};
  const double scale {(h_t > m_perp) ? h_t : m_perp};
  double bias {Kokkos::log10(Kokkos::max(scale, 1.0e-9))};
  bias = Kokkos::min(Kokkos::max(bias, 1.0), 3.3);
  evt.ps_bias(i) = bias;
}

template<typename event_data>
KOKKOS_INLINE_FUNCTION
void max_ht_ttpt_phase_space_bias(event_data& evt, int i)
{
  if(evt.w(i) == 0.0) {
    evt.ps_bias(i) = 0.;
    return;
  }
  double h_t {0.0};
  double tt_pt {0.0};
  const int n_ptcl {evt.n_ptcl};
  for (int p {2}; p < n_ptcl; p++) {
    if (Kokkos::abs(evt.ptcl(p)) == TOP_QUARK) {
      tt_pt += evt.p(i, p).p_perp();
    }
    else {
      h_t += evt.p(i, p).p_perp();
    }
  }
  const double h_t2 {h_t * h_t};
  const double tt_mean_pt2 = tt_pt * tt_pt / 4.0;
  const double bias {(h_t2 > tt_mean_pt2) ? h_t2 : tt_mean_pt2};
  evt.ps_bias(i) = bias * bias / 900;
}

#endif
