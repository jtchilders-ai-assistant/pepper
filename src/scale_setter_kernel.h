/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef SCALE_SETTER_KERNEL_H
#define SCALE_SETTER_KERNEL_H


#include "event_handle.h"
#include "kernel_macros.h"

template<typename event_data>
KOKKOS_INLINE_FUNCTION void fixed_scale_setter_kernel(const event_data& evt, int i, double mu2)
{
  evt.mu2(i) = mu2;
}

/// mu2 = (m_T of the lepton pair + p_T of the rest)^2 / divisor.
/// Sherpa: Scale_Setter_Base::HTprime(), tag H_Tp2.
template<typename event_data>
KOKKOS_INLINE_FUNCTION
void htp2_scale_setter_kernel(const event_data& evt, int i, double divisor)
{
  if (evt.w(i) == 0.0)
    return;
  double h_tp {0.0};
  Vec4 v_mom {0.0, 0.0, 0.0, 0.0};
  for (int p {2}; p < evt.n_ptcl; p++) {
    if (is_lepton(evt.ptcl(p)))
      v_mom += evt.p(i, p);
    else
      h_tp += evt.p(i, p).p_perp();
  }
  h_tp += v_mom.m_perp();
  evt.mu2(i) = h_tp * h_tp / divisor;
}

/// mu2 = (m_T of the lepton pair + m_T of the rest)^2 / divisor.
/// Sherpa: Scale_Setter_Base::HTMprime(), tag H_TMp2.
template<typename event_data>
KOKKOS_INLINE_FUNCTION
void htmp2_scale_setter_kernel(const event_data& evt, int i, double divisor)
{
  if (evt.w(i) == 0.0)
    return;
  double h_t {0.0};
  Vec4 v_mom {0.0, 0.0, 0.0, 0.0};
  for (int p {2}; p < evt.n_ptcl; p++) {
    if (is_lepton(evt.ptcl(p)))
      v_mom += evt.p(i, p);
    else
      h_t += evt.p(i, p).m_perp();
  }
  h_t += v_mom.m_perp();
  evt.mu2(i) = h_t * h_t / divisor;
}

/// mu2 = (sum of p_T over the strong particles)^2 / divisor.
/// Sherpa: Scale_Setter_Base::hHT(), tag hH_T2.
template<typename event_data>
KOKKOS_INLINE_FUNCTION
void hadronic_ht2_scale_setter_kernel(const event_data& evt, int i,
                                      double divisor)
{
  if (evt.w(i) == 0.0)
    return;
  double h_tp {0.0};
  for (int p {2}; p < evt.n_ptcl; p++) {
    const Ptcl_num flav {evt.ptcl(p)};
    if (is_quark(flav) || flav == GLUON)
      h_tp += evt.p(i, p).p_perp();
  }
  evt.mu2(i) = h_tp * h_tp / divisor;
}

/// mu2 = (sum of p_T over all final-state particles)^2 / divisor.
/// Sherpa: Scale_Setter_Base::HT(), tag H_T2.
template<typename event_data>
KOKKOS_INLINE_FUNCTION
void inclusive_ht2_scale_setter_kernel(const event_data& evt, int i,
                                       double divisor)
{
  if (evt.w(i) == 0.0)
    return;
  double h_t {0.0};
  for (int p {2}; p < evt.n_ptcl; p++)
    h_t += evt.p(i, p).p_perp();
  evt.mu2(i) = h_t * h_t / divisor;
}

/// mu2 = (sum of m_T over all final-state particles)^2 / divisor.
/// Sherpa: Scale_Setter_Base::HTM(), tag H_TM2.
template<typename event_data>
KOKKOS_INLINE_FUNCTION
void htm2_scale_setter_kernel(const event_data& evt, int i, double divisor)
{
  if (evt.w(i) == 0.0)
    return;
  double h_tm {0.0};
  const int n_ptcl {evt.n_ptcl};
  for (int p {2}; p < n_ptcl; p++) {
    h_tm += evt.p(i, p).m_perp();
  }
  evt.mu2(i) = h_tm * h_tm / divisor;
}

/// Replicates Sherpa's Default_Core_Scale logic for hh collisions.
/// The "H special" branches of the original Sherpa implementation are not
/// reproduced, since Higgs production is not yet supported in Pepper.
template<typename event_data>
KOKKOS_INLINE_FUNCTION
void sherpa_default_hh_scale_setter_kernel(const event_data& evt, int i,
                                          double divisor)
{
  if (evt.w(i) == 0.0)
    return;
  const int n_ptcl {evt.n_ptcl};
  // 2 -> 1: μ² = m² of the single outgoing particle.
  if (n_ptcl == 3) {
    evt.mu2(i) = evt.p(i, 2).abs2() / divisor;
    return;
  }
  // 2 -> 2 (hh): branch on the outgoing flavours.
  if (n_ptcl == 4) {
    const Ptcl_num o2 {evt.ptcl(2)};
    const Ptcl_num o3 {evt.ptcl(3)};
    const bool o2_strong {is_quark(o2) || o2 == GLUON};
    const bool o3_strong {is_quark(o3) || o3 == GLUON};
    if (o2_strong && o3_strong) {
      // Pure QCD: μ² = -1 / (1/s + 2/(t1+t2) + 2/(u1+u2)) / √2
      const double s  {2.0 * (evt.p(i, 0) * evt.p(i, 1))};
      const double t1 {2.0 * (evt.p(i, 0) * evt.p(i, 2))};
      const double u1 {2.0 * (evt.p(i, 0) * evt.p(i, 3))};
      const double t2 {2.0 * (evt.p(i, 1) * evt.p(i, 3))};
      const double u2 {2.0 * (evt.p(i, 1) * evt.p(i, 2))};
      evt.mu2(i) = -1.0
        / (1.0 / s + 2.0 / (t1 + t2) + 2.0 / (u1 + u2))
        / Kokkos::sqrt(2.0) / divisor;
      return;
    }
    if (!o2_strong && !o3_strong) {
      // DY-like: μ² = (p_in1 + p_in2)²
      const Vec4 p01 {evt.p(i, 0) + evt.p(i, 1)};
      evt.mu2(i) = p01.abs2() / divisor;
      return;
    }
    // jV-like / Vj-like: μ² = max(m²_EW, p_T,jet²)
    const int jet_idx {o2_strong ? 2 : 3};
    const int ew_idx  {o2_strong ? 3 : 2};
    evt.mu2(i) = Kokkos::max(
        evt.p(i, ew_idx).abs2(),
        evt.p(i, jet_idx).p_perp2()) / divisor;
    return;
  }
  // Fallback for n_ptcl >= 5: μ² = (H_T')² / 4 with
  // H_T' = Σ_strong sqrt(|m_T²|) + |Σ_EW p|_T.
  double q {0.0};
  Vec4 ew_sum {0.0, 0.0, 0.0, 0.0};
  for (int p {0}; p < n_ptcl; p++) {
    const Ptcl_num flav {evt.ptcl(p)};
    if (is_quark(flav) || flav == GLUON)
      q += Kokkos::sqrt(Kokkos::abs(evt.p(i, p).m_perp2()));
    else
      ew_sum += evt.p(i, p);
  }
  q += Kokkos::sqrt(Kokkos::abs(ew_sum.m_perp2()));
  evt.mu2(i) = q * q / 4.0 / divisor;
}

#endif
