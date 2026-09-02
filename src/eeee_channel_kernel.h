/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2026 Max Knobbe
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_EEEE_CHANNEL_KERNEL_H
#define PEPPER_EEEE_CHANNEL_KERNEL_H

// Multi-channel di-boson sampler for same-flavour four-lepton final states
// (ZZ -> e+ e- e+ e-). Because the two e- (and the two e+) are identical, there
// are two resonant ways to pair the leptons into Z bosons:
//
//   channel 0 (direct) : Z1 -> (2,3), Z2 -> (4,5)
//   channel 1 (crossed): Z1 -> (2,5), Z2 -> (4,3)
//
// We generate the event via one channel (chosen 50/50 by a random number) but
// weight it with the standard multi-channel density
//
//   ps_w = J_common / ( a0 g0(x) + a1 g1(x) ),   a0 = a1 = 1/2,
//
// where g_c is the lepton-sector sampling density of channel c and J_common is
// the (pairing-independent) jet + recoil Jacobian. Both g0 and g1 are evaluated
// analytically from the final lepton momenta. This is GPU-friendly: the density
// evaluation is branch-free (identical arithmetic, only the lepton slot indices
// differ), there is no dynamic memory, and the only data-dependent branch is
// the cheap channel choice (a handful of integer assignments).
//
// The jet loop and recoil construction are identical to the single-channel
// eemumu sampler; the mass-sampling / decay factors that differ per pairing are
// deliberately NOT accumulated into `weight` here -- they are supplied by the
// multi-channel density instead.

#include "eemumu_channel_kernel.h" // shared s-channel / propagator math helpers

namespace Pepper_eeee_channel {

using Pepper_eemumu_channel::MassivePropMomenta;
using Pepper_eemumu_channel::MassivePropWeight;
using Pepper_eemumu_channel::PeakedDist;
using Pepper_eemumu_channel::PeakedWeight;
using Pepper_eemumu_channel::save_pow;
using Pepper_eemumu_channel::SChannelMomenta;
using Pepper_eemumu_channel::SChannelWeight;
using Pepper_eemumu_channel::store_momentum;

// Lepton-sector phase-space sampling DENSITY g = 1/J_lep of one pairing,
// evaluated from the final lepton momenta. (pa,pb) is the Z1 pair (sampled
// first, with the full available mass window) and (pc,pd) the Z2 pair. Returns
// 0 if this pairing cannot have produced the point -- a Z virtuality outside
// the sampled [smin, smax] window -- so the multi-channel denominator simply
// drops the channel there. Mirrors exactly the lepton-sector weight factors of
// the generator below.
KOKKOS_INLINE_FUNCTION double diboson_lepton_density(
    const Vec4& pa, const Vec4& pb, const Vec4& pc, const Vec4& pd,
    double s_zz, double smax1, double smin, double mZ, double wZ)
{
  const double s1 {(pa + pb).abs2()}; // Z1 virtuality of this pairing
  const double s2 {(pc + pd).abs2()}; // Z2 virtuality
  if (s1 <= smin || s1 >= smax1)
    return 0.0;
  // Take smax1 rather than the available mass as the argument, so that this
  // density and the generator below derive both bounds from the very same
  // value; a mismatch would bias the multi-channel weight.
  const double avail {Kokkos::sqrt(smax1)};
  const double avail2 {avail - Kokkos::sqrt(s1)};
  const double smax2 {avail2 * avail2};
  if (s2 <= smin || s2 >= smax2)
    return 0.0;
  const double m_thr {Kokkos::sqrt(s1) + Kokkos::sqrt(s2)};
  const double smin_zz {m_thr * m_thr};
  if (s_zz <= smin_zz || s_zz >= smax1)
    return 0.0;
  const double log_ratio {Kokkos::log(smax1 / smin_zz)};

  const double BW1 {MassivePropWeight(mZ, wZ, smin, smax1, s1)};
  const double BW2 {MassivePropWeight(mZ, wZ, smin, smax2, s2)};
  const Vec4 pZ1 {pa + pb}, pZ2 {pc + pd};
  const double SCW_zz {SChannelWeight(pZ1, pZ2, -1, 1)};
  const double SCW_1 {SChannelWeight(pa, pb, -1, 1)};
  const double SCW_2 {SChannelWeight(pc, pd, -1, 1)};
  if (BW1 <= 0.0 || BW2 <= 0.0 || SCW_zz <= 0.0 || SCW_1 <= 0.0 || SCW_2 <= 0.0)
    return 0.0;

  // J_lep = product of the generator's pairing-dependent Jacobian factors;
  // the density is g = 1/J_lep. (Note: PEPPER_2_PI is 2/pi, so 2*pi is spelled
  // 2.0 * PEPPER_PI here, matching the eemumu generator.)
  const double two_pi {2.0 * PEPPER_PI};
  const double q {0.25 * square(PEPPER_1_PI)}; // 1/(4 pi^2)
  const double J_lep {(1.0 / (two_pi * BW1)) * (1.0 / (two_pi * BW2)) *
                      (s_zz * log_ratio / two_pi) * (q / SCW_zz) * (q / SCW_1) *
                      (q / SCW_2)};
  if (!(J_lep > 0.0))
    return 0.0;
  return 1.0 / J_lep;
}

template <typename event_data, typename etmin_type, typename ms_type,
          typename cuts_data>
KOKKOS_INLINE_FUNCTION void eeee_fill_p_and_do_first_ps_w_update_kernel(
    const event_data& evt, const int& ii, const double& e_cms,
    const etmin_type& etmin, const ms_type& ms, const cuts_data& cuts,
    Ptcl_num resonance, Ptcl_num resonance2, const sm_properties& smprops)
{
  const int nin = 2;
  const int nout = evt.n_ptcl - nin;
  // Slots 2,3,4,5 hold the four leptons; jets (if any) follow at 6+.
  const int nout_skip {4};

  int irn {0};

  double S = e_cms * e_cms;
  double rtS(Kokkos::sqrt(S)), pt2max(S / 4), nnoj {1};
  // J_common: jet + recoil Jacobian (pairing-independent). The pairing-dependent
  // lepton-sector factors are supplied by diboson_lepton_density below.
  double weight {2.0 * PEPPER_PI / S};
  Vec4 psum {0., 0., 0., 0.};
  for (size_t j {0}; j < 2; ++j) {
    Vec4 psum2 {0., psum[1] / nnoj, psum[2] / nnoj, 0};
    const double m_alpha = 2.0;
    for (int i {nin + nout_skip}; i < nin + nout; ++i) {
      double pt2min(etmin[i] * etmin[i] - ms[i]), pt2;
      if (pt2min > 1e-9) {
        if (j == 1)
          continue;
        pt2 = PeakedDist(0., m_alpha, pt2min, pt2max, 1,
                         evt.r_phase_space(ii, irn++));
        weight *= save_pow(pt2, m_alpha) *
                  PeakedWeight(0., m_alpha, pt2min, pt2max, 1);
      }
      else {
        if (j == 0) {
          ++nnoj;
          continue;
        }
        double xr(evt.r_phase_space(ii, irn++));
        double ptmin(Kokkos::sqrt(ms[i])), ptmax(Kokkos::sqrt(pt2max));
        double pt(2. * ptmin * ptmax * xr / (2. * ptmin + ptmax * (1. - xr)));
        pt2 = pt * pt;
        weight *= 2. * pt * ptmax / 2. / ptmin / (2. * ptmin + ptmax) *
                  (2. * ptmin + pt) * (2. * ptmin + pt);
      }
      weight /= 32.0 * PEPPER_PI * PEPPER_PI * PEPPER_PI;
      double yb(Kokkos::log(Kokkos::sqrt(S / 4 / pt2) +
                            Kokkos::sqrt(S / 4 / pt2 - 1.)));
      double ymax(yb), ymin(-yb);

      double y(ymin + (evt.r_phase_space(ii, irn++)) * (ymax - ymin));
      weight *= ymax - ymin;
      double phi(2.0 * PEPPER_PI * (evt.r_phase_space(ii, irn++)));
      weight *= 2.0 * PEPPER_PI;

      double sinhy(Kokkos::sinh(y)), coshy(Kokkos::sqrt(1 + sinhy * sinhy));
      double _pt(Kokkos::sqrt(pt2)), ref(psum.phi());
      pt2 = (Vec4 {0., _pt * Kokkos::cos(phi + ref), _pt * Kokkos::sin(phi + ref),
                   0.} -
             psum2)
                .p_perp2();
      double mt(Kokkos::sqrt(pt2 + ms[i]));
      Vec4 p_i {mt * coshy, _pt * Kokkos::cos(phi + ref),
                _pt * Kokkos::sin(phi + ref), mt * sinhy};
      p_i -= psum2;
      psum += p_i;
      store_momentum(evt, ii, i, p_i);
    }
  }

  // --- Choose the pairing channel (one extra random number) -----------------
  // channel 0 (direct):  Z1 -> (2,3), Z2 -> (4,5)
  // channel 1 (crossed): Z1 -> (2,5), Z2 -> (4,3)
  // The VEGAS Jacobian (fill_weights) makes this mapped random effectively
  // uniform, so the channel is chosen with probability alpha = 1/2 as assumed
  // by the multi-channel weight below.
  const double alpha {0.5};
  const int pairing {evt.r_phase_space(ii, irn++) < alpha ? 0 : 1};
  int z1a, z1b, z2a, z2b;
  if (pairing == 0) {
    z1a = 2; z1b = 3; z2a = 4; z2b = 5;
  }
  else {
    z1a = 2; z1b = 5; z2a = 4; z2b = 3;
  }

  // --- Di-boson mass sampling (values only; densities handled per channel) ---
  assert(smprops.width(resonance) > 0.0);
  assert(smprops.width(resonance2) > 0.0);

  const double smin {cuts().ll_m2_min};
  // Largest invariant mass squared the di-boson system can take: the mass
  // squared recoiling against the already-generated jets in a full-energy
  // collision, (P_had - psum)^2 with the total hadronic momentum
  // P_had = (rtS, 0, 0, 0) in the hadronic center-of-mass frame that this
  // kernel works in. The naive (rtS - m_jets)^2 is only attained if the jet
  // system is produced at rest, and is too loose otherwise.
  const double smax1 {S - 2.0 * rtS * psum[0] + psum.abs2()};
  // If not even a single minimal-mass di-lepton pair fits, the point is dead.
  // This also guarantees smax1 > 0, so that the square root below is defined;
  // smax1 turns negative once the jets take more than half the beam energy.
  if (smax1 <= smin) {
    evt.ps_w(ii) *= 0.0;
    evt.w(ii) = 0.0;  // downstream kernels skip an event only if w is zero
    return;
  }
  const double avail {Kokkos::sqrt(smax1)};
  const double m2_1 {MassivePropMomenta(smprops.mass(resonance),
                                        smprops.width(resonance), smin, smax1,
                                        evt.r_phase_space(ii, irn++))};
  const double avail2 {avail - Kokkos::sqrt(m2_1)};
  const double smax2 {avail2 * avail2};
  if (smax2 <= smin) {
    evt.ps_w(ii) *= 0.0;
    evt.w(ii) = 0.0;  // downstream kernels skip an event only if w is zero
    return;
  }
  const double m2_2 {MassivePropMomenta(smprops.mass(resonance2),
                                        smprops.width(resonance2), smin, smax2,
                                        evt.r_phase_space(ii, irn++))};
  const double m_thr {Kokkos::sqrt(m2_1) + Kokkos::sqrt(m2_2)};
  const double smin_zz {m_thr * m_thr};
  const double smax_zz {smax1};
  const double log_ratio {Kokkos::log(smax_zz / smin_zz)};
  const double m2 {smin_zz *
                   Kokkos::exp(evt.r_phase_space(ii, irn++) * log_ratio)};

  // --- Recoil-system construction (identical to the t-channel; J_common) -----
  double mj2(psum.abs2()), ptj2(psum.p_perp2());
  double yj {nout > nout_skip ? psum.y() : 0};
  double Qt(Kokkos::sqrt(m2 + ptj2)), mt(Kokkos::sqrt(mj2 + ptj2));
  double ymin(-Kokkos::log(rtS / Qt * (1. - mt / rtS * Kokkos::exp(-yj))));
  double ymax(Kokkos::log(rtS / Qt * (1. - mt / rtS * Kokkos::exp(yj))));
  double yv(ymin + (evt.r_phase_space(ii, irn++)) * (ymax - ymin));
  weight *= ymax - ymin;
  double sinhy(Kokkos::sinh(yv)), coshy(Kokkos::sqrt(1 + sinhy * sinhy));

  Vec4 p_nin = {Qt * coshy, -psum[1], -psum[2], Qt * sinhy};
  store_momentum(evt, ii, nin, p_nin);

  double pp((p_nin + psum).p_plus());
  double pm((p_nin + psum).p_minus());

  evt.e(ii, 0) = -pp / 2;
  evt.px(ii, 0) = 0.;
  evt.py(ii, 0) = 0.;
  evt.pz(ii, 0) = -pp / 2;

  evt.e(ii, 1) = -pm / 2;
  evt.px(ii, 1) = 0.;
  evt.py(ii, 1) = 0.;
  evt.pz(ii, 1) = pm / 2;

  bool m_status;
  m_status = pp > 0. && pp <= e_cms;
  m_status &= pm > 0. && pm <= e_cms;
  if (!m_status) {
    evt.ps_w(ii) *= 0.0;
    evt.w(ii) = 0.0;  // downstream kernels skip an event only if w is zero
    return;
  }

  // Split the combined ZZ system into the two Z bosons and decay each into the
  // lepton pair prescribed by the chosen pairing.
  Vec4 p_comb = evt.p(ii, nin);
  Vec4 pZ1, pZ2;
  SChannelMomenta(p_comb, m2_1, m2_2, pZ1, pZ2, evt.r_phase_space(ii, irn),
                  evt.r_phase_space(ii, irn + 1), -1, 1);
  irn += 2;
  Vec4 p_z1a, p_z1b;
  SChannelMomenta(pZ1, ms[z1a], ms[z1b], p_z1a, p_z1b,
                  evt.r_phase_space(ii, irn), evt.r_phase_space(ii, irn + 1), -1,
                  1);
  irn += 2;
  Vec4 p_z2a, p_z2b;
  SChannelMomenta(pZ2, ms[z2a], ms[z2b], p_z2a, p_z2b,
                  evt.r_phase_space(ii, irn), evt.r_phase_space(ii, irn + 1), -1,
                  1);
  irn += 2;

  store_momentum(evt, ii, z1a, p_z1a);
  store_momentum(evt, ii, z1b, p_z1b);
  store_momentum(evt, ii, z2a, p_z2a);
  store_momentum(evt, ii, z2b, p_z2b);

  evt.x1(ii) = Kokkos::abs(-pp / 2 / (e_cms / 2));
  evt.x2(ii) = Kokkos::abs(-pm / 2 / (e_cms / 2));

  // --- Multi-channel weight --------------------------------------------------
  // Evaluate both channels' lepton-sector densities from the final momenta and
  // combine: ps_w = J_common / (a0 g0 + a1 g1). Slots 2..5 hold e-,e+,e-,e+
  // regardless of which pairing generated them.
  const Vec4 q2 {evt.p(ii, 2)}, q3 {evt.p(ii, 3)}, q4 {evt.p(ii, 4)},
      q5 {evt.p(ii, 5)};
  const double s_zz {(q2 + q3 + q4 + q5).abs2()};
  const double mZ {smprops.mass(resonance)}, wZ {smprops.width(resonance)};
  const double g0 {
      diboson_lepton_density(q2, q3, q4, q5, s_zz, smax1, smin, mZ, wZ)};
  const double g1 {
      diboson_lepton_density(q2, q5, q4, q3, s_zz, smax1, smin, mZ, wZ)};
  const double g_lep {alpha * g0 + (1.0 - alpha) * g1};
  if (!(g_lep > 0.0)) {
    evt.ps_w(ii) *= 0.0;
    evt.w(ii) = 0.0;  // downstream kernels skip an event only if w is zero
    return;
  }
  evt.ps_w(ii) *= weight / g_lep;
}

} // namespace Pepper_eeee_channel

#endif
