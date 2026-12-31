/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2026 Max Knobbe
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_EEMUMU_CHANNEL_KERNEL_H
#define PEPPER_EEMUMU_CHANNEL_KERNEL_H

// Di-boson (ZZ -> e+ e- mu+ mu-) phase-space channel for distinct-flavour
// final states. The same-flavour case (e+ e- e+ e-) has a second resonant
// pairing and is handled by the multi-channel sampler in eeee_channel_kernel.h.
//
// The jet loop and the recoil-system construction are
// identical to the t-channel; the only difference is the mass sampling and the
// final decay:
//
//   t-channel  : [jets] + 1 resonance system (slots 2,3)
//   eemumu     : [jets] + 1 combined ZZ system that splits into
//                Z1 -> (2,3) and Z2 -> (4,5)
//
// The four leptons are assumed to sit at the leading outgoing slots 2,3,4,5
// (Z1 -> 2,3 and Z2 -> 4,5); any additional jets follow at slots 6+.

#include "Kokkos_Core.hpp"
#include "event_data.h"
#include "kernel_macros.h"
#include "math.h"
#include "vec4.h"
#include "sm.h"

#include <cassert>
#include <random>

namespace Pepper_eemumu_channel {

KOKKOS_INLINE_FUNCTION
double save_pow(double base, double power)
{
  return Kokkos::exp(power * Kokkos::log(Kokkos::max(base, 1.0e-7)));
}

KOKKOS_INLINE_FUNCTION
double MassivePropWeight(double m, double g, double smin, double smax, double s)
{
  double m2(m * m), mw(m * g);
  double ymax(Kokkos::atan((smin - m2) / mw)), ymin(Kokkos::atan((smax - m2) / mw));
  double w(mw / ((s - m2) * (s - m2) + mw * mw));
  w = (ymin - ymax) / w;
  return 1./w;
}

KOKKOS_INLINE_FUNCTION
double MassivePropMomenta(double m, double g, double smin, double smax,
                          double ran)
{
  double m2(m * m), mw(m * g), s;
  double ymax(Kokkos::atan((smin - m2) / mw)), ymin(Kokkos::atan((smax - m2) / mw));
  s = m2 + mw * Kokkos::tan(ymin + ran * (ymax - ymin));
  return s;
}

KOKKOS_INLINE_FUNCTION
double SqLam(double s, double s1, double s2)
{
  assert(s > 0.0);
  double arg((s - s1 - s2)*(s - s1 - s2) - 4. * s1 * s2);
  if (arg > 0.)
    return Kokkos::sqrt(arg) / s;
  return 0.;
}

KOKKOS_INLINE_FUNCTION
void boost_forward(const Vec4& q, const Vec4& ph, Vec4& p)
{
  double rsq = Kokkos::sqrt(q.abs2());
  const double p0 {(q[0]*ph[0]+q.vec3()*ph.vec3())/rsq};
  const double c1 = (ph[0]+p0)/(rsq+q[0]);
  const auto tmp {ph.vec3()+c1*q.vec3()};
  p = Vec4 {p0,tmp[0], tmp[1], tmp[2] };
}

KOKKOS_INLINE_FUNCTION
double PeakedDist(double a,double cn,double cxm,double cxp,int k,double ran)
{
  double ce(1.-cn);
  double ret;
  if (ce!=0.)
    ret = k*(save_pow(ran*save_pow(a+k*cxp,ce)+(1.-ran)*save_pow(a+k*cxm,ce),1/ce)-a);
  else
    ret = k*((a+k*cxm)*save_pow((a+k*cxp)/(a+k*cxm),ran)-a);
  return ret;
}

KOKKOS_INLINE_FUNCTION
void SChannelMomenta(Vec4 p, double s1, double s2, Vec4& p1, Vec4& p2,
		     double ran1, double ran2, double ctmin, double ctmax)
{
  double s    = p.abs2();
  double rs   = Kokkos::sqrt(Kokkos::abs(s));
  double p1h0 = (s+s1-s2)/rs/2.;
  double p1m  = rs*SqLam(s,s1,s2)/2.;
  double ct   = ctmin+(ctmax-ctmin)*ran1;
  double st   = Kokkos::sqrt(1.-ct*ct);
  double phi  = 2.0 * PEPPER_PI * ran2;
  const auto tmp {p1m*Vec3{st*Kokkos::cos(phi),st*Kokkos::sin(phi),ct} };
  Vec4 p1h {p1h0,tmp[0], tmp[1], tmp[2]};
  boost_forward(p,p1h,p1);
  p2  = p+(-1.)*p1;
}

KOKKOS_INLINE_FUNCTION
double SChannelWeight(const Vec4& p1, const Vec4& p2,
                      double ctmin, double ctmax)
{
  double massfactor = SqLam((p1+p2).abs2(),p1.abs2(),p2.abs2());
  if (massfactor < 1e-9) return 0.;
  return PEPPER_2_PI / massfactor * 2.0 / (ctmax - ctmin);
}

KOKKOS_INLINE_FUNCTION
double PeakedWeight(double a,double cn,double cxm,double cxp,int k)
{
  double ce(1.-cn), w;
  if (ce!=0.) {
    double amin=save_pow(a+k*cxm,ce);
    w=save_pow(a+k*cxp,ce)-amin;
    w/=k*ce;
  }
  else {
    double amin=a+k*cxm;
    w=Kokkos::log((a+k*cxp)/amin);

    w/=k;
  }
  return w;
}

// Store a four-vector into the event's outgoing slot `i`.
template <typename event_data>
KOKKOS_INLINE_FUNCTION void store_momentum(const event_data& evt, const int& ii,
                                           int i, const Vec4& p)
{
  evt.e(ii, i)  = p[0];
  evt.px(ii, i) = p[1];
  evt.py(ii, i) = p[2];
  evt.pz(ii, i) = p[3];
}

template <typename event_data, typename etmin_type, typename ms_type,
          typename cuts_data>
KOKKOS_INLINE_FUNCTION void eemumu_fill_p_and_do_first_ps_w_update_kernel(
    const event_data& evt, const int& ii, const double& e_cms,
    const etmin_type& etmin, const ms_type& ms, const cuts_data& cuts,
    Ptcl_num resonance, Ptcl_num resonance2, const sm_properties& smprops)
{
  const int nin = 2;
  const int nout = evt.n_ptcl - nin;
  // Slots 2,3,4,5 hold the two lepton pairs; jets (if any) follow at 6+.
  const int nout_skip {4};

  int irn {0};

  double S = e_cms*e_cms;
  double rtS(Kokkos::sqrt(S)), pt2max(S/4), nnoj {1};
  double weight {2.0 * PEPPER_PI / S};
  Vec4 psum {0.,0.,0.,0.};
  for (size_t j{0}; j<2; ++j) {
    Vec4 psum2 {0., psum[1] / nnoj, psum[2]/nnoj, 0};
    const double m_alpha = 2.0;
    for (int i {nin + nout_skip}; i < nin + nout; ++i) {
      double pt2min(etmin[i]*etmin[i]-ms[i]), pt2;
      if (pt2min > 1e-9) {
        if(j==1) continue;
        pt2=PeakedDist
          (0.,m_alpha,pt2min,pt2max,1,evt.r_phase_space(ii,irn++));
        weight*=save_pow(pt2,m_alpha)*
          PeakedWeight(0.,m_alpha,pt2min,pt2max,1);
      }
      else {
        if(j==0) {
          ++nnoj;
          continue;
        }
        double xr(evt.r_phase_space(ii,irn++));
        double ptmin(Kokkos::sqrt(ms[i])), ptmax(Kokkos::sqrt(pt2max));
        double pt(2.*ptmin*ptmax*xr/(2.*ptmin+ptmax*(1.-xr)));
        pt2=pt*pt;
        weight*=2.*pt*ptmax/2./ptmin/(2.*ptmin+ptmax)*(2.*ptmin+pt)*(2.*ptmin+pt);
      }
      weight /= 32.0 * PEPPER_PI * PEPPER_PI * PEPPER_PI;
      double yb(Kokkos::log(Kokkos::sqrt(S/4/pt2)+Kokkos::sqrt(S/4/pt2-1.)));
      double ymax(yb), ymin(-yb);

      double y(ymin+(evt.r_phase_space(ii,irn++))*(ymax-ymin));
      weight*=ymax-ymin;
      double phi(2.0 * PEPPER_PI * (evt.r_phase_space(ii, irn++)));
      weight *= 2.0 * PEPPER_PI;

      double sinhy(Kokkos::sinh(y)), coshy(Kokkos::sqrt(1+sinhy*sinhy));
      double _pt(Kokkos::sqrt(pt2)), ref(psum.phi());;
      pt2 = (Vec4 {0.,_pt*Kokkos::cos(phi+ref),_pt*Kokkos::sin(phi+ref),0.} - psum2 ).p_perp2();
      double mt(Kokkos::sqrt(pt2+ms[i]));
      Vec4 p_i {mt*coshy,_pt*Kokkos::cos(phi+ref),_pt*Kokkos::sin(phi+ref),mt*sinhy};
      p_i -= psum2;
      psum += p_i;
      store_momentum(evt, ii, i, p_i);
    }
  }

  // --- Di-boson mass sampling ------------------------------------------------
  // Sample the two Z virtualities (Breit-Wigner) and the combined ZZ invariant
  // mass (flat). The second Z's upper bound is capped so the pair always fits
  // into the available mass, i.e. sqrt(m2_1) + sqrt(m2_2) <= avail.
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
  weight /= 2.0 * PEPPER_PI *
            MassivePropWeight(smprops.mass(resonance), smprops.width(resonance),
                              smin, smax1, m2_1);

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
  weight /= 2.0 * PEPPER_PI *
            MassivePropWeight(smprops.mass(resonance2), smprops.width(resonance2),
                              smin, smax2, m2_2);

  // Combined invariant mass squared of the two-Z system. Importance-sampled
  // ~ 1/M_ZZ^2 (uniform in log) between the (m_Z1 + m_Z2)^2 threshold and the
  // available s, since the di-boson cross section is strongly peaked near
  // threshold; a flat sampling there produces a heavy weight tail and converges
  // very slowly. (Importance sampling only affects the variance, not the mean.)
  const double m_thr {Kokkos::sqrt(m2_1) + Kokkos::sqrt(m2_2)};
  const double smin_zz {m_thr * m_thr};
  const double smax_zz {smax1};
  const double log_ratio {Kokkos::log(smax_zz / smin_zz)};
  const double m2 {smin_zz *
                   Kokkos::exp(evt.r_phase_space(ii, irn++) * log_ratio)};
  // pdf(M_ZZ^2) = 1 / (M_ZZ^2 * log_ratio); weight *= 1/(2 pi pdf).
  weight *= (m2 * log_ratio) / (2.0 * PEPPER_PI);

  // --- Recoil-system construction (identical to the t-channel) --------------
  double mj2(psum.abs2()), ptj2(psum.p_perp2());

  double yj {nout > nout_skip ? psum.y() : 0};

  double Qt(Kokkos::sqrt(m2+ptj2)), mt(Kokkos::sqrt(mj2+ptj2));
  double ymin(-Kokkos::log(rtS / Qt * (1. - mt / rtS * Kokkos::exp(-yj))));
  double ymax(Kokkos::log(rtS / Qt * (1. - mt / rtS * Kokkos::exp(yj))));

  double yv(ymin+(evt.r_phase_space(ii,irn++)) *(ymax-ymin));
  weight*=ymax-ymin;
  evt.r(ii, irn - 1) = (yv - ymin) / (ymax - ymin);
  double sinhy(Kokkos::sinh(yv)), coshy(Kokkos::sqrt(1 + sinhy * sinhy));

  Vec4 p_nin = {Qt * coshy, -psum[1], -psum[2], Qt * sinhy};
  store_momentum(evt, ii, nin, p_nin);

  double pp((p_nin + psum).p_plus());
  double pm((p_nin + psum).p_minus());

  evt.e(ii, 0) = -pp / 2;
  evt.px(ii, 0) = 0.;
  evt.py(ii, 0) = 0.;
  evt.pz(ii, 0) = -pp / 2;

  evt.e(ii,  1) = -pm/2;
  evt.px(ii, 1) = 0.;
  evt.py(ii, 1) = 0.;
  evt.pz(ii, 1) = pm/2;

  // Only works for pp with same energy
  bool m_status;
  m_status=pp>0.&&pp<=e_cms;;
  m_status&=pm>0.&&pm<=e_cms;

  if (m_status) {
    // The combined ZZ system currently lives in slot `nin`; read it back
    // before overwriting the slot with the first lepton.
    Vec4 p_comb = evt.p(ii, nin);

    // Split the combined system into the two Z bosons.
    Vec4 pZ1, pZ2;
    SChannelMomenta(p_comb, m2_1, m2_2, pZ1, pZ2, evt.r_phase_space(ii, irn),
                    evt.r_phase_space(ii, irn + 1), -1, 1);
    irn += 2;
    weight *= (0.25 * square(PEPPER_1_PI));
    weight /= SChannelWeight(pZ1, pZ2, -1, 1);

    // Z1 -> (2, 3)
    Vec4 p_2, p_3;
    SChannelMomenta(pZ1, ms[2], ms[3], p_2, p_3, evt.r_phase_space(ii, irn),
                    evt.r_phase_space(ii, irn + 1), -1, 1);
    irn += 2;
    weight *= (0.25 * square(PEPPER_1_PI));
    weight /= SChannelWeight(p_2, p_3, -1, 1);

    // Z2 -> (4, 5)
    Vec4 p_4, p_5;
    SChannelMomenta(pZ2, ms[4], ms[5], p_4, p_5, evt.r_phase_space(ii, irn),
                    evt.r_phase_space(ii, irn + 1), -1, 1);
    irn += 2;
    weight *= (0.25 * square(PEPPER_1_PI));
    weight /= SChannelWeight(p_4, p_5, -1, 1);

    store_momentum(evt, ii, 2, p_2);
    store_momentum(evt, ii, 3, p_3);
    store_momentum(evt, ii, 4, p_4);
    store_momentum(evt, ii, 5, p_5);
  }
  evt.x1(ii) = Kokkos::abs(-pp / 2 / (e_cms / 2));
  evt.x2(ii) = Kokkos::abs(-pm/2 / (e_cms / 2));

  evt.ps_w(ii) *= weight;
}

} // namespace Pepper_eemumu_channel

#endif
