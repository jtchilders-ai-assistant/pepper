/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_CUTS_KERNEL_H
#define PEPPER_CUTS_KERNEL_H

#include "cuts.h"
#include "event_handle.h"
#include "kernel_macros.h"
#include "sm.h"
#include <cmath>

template <typename evt_type, typename cuts_type>
KOKKOS_INLINE_FUNCTION
void cuts_kernel(const evt_type& evt,const int& i,
                        const cuts_type& in_cuts)
{
  if (evt.w(i) == 0.0)
    return;

  const auto& cuts = in_cuts();
  const int n_ptcl {evt.n_ptcl};

  // check (pseudo-)rapidity, which are the same in the massless case we
  // consider here
  for (int p {2}; p < n_ptcl; p++) {
    // Do not require this for non-jet particles. Note that this means that we
    // never calculate y (and phi below) for non-jet particles, so we need to
    // amend here (and below) as soon as we add additional lepton cuts beyond
    // the invariant mass cut below.
    if (!is_jet(evt.ptcl(p)))
      continue;
    evt.y(i, p - 2) = 0.5 * Kokkos::log((evt.e(i, p) + evt.pz(i, p)) /
                                     (evt.e(i, p) - evt.pz(i, p)));
    if (std::abs(evt.y(i, p - 2)) > cuts.y_max) {
      evt.w(i) = 0.0;
      return;
    }
  }

  for (int p {2}; p < n_ptcl; p++) {
    // do not require this for non-jet particles
    if (!is_jet(evt.ptcl(p)))
      continue;
    const double pT = Kokkos::sqrt(evt.px(i, p) * evt.px(i, p) +
                                evt.py(i, p) * evt.py(i, p));
    // check transverse momentum
    if (pT < cuts.pT_min) {
      evt.w(i) = 0.0;
      return;
    }
    evt.phi(i, p - 2) = Kokkos::atan2(evt.py(i, p), evt.px(i, p));
  }

  // check dR cuts between massless qcd particles
  for (int p {2}; p < n_ptcl; p++) {
    for (int other_p {p + 1}; other_p < n_ptcl; other_p++) {
      // only check dR between jets
      if (!(is_jet(evt.ptcl(p)) && is_jet(evt.ptcl(other_p))))
        continue;
      const double dy = evt.y(i, p - 2) - evt.y(i, other_p - 2);
      // calculate dphi (wrapping around the circle, i.e. the absolute
      // difference never exceeds Pi; the following logic requires that phi is
      // within the interval [-Pi, Pi], which is guaranteed by the above
      // std::atan2 call used to calculate it)
      double dphi = evt.phi(i, p - 2) - evt.phi(i, other_p - 2);
      if (dphi < -PEPPER_PI)
        dphi += 2.0 * PEPPER_PI;
      else if (dphi > PEPPER_PI)
        dphi -= 2.0 * PEPPER_PI;
      const double dR = Kokkos::sqrt(dy * dy + dphi * dphi);
      if (dR < cuts.dR_min) {
        evt.w(i) = 0.0;
        return;
      }
    }
  }

  // Check for electroweak gauge boson resonances. Apply the invariant-mass and
  // transverse-momentum cut to each opposite-sign same-flavour lepton pair
  // (e.g. both the e+e- and the mu+mu- system for a ZZ -> 4 lepton final
  // state), pairing each lepton (particle) with a partner antilepton of the
  // same flavour.
  // Upper bound on the number of external particles; ample for any process.
  constexpr int max_n_ptcl {32};
  bool paired[max_n_ptcl] {};
  for (int p {2}; p < n_ptcl; p++) {
    const Ptcl_num pp {evt.ptcl(p)};
    if (!is_lepton(pp) || is_antiparticle(pp))
      continue;
    int q {-1};
    for (int o {2}; o < n_ptcl; o++) {
      const Ptcl_num po {evt.ptcl(o)};
      if (!paired[o] && is_lepton(po) && is_antiparticle(po) &&
          std::abs(po) == std::abs(pp)) {
        q = o;
        break;
      }
    }
    if (q == -1)
      continue;
    paired[q] = true;
    Vec4 p_mom {evt.e(i, p) + evt.e(i, q), evt.px(i, p) + evt.px(i, q),
                evt.py(i, p) + evt.py(i, q), evt.pz(i, p) + evt.pz(i, q)};
    const double ll_m2 {p_mom.abs2()};
    if (ll_m2 < cuts.ll_m2_min || cuts.ll_m2_max < ll_m2) {
      evt.w(i) = 0.0;
      return;
    }
    if (p_mom.p_perp() < cuts.ll_pT_min) {
      evt.w(i) = 0.0;
      return;
    }
  }
}

#endif
