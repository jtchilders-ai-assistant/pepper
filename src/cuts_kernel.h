#ifndef BG2_CUTS_KERNEL_H
#define BG2_CUTS_KERNEL_H

#include "cuda_utilities.h"
#include "cuts.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"
#include "sm.h"
#include <cmath>

CUDA_CALLABLE
inline void cuts_kernel(KERNEL_EVT_DATA_T& evt, int i, const detail::Cuts_data& cuts)
{
  evt.w(i) = 1.0;

  // check if momentum is valid
  if(std::isnan(evt.e(i,0))){
    evt.w(i) = 0.0;
    return;
  }
  // check if invariant masses of incoming partons is "small" enough
  double m2 = evt.e(i,0)*evt.e(i,1) - evt.px(i,0)*evt.px(i,1) - evt.py(i,0)*evt.py(i,1) - evt.pz(i,0)*evt.pz(i,1);
  if(m2 > 14000*14000 || (-evt.e(i,0) > 7000 || -evt.e(i,1) > 7000)) {
    evt.w(i) = 0.0;
    return;
  }

  // Check (pseudo-)rapidity, which are the same in the massless case we
  // consider here
  for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
    // do not require this for non-jet particles
    if(!is_jet( evt.ptcl(ptcl))) continue;
    evt.y(i, ptcl) = 0.5 * std::log((evt.e(i, ptcl) + evt.pz(i, ptcl)) /
                                 (evt.e(i, ptcl) - evt.pz(i, ptcl)));
    if (std::abs(evt.y(i, ptcl)) > cuts.nu_max) {
      evt.w(i) = 0.0;
      return;
    }
  }

  for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
    // do not require this for non-jet particles
    if(!is_jet( evt.ptcl(ptcl))) continue;
    const double pT = std::sqrt(evt.px(i, ptcl) * evt.px(i, ptcl) +
                                evt.py(i, ptcl) * evt.py(i, ptcl));
    // Check transverse momentum
    if (pT < cuts.pT_min) {
      evt.w(i) = 0.0;
      return;
    }
    evt.phi(i, ptcl) = std::atan2(evt.py(i, ptcl), evt.px(i, ptcl));
    if (evt.phi(i, ptcl) < 0.0) {
      evt.phi(i, ptcl) += 2.0 * M_PI;
    }
  }

  for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
    for (int other_ptcl {ptcl + 1}; other_ptcl < evt.n_ptcl(); other_ptcl++) {
      // only check dR between jets
      if(!( is_jet( evt.ptcl(ptcl)) && is_jet( evt.ptcl(other_ptcl)) ) continue;
      const double dy = evt.y(i, ptcl) - evt.y(i, other_ptcl);
      const double dphi = evt.phi(i, ptcl) - evt.phi(i, other_ptcl);
      const double dR = std::sqrt(dy * dy + dphi * dphi);
      if (dR < cuts.dR_min) {
        evt.w(i) = 0.0;
        return;
      }
    }
  }
}
DEFINE_CUDA_KERNEL_NARGS_1(cuts_kernel, const detail::Cuts_data&, cuts)

#endif
