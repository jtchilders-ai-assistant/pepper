#ifndef BG2_CUTS_KERNEL_H
#define BG2_CUTS_KERNEL_H

#include "cuda_utilities.h"
#include "cuts.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"
#include <cmath>

CUDA_CALLABLE
inline void cuts_kernel(KERNEL_EVT_DATA_T& evt, int i, const detail::Cuts_data& cuts)
{
  evt.w(i) = 1.0;
  // Check (pseudo-)rapidity, which are the same in the massless case we
  // consider here
  for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
    evt.y(i, ptcl) = 0.5 * std::log((evt.e(i, ptcl) + evt.pz(i, ptcl)) /
                                 (evt.e(i, ptcl) - evt.pz(i, ptcl)));
    if (std::abs(evt.y(i, ptcl)) > cuts.nu_max) {
      evt.w(i) = 0.0;
      return;
    }
  }

  for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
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
