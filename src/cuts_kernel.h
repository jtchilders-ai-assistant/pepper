#ifndef PEPPER_CUTS_KERNEL_H
#define PEPPER_CUTS_KERNEL_H

#include "cuda_utilities.h"
#include "cuts.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"
#include "sm.h"
#include <cmath>

CUDA_CALLABLE
inline void cuts_kernel(KERNEL_EVT_DATA_T& evt, int i,
                        const detail::Cuts_data& cuts)
{
  evt.w(i) = 1.0;

  // check if momentum is valid
  // TODO: We must check with the Apes authors, if we should discard such
  // points, or count them as zeros (as we do here).
  if (std::isnan(evt.e(i, 0))) {
    evt.w(i) = 0.0;
    return;
  }
  // check if invariant masses of incoming partons is "small" enough
  double m2 = evt.e(i, 0) * evt.e(i, 1) - evt.px(i, 0) * evt.px(i, 1) -
              evt.py(i, 0) * evt.py(i, 1) - evt.pz(i, 0) * evt.pz(i, 1);
  if ((m2 > cuts.e_cms * cuts.e_cms) ||
      (-evt.e(i, 0) > cuts.e_cms / 2. || -evt.e(i, 1) > cuts.e_cms / 2.)) {
    evt.w(i) = 0.0;
    return;
  }

  // check (pseudo-)rapidity, which are the same in the massless case we
  // consider here
  for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
    // Do not require this for non-jet particles. Note that this means that we
    // never calculate y (and phi below) for non-jet particles, so we need to
    // amend here (and below) as soon as we add additional lepton cuts beyond
    // the invariant mass cut below.
    if (!is_jet(evt.ptcl(ptcl)))
      continue;
    evt.y(i, ptcl) = 0.5 * std::log((evt.e(i, ptcl) + evt.pz(i, ptcl)) /
                                 (evt.e(i, ptcl) - evt.pz(i, ptcl)));
    if (std::abs(evt.y(i, ptcl)) > cuts.nu_max) {
      evt.w(i) = 0.0;
      return;
    }
  }

  for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
    // do not require this for non-jet particles
    if (!is_jet(evt.ptcl(ptcl)))
      continue;
    const double pT = std::sqrt(evt.px(i, ptcl) * evt.px(i, ptcl) +
                                evt.py(i, ptcl) * evt.py(i, ptcl));
    // check transverse momentum
    if (pT < cuts.pT_min) {
      evt.w(i) = 0.0;
      return;
    }
    evt.phi(i, ptcl) = std::atan2(evt.py(i, ptcl), evt.px(i, ptcl));
    if (evt.phi(i, ptcl) < 0.0) {
      evt.phi(i, ptcl) += 2.0 * M_PI;
    }
  }

  // check dR cuts between massless qcd particles
  for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
    for (int other_ptcl {ptcl + 1}; other_ptcl < evt.n_ptcl(); other_ptcl++) {
      // only check dR between jets
      if (!(is_jet(evt.ptcl(ptcl)) && is_jet(evt.ptcl(other_ptcl))))
        continue;
      const double dy = evt.y(i, ptcl) - evt.y(i, other_ptcl);
      const double dphi = evt.phi(i, ptcl) - evt.phi(i, other_ptcl);
      const double dR = std::sqrt(dy * dy + dphi * dphi);
      if (dR < cuts.dR_min) {
        evt.w(i) = 0.0;
        return;
      }
    }
  }

  // if necessary, check invariant mass of ew-gauge boson
  int i1 {-1};
  int i2 {-1};
  for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
    const auto _ptcl = evt.ptcl(ptcl);
    if (!is_lepton(_ptcl))
      continue;
    if (i1 == -1)
      i1 = ptcl;
    else
      i2 = ptcl;
  }

  if (i1 != -1 && i2 != -1) {
    double llm2 {0};
    llm2 += pow(evt.e (i, i1) + evt.e (i, i2),2);
    llm2 -= pow(evt.px(i, i1) + evt.px(i, i2),2);
    llm2 -= pow(evt.py(i, i1) + evt.py(i, i2),2);
    llm2 -= pow(evt.pz(i, i1) + evt.pz(i, i2),2);
    double llm = sqrt(llm2);
    if (llm < cuts.ll_m_min || cuts.ll_m_max < llm) {
      evt.w(i) = 0.0;
      return;
    }
  }
}
DEFINE_CUDA_KERNEL_NARGS_1(cuts_kernel, const detail::Cuts_data&, cuts)

#endif
