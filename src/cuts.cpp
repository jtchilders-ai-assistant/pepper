#include "cuts.h"
#include "event_data.h"

int Cuts::apply(Event_data& evt) const
{
  // TODO: Use the new Four_vector class and only fill momentum at the end, to
  // clean up the code.
  int n_passed {0};
  const int batch_size = evt.batch_size();
  for (int i {0}; i < batch_size; ++i) {
    // Check (pseudo-)rapidity, which are the same in the massless case we
    // consider here
    for (int ptcl {2}; ptcl < n_ptcl; ptcl++) {
      y[ptcl - 2] = 0.5 * std::log((evt.e(i, ptcl) + evt.pz(i, ptcl)) /
                                   (evt.e(i, ptcl) - evt.pz(i, ptcl)));
      if (y[ptcl - 2] > nu_max) {
        evt.w(i) = 0.0;
        goto next_event;
      }
    }

    for (int ptcl {2}; ptcl < n_ptcl; ptcl++) {
      const double pT = std::sqrt(evt.px(i, ptcl) * evt.px(i, ptcl) +
                                  evt.py(i, ptcl) * evt.py(i, ptcl));
      // Check transverse momentum
      if (pT < pT_min) {
        evt.w(i) = 0.0;
        goto next_event;
      }
      phi[ptcl - 2] = std::atan2(evt.py(i, ptcl), evt.px(i, ptcl));
      if (phi[ptcl - 2] < 0.0) {
        phi[ptcl - 2] += 2.0 * M_PI;
      }
    }

    for (int ptcl {2}; ptcl < n_ptcl; ptcl++) {
      for (int other_ptcl {ptcl + 1}; other_ptcl < n_ptcl; other_ptcl++) {
        const double dy = y[ptcl - 2] - y[other_ptcl - 2];
        const double dphi = phi[ptcl - 2] - phi[other_ptcl - 2];
        const double dR = std::sqrt(dy * dy + dphi * dphi);
        if (dR < dR_min) {
          evt.w(i) = 0.0;
          goto next_event;
        }
      }
    }
    n_passed++;
  next_event:;
  }
  return n_passed;
}
