#include "cuts.h"
#include "event_data.h"

int Cuts::fill(Event_data& evt) const
{
  int n_passed {0};
  const int batch_size = evt.batch_size();
  for (int i {0}; i < batch_size; ++i) {
    evt.w(i) = 1.0;
    // Check (pseudo-)rapidity, which are the same in the massless case we
    // consider here
    for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
      evt.y(i, ptcl) = 0.5 * std::log((evt.e(i, ptcl) + evt.pz(i, ptcl)) /
                                   (evt.e(i, ptcl) - evt.pz(i, ptcl)));
      if (std::abs(evt.y(i, ptcl)) > nu_max) {
        evt.w(i) = 0.0;
        goto next_event;
      }
    }

    for (int ptcl {2}; ptcl < evt.n_ptcl(); ptcl++) {
      const double pT = std::sqrt(evt.px(i, ptcl) * evt.px(i, ptcl) +
                                  evt.py(i, ptcl) * evt.py(i, ptcl));
      // Check transverse momentum
      if (pT < pT_min) {
        evt.w(i) = 0.0;
        goto next_event;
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
