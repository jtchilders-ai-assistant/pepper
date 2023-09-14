#ifndef PEPPER_SHUFFLE_Z_DIRECTION_H
#define PEPPER_SHUFFLE_Z_DIRECTION_H

#include "event_data.h"
#include "rng.h"

inline void shuffle_z_direction_n(Event_data& evt, Rng& rng, int n)
{
  for (int i {0}; i < n; ++i) {
    if (evt.w(i) == 0)
      continue;
    if (rng.d() < 0.5) {
      for (int p {0}; p < evt.n_ptcl(); p++) {
        evt.pz(i, p) *= -1.0;
        // Uncommenting the following line would make this into a 180° rotation
        // about the y axis; however, this should only be relevant for
        // polarised beams. We currently do not support this anyway.
        // evt.px(i, p) *= -1.0;
      }
    }
  }
}

#endif
