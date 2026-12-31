/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SHUFFLE_Z_DIRECTION_H
#define PEPPER_SHUFFLE_Z_DIRECTION_H

#include "event_handle.h"
#include "rng.h"

#include <array>

// Randomly flip the z direction of all momenta to symmetrise the initial
// state. If `should_flip` is false, the random numbers are still drawn, but no
// momenta are flipped. This is needed when the momenta have already been
// symmetrised (e.g. because they were read back in from an event file), where
// we still want to keep the random-number sequence in sync with the run that
// produced them.
inline void shuffle_z_direction_n(Event_handle& evt, Rng& rng, int n,
                                  bool should_flip = true)
{
  for (int i {0}; i < n; ++i) {
    if (evt.h.w(i) == 0)
      continue;
    if (rng.d() < 0.5 && should_flip) {
      for (int p {0}; p < evt.h.n_ptcl; p++) {
        evt.h.pz(i, p) =  evt.h.pz(i, p) * -1.0;
        // Uncommenting the following line would make this into a 180° rotation
        // about the y axis; however, this should only be relevant for
        // polarised beams. We currently do not support this anyway.
        // evt.px(i, p) *= -1.0;
      }
    }
  }
}

// The indices of the incoming partons of an event, in the order of the beams.
// By convention, the first beam moves in the positive z direction, and the
// second one in the negative z direction. Hence, this differs between events
// that have been mirrored by shuffle_z_direction_n() and those that have not.
// Event writers should use this to associate the incoming partons with the
// beams.
inline std::array<int, 2> partons_in_beam_order(const Event_handle& evt, int i)
{
  // the momenta of incoming partons are stored with a negative sign
  if (evt.h.pz(i, 0) < 0.0)
    return {0, 1};
  return {1, 0};
}

#endif
