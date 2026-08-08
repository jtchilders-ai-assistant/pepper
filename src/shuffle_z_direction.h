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

// Randomly flip the z direction of all momenta to symmetrise the initial
// state. If `should_flip` is false, the random numbers are still drawn, but no
// momenta are flipped. This is needed when the momenta have already been
// symmetrised (e.g. because they were read back in from an event file), where
// we still want to keep the random-number sequence in sync with the run that
// produced them.
void shuffle_z_direction_n(Event_handle& evt, Rng& rng, int n,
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

#endif
