/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_FILL_LEADING_COLOUR_INFORMATION_H
#define PEPPER_FILL_LEADING_COLOUR_INFORMATION_H

#include "event_handle.h"
#include "process.h"

#include <utility>
#include <vector>

// Leading-colour flow (all-outgoing convention) of a flavour channel. Colour is
// flavour blind, so a relabelled channel has the flow of its base; a charge-
// conjugated channel has colour and anticolour exchanged on every leg.
inline void fill_leading_colour_flow(const Flavour_process& flav_proc,
                                     const Permutations& permutations,
                                     int flav_channel, int qcd_perm_idx,
                                     std::vector<int>& colours,
                                     std::vector<int>& anticolours)
{
  const std::vector<int> perm {permutations.qcd_permutation(qcd_perm_idx)};

  // cycle through particles and assign leading colour information
  // "To avoid confusion it is recommended that integer tags larger than
  // MAXNUP (i.e. 500) are used. The actual value of the tag has no meaning
  // beyond distinguishing the lines in a given process." [hep-ph/0109068v1]
  int last_colour {-1};
  for (int p {0}, current_colour {500}; p < flav_proc.n_ptcl(); ++p) {
    const int permuted_p {perm[p]};
    const Ptcl_num ptcl {flav_proc.particle_all_outgoing(permuted_p)};
    if (is_quark(ptcl)) {
      if (is_antiparticle(ptcl)) {
        colours[permuted_p] = 0;
        ++current_colour;
        anticolours[permuted_p] = current_colour;
        last_colour = current_colour;
      }
      else {
        anticolours[permuted_p] = 0;
        if (last_colour > 0) {
          colours[permuted_p] = last_colour;
        }
      }
    } else if (ptcl == GLUON) {
      ++current_colour;
      anticolours[permuted_p] = current_colour;
      colours[permuted_p] = last_colour;
      last_colour = current_colour;
    }
    else {
      colours[permuted_p] = 0;
      anticolours[permuted_p] = 0;
    }
  }
  colours[perm[0]] = last_colour;

  if (flav_proc.is_charge_conjugated(flav_channel))
    std::swap(colours, anticolours);
}

inline void fill_leading_colour_information(const Event_handle& evt, int i,
                                            const Process& proc,
                                            std::vector<int>& colours,
                                            std::vector<int>& anticolours)
{
  if (evt.h.w(i) == 0)
    return;
  fill_leading_colour_flow(proc.flavour_process(evt.event_proc_idx(i)),
                           proc.permutations(evt.event_proc_idx(i)),
                           evt.h.flav_channels(i), evt.h.active_lc_conf_idx(i),
                           colours, anticolours);
}

#endif
