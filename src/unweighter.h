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

#ifndef UNWEIGHTER_H
#define UNWEIGHTER_H

class Event_handle;

struct Unweighter {

  Unweighter() {}
  void unweight(Event_handle&) const;
  // Native SYCL fused tail: apply the final phase-space/ME2 weight, then
  // unweight if enabled, and reduce sum/sum2/nonzero in one launch.
  void finalize_weights_and_sums(Event_handle&, double& sum, double& sum2,
                                 int& n_nonzero) const;
  bool enabled() const { return w_max > 0.0; }

  // For a negative or zero w_max, unweight() does nothing.
  double w_max {-1.0};
};

#endif
