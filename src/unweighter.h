/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef UNWEIGHTER_H
#define UNWEIGHTER_H

class Event_handle;

struct Unweighter {

  Unweighter() {}
  void unweight(Event_handle&) const;
  bool enabled() const { return w_max > 0.0; }

  // For a negative or zero w_max, unweight() does nothing.
  double w_max {-1.0};
};

#endif
