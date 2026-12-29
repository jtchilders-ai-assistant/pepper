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

#ifndef PEPPER_CUTS_H
#define PEPPER_CUTS_H

#include "settings.h"

class Event_handle;

struct Cuts {
  Cuts(const Cuts_settings&);
  ~Cuts();

  void fill(Event_handle&) const;
  // Native SYCL fast path: apply cuts and return the number of events with
  // w != 0 using the same kernel launch. On non-SYCL builds this falls back
  // to fill() followed by Event_handle::n_nonzero().
  int fill_and_count(Event_handle&) const;

  // Enqueue-only variant of fill_and_count() for the native SYCL path. The
  // exact post-cut count is read later with deferred_n_nonzero(), after a
  // blocking queue operation. On non-native builds this remains synchronous
  // and deferred_n_nonzero() simply returns the stored count.
  void fill_and_count_async(Event_handle&) const;
  int deferred_n_nonzero() const;

  void reset_diagnostics() const { kernel_duration = 0.0; }

private:
  // Plain host-side copy of the cut parameters. The native SYCL path reads it
  // directly on the host; the Kokkos fallback (non-SYCL builds) packs it into
  // a temporary device view at call time.
  Cuts_settings settings_ {};

  mutable double kernel_duration {0};
  mutable int deferred_n_nonzero_ {0};
};

#endif
