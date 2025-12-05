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

#include "Kokkos_Core.hpp"

class Event_handle;

struct Cuts {
  Cuts(const Cuts_settings&);
  ~Cuts();

  void fill(Event_handle&) const;

  void reset_diagnostics() const { kernel_duration = 0.0; }

private:
  Kokkos::View<Cuts_settings> d_data;
  Kokkos::View<Cuts_settings, Kokkos::HostSpace> h_data;

  mutable double kernel_duration {0};
};

#endif
