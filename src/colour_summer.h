/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2026 Max Knobbe
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef BG_COLOUR_SUMMER_H
#define BG_COLOUR_SUMMER_H

#include "colour_factors.h"

#include <string>

class Event_handle;
class Flavour_process;
struct Helicity_settings;

class Colour_summer {
public:
  Colour_summer(const Flavour_process&, int _n_perm, const Settings&,
                const std::string& process_temp,
                const std::string& process_logs);

  void reset_me2(const Event_handle& evt) const;
  void update_me2(const Event_handle& evt, const Helicity_settings& hel_settings,
                  double prefactor) const;

  // add the |ME_j|^2 of the current helicity configuration to the
  // leading-colour weights, where j enumerates the permutations
  void update_leading_colour_weights(const Event_handle&,
                                     const Helicity_settings&) const;

  // select a permutation according to the relative size of the
  // helicity-summed leading-colour weights
  void select_leading_colour_configuration(const Event_handle&) const;

private:
  int n_perm;
  Colour_factors cf;
};

#endif
