/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_COLOUR_FACTORS_H
#define PEPPER_COLOUR_FACTORS_H

#include "Kokkos_Core.hpp"
#include <memory>
#include <string>
#include <vector>

class Flavour_process;
struct Settings;

class Colour_factors {

public:
  Colour_factors(const Flavour_process&, int n_perm, const Settings&,
                 const std::string& process_temp,
                 const std::string& process_logs);
  const Kokkos::View<double*>& data() const;
  const Kokkos::View<int*>& leading_factors_mask_data() const;

private:
  std::vector<double> factors;
  Kokkos::View<double*> d_factors;
  std::vector<int> leading_factors_mask;
  Kokkos::View<int*> d_leading_factors_mask;
};

#endif
