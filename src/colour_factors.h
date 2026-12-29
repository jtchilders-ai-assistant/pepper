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

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class Flavour_process;
struct Settings;

class Colour_factors {

public:
  Colour_factors(const Flavour_process&, int n_perm, const Settings&);
  ~Colour_factors();
  Colour_factors(const Colour_factors&) = delete;
  Colour_factors& operator=(const Colour_factors&) = delete;
  Colour_factors(Colour_factors&&) noexcept;
  Colour_factors& operator=(Colour_factors&&) noexcept;

  const double* data() const { return d_factors; }
  const int* leading_factors_mask_data() const { return d_leading_factors_mask; }

private:
  std::vector<double> factors;
  double* d_factors {nullptr};
  std::size_t n_factors {0};
  std::vector<int> leading_factors_mask;
  int* d_leading_factors_mask {nullptr};
  std::size_t n_leading {0};
};

#endif
