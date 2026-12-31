/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_LIBRARY_EXAMPLE_UTILITIES_H
#define PEPPER_LIBRARY_EXAMPLE_UTILITIES_H

#include <cstdlib>

// This code is adapted from (also see the discussion therein):
// https://randomascii.wordpress.com/2012/02/25/comparing-floating-point-numbers-2012-edition
template <typename T>
bool almost_equal(T a, T b, T max_diff = 1e-16, T max_rel_diff = 1e-12)
{
  // Check if the numbers are really close -- needed
  // when comparing numbers near zero.
  T diff = std::abs(a - b);
  if (diff <= max_diff)
    return true;

  a = std::abs(a);
  b = std::abs(b);
  T largest = (b > a) ? b : a;

  return static_cast<bool>(diff <= largest * max_rel_diff);
}

#endif
