/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2024 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_LIBRARY_EXAMPLE_REFERENCE_RESULT_H
#define PEPPER_LIBRARY_EXAMPLE_REFERENCE_RESULT_H

#include <pepper/vec4.h>

#include <map>
#include <vector>

// example phase space points
const std::vector<std::vector<Pepper::Vec4>> phase_space_points {
  {
    {7000, 0, 0, 7000},
    {7000, 0, 0, -7000},
    {6999.99999999996271,  5889.16289634903751,  1312.21386630352526,  3549.06398214329283},
    {6999.9999999999809,  -5889.16289634900113, -1312.21386630352208, -3549.06398214331102}
  },
  {
    {7000, 0, 0, 7000},
    {7000, 0, 0, -7000},
    {7000, -1113.78420770327079, -5691.41954312666257, -3920.10565199290022},
    {7000,  1113.78420770327079,  5691.41954312665803,  3920.10565199290068}
  },
};

// reference |ME|^2 results for the above phase-space points, calculated with
// Comix
const std::map<std::string, std::vector<double>> me2_results_comix {
  {"d u  -> d u", {25.21538433095478, 1.683950232971565}},
  {"d d* -> u u*", {0.6142237962480158, 0.641859476396982}},
  {"d u  -> d u", {25.21538433095478, 1.683950232971565}},
  {"d u* -> d u*", {25.21538433095478, 1.683950232971565}},
  {"d d  -> d d", {11.76675747320042, 15.1823994058852}},
  {"d d* -> d d*", {27.33023553875784, 2.366232540493232}},
  {"d d* -> g g", {2.566638395746051, 3.061797517938494}},
  {"g g  -> d d*", {0.7218670488035805, 0.861130551920203}},
  {"g d  -> g d", {58.76789594200876, 8.446025714235159}},
  {"g g  -> g g", {77.42359737943518, 95.51685246612145}},
};

#endif
