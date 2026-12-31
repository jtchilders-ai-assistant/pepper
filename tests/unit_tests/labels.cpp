// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Christian Gütschow <chris.g@cern.ch>
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "pepper/lheh5/labels.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace LHEH5;
using namespace std;

DOCTEST_TEST_CASE("Labels File Keys") {
  const vector<string>& labels = hdf5_file_keys();
  DOCTEST_CHECK(labels.size() == 10);
}

DOCTEST_TEST_CASE("Labels Dataset Keys") {
  for (size_t i = 0; i < 2; ++i) {
    const vector<string>& labels = hdf5_datasets(bool(i));
    DOCTEST_CHECK(labels.size() == 7 + 3*i);
  }
}

DOCTEST_TEST_CASE("Labels Process Keys") {
  for (size_t i = 0; i < 2; ++i) {
    const vector<string>& labels = hdf5_process_keys(bool(i));
    DOCTEST_CHECK(labels.size() == 6 + i);
  }
}

DOCTEST_TEST_CASE("Labels Event Keys") {
  const vector<string>& labels = lhef_event_keys();
  DOCTEST_CHECK(labels.size() == 9);
}

DOCTEST_TEST_CASE("Labels Weight Keys") {
  const vector<string>& labels = pepper_weight_keys();
  DOCTEST_CHECK(labels.size() == 3);
}

DOCTEST_TEST_CASE("Labels Event Dataset Keys") {
  const vector<string>& labels = pepper_event_keys();
  const vector<string>& event_labels = lhef_event_keys();
  const vector<string>& weight_labels = pepper_weight_keys();
  DOCTEST_CHECK(labels.size() == event_labels.size() + weight_labels.size());
  DOCTEST_CHECK(equal(event_labels.begin(), event_labels.end(),
                      labels.begin()));
  DOCTEST_CHECK(equal(weight_labels.begin(), weight_labels.end(),
                      labels.begin() + event_labels.size()));
}

DOCTEST_TEST_CASE("Labels Particle Keys") {
  const vector<string>& labels = lhef_particle_keys();
  DOCTEST_CHECK(labels.size() == 13);
}

DOCTEST_TEST_CASE("Labels Random Number Keys") {
  const vector<string>& labels = random_number_keys();
  DOCTEST_CHECK(labels.size() == 3);
}

DOCTEST_TEST_CASE("Labels Cross-Section Keys") {
  const vector<string>& labels = cross_section_keys();
  DOCTEST_CHECK(labels.size() == 2);
}

DOCTEST_TEST_CASE("Labels Stats Keys") {
  const vector<string>& labels = stats_keys();
  DOCTEST_CHECK(labels.size() == 3);
}

