// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "src/event_pool.h"
#include "tests.h"

#include <cmath>
#include <map>

DOCTEST_TEST_CASE("Event pool distributes all events over batches and blocks")
{
  // the last block of each batch only has space for 4 events
  Event_pool pool {100, 32, 1};
  pool.fill(1234, {0.5, 0.0, 0.5}, {{0.9, 0.1}, {1.0}, {0.2, 0.0, 0.8}});
  long n {0};
  while (!pool.empty()) {
    const Event_pool::Batch& batch {pool.pop()};
    DOCTEST_CHECK(batch.process != 1);
    DOCTEST_REQUIRE(batch.n_events.size() == 4);
    DOCTEST_REQUIRE(batch.helicities.size() == 4);
    for (int b {0}; b < 4; ++b) {
      DOCTEST_CHECK(batch.n_events[b] <= (b == 3 ? 4 : 32));
      if (batch.process == 2 && batch.n_events[b] > 0)
        DOCTEST_CHECK(batch.helicities[b] != 1);
    }
    n += batch.n_trials();
  }
  DOCTEST_CHECK(n == 1234);
}

DOCTEST_TEST_CASE("Event pool counts have the moments of independent events")
{
  const std::vector<double> p {0.7, 0.3};
  const std::vector<std::vector<double>> a {{0.25, 0.75}, {0.6, 0.4}};
  const int n_pools {20000}, n {200};
  Event_pool pool {64, 32, 2};
  std::map<std::pair<int, int>, std::pair<double, double>> sums;
  for (int i {0}; i < n_pools; ++i) {
    pool.fill(n, p, a);
    std::map<std::pair<int, int>, long> counts;
    while (!pool.empty()) {
      const Event_pool::Batch& batch {pool.pop()};
      for (size_t b {0}; b < batch.n_events.size(); ++b)
        counts[{batch.process, batch.helicities[b]}] += batch.n_events[b];
    }
    for (const auto& [cell, c] : counts) {
      sums[cell].first += c;
      sums[cell].second += double(c) * c;
    }
  }
  for (int i {0}; i < 2; ++i) {
    for (int h {0}; h < 2; ++h) {
      const double q {p[i] * a[i][h]};
      const double mean {sums[{i, h}].first / n_pools};
      const double var {sums[{i, h}].second / n_pools - mean * mean};
      DOCTEST_CHECK(mean == doctest::Approx(n * q).epsilon(0.01));
      DOCTEST_CHECK(var == doctest::Approx(n * q * (1 - q)).epsilon(0.05));
    }
  }
}
