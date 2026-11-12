// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "doctest.h"

#include "src/event_table_placement.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {

// 64-byte lines and 64 sets per 4 KiB page, as on all current x86 CPUs.
constexpr L1_data_cache x86 {64, 64};

// The tables of SIMD builds for n_ptcl particles with summed helicities: four
// momentum tables and eight current tables (real and imaginary parts of four
// components).
std::vector<int> table_columns(int n_ptcl)
{
  const int n_internal {n_ptcl * (n_ptcl - 1) / 2};
  std::vector<int> columns(4, n_internal + n_ptcl);
  columns.insert(columns.end(), 8, n_internal + 2 * n_ptcl);
  return columns;
}

} // namespace

DOCTEST_TEST_CASE("Event table placement spreads lines evenly over the sets")
{
  // x86, 128-byte lines with 16 KiB pages (e.g. Apple M-series), and caches
  // with more or fewer sets per page than x86.
  for (const L1_data_cache cache :
       {x86, L1_data_cache {128, 128}, L1_data_cache {64, 256},
        L1_data_cache {32, 64}}) {
    const int doubles_per_line {cache.line_size / 8};
    const int row_multiple {std::max(8, doubles_per_line)};
    for (int n_ptcl {4}; n_ptcl <= 8; ++n_ptcl) {
      const std::vector<int> columns {table_columns(n_ptcl)};
      const int n_lines {std::accumulate(columns.begin(), columns.end(), 0)};
      for (const int n_events : {1, 3, 100, 1000, 1024, 4096, 9216}) {
        DOCTEST_INFO(cache.line_size, "-byte lines, ", cache.n_sets, " sets, ",
                     n_ptcl, " particles, ", n_events, " events");
        const Event_table_placement plan {
            plan_event_table_placement(n_events, columns, cache)};

        DOCTEST_CHECK(
            max_lines_per_set(plan.n_rows, columns, plan.offsets, cache) ==
            (n_lines + cache.n_sets - 1) / cache.n_sets);

        // At most one row multiple more than rounding up needs.
        DOCTEST_CHECK(plan.n_rows % row_multiple == 0);
        DOCTEST_CHECK(plan.n_rows >= n_events);
        DOCTEST_CHECK(plan.n_rows < n_events + 2 * row_multiple);

        // Tables are line-aligned, in order, and do not overlap.
        DOCTEST_REQUIRE(plan.offsets.size() == columns.size());
        std::size_t end {0};
        for (std::size_t t {0}; t < columns.size(); ++t) {
          DOCTEST_CHECK(plan.offsets[t] % doubles_per_line == 0);
          DOCTEST_CHECK(plan.offsets[t] >= end);
          end = plan.offsets[t] + std::size_t(plan.n_rows) * columns[t];
        }
        DOCTEST_CHECK(plan.size == end);
      }
    }
  }
}

DOCTEST_TEST_CASE("Unplaced event tables pile up in few sets")
{
  // All tables start at a page boundary, 1024 rows per column: every column
  // of every table falls into the same set.
  const std::vector<int> columns {table_columns(6)};
  const std::vector<std::size_t> aligned(columns.size(), 0);
  DOCTEST_CHECK(max_lines_per_set(1024, columns, aligned, x86) ==
                std::accumulate(columns.begin(), columns.end(), 0));
}

DOCTEST_TEST_CASE("The host's L1 data cache is usable for the placement")
{
  const L1_data_cache host {host_l1_data_cache()};
  DOCTEST_CHECK(host.line_size >= 8);
  DOCTEST_CHECK(host.line_size % 8 == 0);
  DOCTEST_CHECK(host.n_sets >= 1);
  DOCTEST_CHECK(host.n_sets <= 256);
}

DOCTEST_TEST_CASE("The host's huge pages can be advised")
{
  const std::size_t size {host_huge_page_size()};
  if (size == 0)
    return;
  DOCTEST_CHECK((size & (size - 1)) == 0);
  std::vector<char> memory(2 * size);
  const std::uintptr_t start {reinterpret_cast<std::uintptr_t>(memory.data())};
  DOCTEST_CHECK(advise_huge_pages(
      reinterpret_cast<void*>((start + size - 1) / size * size), size));
}
