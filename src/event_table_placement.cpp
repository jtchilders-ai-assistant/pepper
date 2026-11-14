// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "event_table_placement.h"
#include "print.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

L1_data_cache host_l1_data_cache()
{
  long line_size {0};
#if defined(_SC_LEVEL1_DCACHE_LINESIZE)
  line_size = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
#elif defined(__APPLE__)
  std::size_t length {sizeof(line_size)};
  sysctlbyname("hw.cachelinesize", &line_size, &length, nullptr, 0);
#endif
  // Unknown (0 or -1) or not a power of two: assume 64 bytes, the line size
  // of x86 and most Arm CPUs.
  if (line_size < 8 || (line_size & (line_size - 1)) != 0)
    line_size = 64;
  // Plan for at most 256 sets, as the cost grows with their square.
  const long n_sets {std::clamp(sysconf(_SC_PAGESIZE) / line_size, 1L, 256L)};
  return {int(line_size), int(n_sets)};
}

std::size_t host_huge_page_size()
{
  std::size_t size {0};
#ifdef MADV_HUGEPAGE
  // The files are missing without transparent huge pages. In mode never,
  // the advice has no effect.
  std::string mode;
  std::getline(std::ifstream {"/sys/kernel/mm/transparent_hugepage/enabled"},
               mode);
  if (mode.find("[never]") == std::string::npos)
    std::ifstream {"/sys/kernel/mm/transparent_hugepage/hpage_pmd_size"} >>
        size;
#endif
  // Larger ones (512 MiB on arm64 with 64 KiB pages) would waste memory.
  return size <= (std::size_t {2} << 20) ? size : 0;
}

bool advise_huge_pages([[maybe_unused]] void* address,
                       [[maybe_unused]] std::size_t n_bytes)
{
#ifdef MADV_HUGEPAGE
  if (madvise(address, n_bytes, MADV_HUGEPAGE) == 0)
    return true;
  WARN_ONCE("Event tables are not backed by huge pages: madvise failed (",
            std::strerror(errno), ").");
  return false;
#else
  throw std::logic_error("advise_huge_pages: no transparent huge pages");
#endif
}

int max_lines_per_set(int n_rows, const std::vector<int>& n_columns,
                      const std::vector<std::size_t>& offsets,
                      const L1_data_cache& cache)
{
  const std::size_t doubles_per_line {cache.line_size / sizeof(double)};
  std::vector<int> lines(cache.n_sets, 0);
  for (std::size_t t {0}; t < n_columns.size(); ++t)
    for (std::size_t c {0}; c < std::size_t(n_columns[t]); ++c)
      ++lines[(offsets[t] + c * n_rows) / doubles_per_line % cache.n_sets];
  return *std::max_element(lines.begin(), lines.end());
}

Event_table_placement
plan_event_table_placement(int n_events, const std::vector<int>& n_columns,
                           const L1_data_cache& cache)
{
  const int doubles_per_line {cache.line_size / int(sizeof(double))};
  const std::size_t period {std::size_t(doubles_per_line) * cache.n_sets};
  // Rows are a multiple of this, so columns start at cache lines and SIMD
  // groups of up to 8 events stay in bounds.
  const int row_multiple {std::max(8, doubles_per_line)};
  const int min_rows {(std::max(n_events, 1) + row_multiple - 1) /
                      row_multiple * row_multiple};
  // An even spread over the sets is the best possible.
  const int n_lines {std::accumulate(n_columns.begin(), n_columns.end(), 0)};
  const int ideal {(n_lines + cache.n_sets - 1) / cache.n_sets};

  // Try the n_sets smallest row counts and all staggers, where table t starts
  // in set t * stagger, and keep the first plan with the fewest lines per set.
  Event_table_placement best {};
  int best_lines {n_lines + 1};
  for (int i {0}; i < cache.n_sets && best_lines > ideal; ++i) {
    for (int stagger {0}; stagger < cache.n_sets && best_lines > ideal;
         ++stagger) {
      Event_table_placement plan {min_rows + i * row_multiple, {}, 0};
      for (std::size_t t {0}; t < n_columns.size(); ++t) {
        // The first offset in the table's set at or after the previous table.
        const std::size_t start {t * stagger % cache.n_sets * doubles_per_line};
        plan.offsets.push_back(plan.size +
                               (start + period - plan.size % period) % period);
        plan.size =
            plan.offsets.back() + std::size_t(plan.n_rows) * n_columns[t];
      }
      const int lines {
          max_lines_per_set(plan.n_rows, n_columns, plan.offsets, cache)};
      if (lines < best_lines) {
        best_lines = lines;
        best = std::move(plan);
      }
    }
  }
  return best;
}
