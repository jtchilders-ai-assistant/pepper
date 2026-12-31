// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "event_cache_size.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

namespace {

/// All cached values are doubles.
constexpr std::size_t bytes_per_value {sizeof(double)};

/// Memory taken up by one separately allocated per-event vector, on top of
/// the values it stores: the vector object itself, which lives in the
/// enclosing vector, plus an estimate of the allocator's bookkeeping for the
/// block it points to.
constexpr std::size_t bytes_per_vector {sizeof(std::vector<double>) + 16};

/// Chunks of this order of magnitude keep the number of chunks manageable
/// for large data sets, while still fitting into HDF5's default chunk cache.
constexpr std::size_t target_chunk_bytes {1000000};

} // namespace

std::size_t cached_bytes_per_event(const Event_cache_layout& layout)
{
  std::size_t bytes {static_cast<std::size_t>(layout.n_event_values) *
                     bytes_per_value};
  if (layout.particles_output) {
    bytes += static_cast<std::size_t>(layout.n_ptcl) *
             static_cast<std::size_t>(layout.n_particle_values) *
             bytes_per_value;
  }
  if (layout.random_numbers_output) {
    // the random numbers, and the Jacobian accompanying them, which is stored
    // as a single value in a vector of its own
    bytes +=
        (static_cast<std::size_t>(layout.n_random_numbers) * bytes_per_value) +
        bytes_per_vector;
    bytes += bytes_per_value + bytes_per_vector;
  }
  return bytes;
}

std::size_t cache_size_in_events(std::size_t target_bytes,
                                 std::size_t bytes_per_event)
{
  if (target_bytes == 0)
    return 0;
  if (bytes_per_event == 0)
    return 1;
  return std::max<std::size_t>(1, target_bytes / bytes_per_event);
}

std::size_t cache_size_in_batches(std::size_t target_bytes,
                                  std::size_t bytes_per_event,
                                  double expected_events_per_batch)
{
  if (target_bytes == 0)
    return 0;
  // Fall back to a single event per batch if we have no usable expectation
  // value (which also catches NaN). This errs on the side of caching too
  // little, i.e. of flushing the cache more often than requested.
  if (!(expected_events_per_batch > 0.0))
    expected_events_per_batch = 1.0;
  const double bytes_per_batch {static_cast<double>(bytes_per_event) *
                                expected_events_per_batch};
  const double n_batches {
      std::floor(static_cast<double>(target_bytes) / bytes_per_batch)};
  if (!(n_batches > 1.0))
    return 1;
  // Cap at the largest representable size, which can only be hit for absurdly
  // small expectation values, and which is as good as unbounded anyway.
  constexpr double max_n_batches {
      static_cast<double>(std::numeric_limits<std::size_t>::max()) / 2.0};
  return static_cast<std::size_t>(std::min(n_batches, max_n_batches));
}

std::size_t chunk_size_in_rows(std::size_t bytes_per_row, std::size_t max_rows)
{
  if (bytes_per_row == 0)
    return 1;
  std::size_t n_rows {
      std::max<std::size_t>(1, target_chunk_bytes / bytes_per_row)};
  if (max_rows > 0)
    n_rows = std::min(n_rows, max_rows);
  return std::max<std::size_t>(1, n_rows);
}

std::string format_memory_size(std::size_t bytes)
{
  constexpr std::array<const char*, 5> units {"B", "kB", "MB", "GB", "TB"};
  std::size_t unit_idx {0};
  auto value = static_cast<double>(bytes);
  while (value >= 1000.0 && unit_idx + 1 < units.size()) {
    value /= 1000.0;
    unit_idx++;
  }
  std::ostringstream ss;
  if (unit_idx == 0) {
    // a plain number of bytes, which is always an integer
    ss << bytes << ' ' << units[unit_idx];
  }
  else {
    ss << std::fixed << std::setprecision(1) << value << ' ' << units[unit_idx];
  }
  return ss.str();
}
