// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/event_cache_size.h"

#include <limits>
#include <string>
#include <vector>

namespace {

constexpr std::size_t bytes_per_value {8};
constexpr std::size_t n_event_values {12};
constexpr std::size_t n_particle_values {13};
constexpr std::size_t n_ptcl {4};
constexpr std::size_t n_random_numbers {6};

// Each event's random numbers, and its Jacobian, live in a vector of their
// own, so they come with the corresponding allocation overhead.
constexpr std::size_t vector_overhead {sizeof(std::vector<double>) + 16};

constexpr std::size_t event_bytes {n_event_values * bytes_per_value};
constexpr std::size_t particle_bytes {n_ptcl * n_particle_values *
                                      bytes_per_value};
constexpr std::size_t random_number_bytes {
    (n_random_numbers * bytes_per_value) + vector_overhead};
constexpr std::size_t jacobian_bytes {bytes_per_value + vector_overhead};

// A 2 -> 2 process writing out particles, but no random numbers.
Event_cache_layout minimal_layout()
{
  return Event_cache_layout {static_cast<int>(n_event_values),
                             static_cast<int>(n_particle_values),
                             static_cast<int>(n_ptcl),
                             static_cast<int>(n_random_numbers),
                             true,
                             false};
}

} // namespace

DOCTEST_TEST_CASE("cached bytes per event")
{
  Event_cache_layout layout {minimal_layout()};

  // the event values, plus the particle values of each particle
  DOCTEST_CHECK(cached_bytes_per_event(layout) == event_bytes + particle_bytes);

  // the particle values do not contribute when they are not cached
  layout.particles_output = false;
  DOCTEST_CHECK(cached_bytes_per_event(layout) == event_bytes);

  // the random numbers and their Jacobian are cached in vectors of their own
  layout.particles_output = true;
  layout.random_numbers_output = true;
  DOCTEST_CHECK(cached_bytes_per_event(layout) == event_bytes + particle_bytes +
                                                      random_number_bytes +
                                                      jacobian_bytes);

  // an event of a process without any particles and random numbers still
  // takes up the event values themselves, and the empty vectors holding the
  // random numbers and the Jacobian
  layout.n_ptcl = 0;
  layout.n_random_numbers = 0;
  DOCTEST_CHECK(cached_bytes_per_event(layout) ==
                event_bytes + 2 * (vector_overhead) + bytes_per_value);
}

DOCTEST_TEST_CASE("cache size in events")
{
  // a zero target means an unbounded cache
  DOCTEST_CHECK(cache_size_in_events(0, 100) == 0);

  DOCTEST_CHECK(cache_size_in_events(1000, 100) == 10);

  // the target is not exceeded, i.e. the number of events is rounded down
  DOCTEST_CHECK(cache_size_in_events(1099, 100) == 10);

  // at least one event is always cached, even if it exceeds the target
  DOCTEST_CHECK(cache_size_in_events(1, 100) == 1);
  DOCTEST_CHECK(cache_size_in_events(1000, 0) == 1);

  // a realistic case: a 64 MB cache of 2 -> 2 events with particle output
  DOCTEST_CHECK(
      cache_size_in_events(64000000,
                           cached_bytes_per_event(minimal_layout())) == 125000);
}

DOCTEST_TEST_CASE("cache size in batches")
{
  // a zero target means an unbounded cache
  DOCTEST_CHECK(cache_size_in_batches(0, 100, 10.0) == 0);

  // ten events per batch, i.e. 1000 bytes per batch
  DOCTEST_CHECK(cache_size_in_batches(10000, 100, 10.0) == 10);

  // the target is not exceeded, i.e. the number of batches is rounded down
  DOCTEST_CHECK(cache_size_in_batches(10999, 100, 10.0) == 10);

  // batches contributing less than one event each are handled, and are in fact
  // the reason why we need a batch-based cache size in the first place
  DOCTEST_CHECK(cache_size_in_batches(10000, 100, 0.1) == 1000);

  // at least one batch is always cached, even if it exceeds the target
  DOCTEST_CHECK(cache_size_in_batches(100, 100, 10.0) == 1);
  DOCTEST_CHECK(cache_size_in_batches(10000, 100, 1e9) == 1);

  // a missing or nonsensical expectation value falls back to a single event
  // per batch, instead of dividing by zero
  DOCTEST_CHECK(cache_size_in_batches(10000, 100, 0.0) == 100);
  DOCTEST_CHECK(cache_size_in_batches(10000, 100, -1.0) == 100);
  DOCTEST_CHECK(
      cache_size_in_batches(10000, 100,
                            std::numeric_limits<double>::quiet_NaN()) == 100);

  // an absurdly small expectation value does not overflow
  DOCTEST_CHECK(cache_size_in_batches(std::numeric_limits<std::size_t>::max(),
                                      100, 1e-300) <
                std::numeric_limits<std::size_t>::max());
}

DOCTEST_TEST_CASE("chunk size in rows")
{
  // rows of 100 bytes give 10000 rows per megabyte
  DOCTEST_CHECK(chunk_size_in_rows(100) == 10000);

  // the chunk never covers more rows than are written in one go
  DOCTEST_CHECK(chunk_size_in_rows(100, 500) == 500);
  DOCTEST_CHECK(chunk_size_in_rows(100, 50000) == 10000);

  // a missing cap means that the chunk size is not capped
  DOCTEST_CHECK(chunk_size_in_rows(100, 0) == 10000);

  // there is always at least one row per chunk, even for huge rows
  DOCTEST_CHECK(chunk_size_in_rows(100000000) == 1);
  DOCTEST_CHECK(chunk_size_in_rows(100, 0) > 0);
  DOCTEST_CHECK(chunk_size_in_rows(0) == 1);
}

DOCTEST_TEST_CASE("memory size formatting")
{
  DOCTEST_CHECK(format_memory_size(0) == "0 B");
  DOCTEST_CHECK(format_memory_size(512) == "512 B");
  DOCTEST_CHECK(format_memory_size(999) == "999 B");
  DOCTEST_CHECK(format_memory_size(1000) == "1.0 kB");
  DOCTEST_CHECK(format_memory_size(64000000) == "64.0 MB");
  DOCTEST_CHECK(format_memory_size(1500000000) == "1.5 GB");
  DOCTEST_CHECK(format_memory_size(2000000000000) == "2.0 TB");

  // there is no unit beyond terabytes to switch to
  DOCTEST_CHECK(format_memory_size(5000000000000000) == "5000.0 TB");
}
