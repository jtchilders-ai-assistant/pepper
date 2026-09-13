/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_EVENT_CACHE_SIZE_H
#define PEPPER_EVENT_CACHE_SIZE_H

#include <cstddef>
#include <string>

/// Description of everything an event writer holds in memory for each event it
/// caches. Used to translate the user-facing `[events] cache_size` target from
/// bytes into a number of events or batches of events that can be cached
/// before the cache must be flushed. All cached values are doubles.
struct Event_cache_layout {
  /// Number of values cached per event.
  int n_event_values {0};
  /// Number of values cached per particle.
  int n_particle_values {0};
  /// Number of particles per event, incoming and outgoing alike.
  int n_ptcl {0};
  /// Number of random numbers per event.
  int n_random_numbers {0};
  /// Whether per-particle information is cached at all.
  bool particles_output {false};
  /// Whether random numbers and their Jacobians are cached at all.
  bool random_numbers_output {false};
};

/// Return the number of bytes required to cache a single event in the given
/// layout. The random numbers and their Jacobians are cached in individually
/// allocated per-event vectors, so their contribution includes the size of the
/// vector objects themselves and an estimate of the allocator's own bookkeeping
/// overhead.
std::size_t cached_bytes_per_event(const Event_cache_layout&);

/// Return how many events fit into a cache of `target_bytes` bytes, given that
/// each of them requires `bytes_per_event` bytes. At least one event always
/// fits, even if it exceeds the target on its own. A zero target means that the
/// cache is unbounded, which is signaled by returning zero.
std::size_t cache_size_in_events(std::size_t target_bytes,
                                 std::size_t bytes_per_event);

/// Return how many batches of events fit into a cache of `target_bytes` bytes,
/// given that each event requires `bytes_per_event` bytes and that a batch is
/// expected to contribute `expected_events_per_batch` events to the cache. At
/// least one batch always fits, and a zero target again means an unbounded
/// cache, signaled by returning zero. Note that the number of events per batch
/// is only an expectation value, so the resulting cache size is a target and
/// not a bound; use cache_size_in_events() where the cache can be flushed
/// whenever it is full.
std::size_t cache_size_in_batches(std::size_t target_bytes,
                                  std::size_t bytes_per_event,
                                  double expected_events_per_batch);

/// Return a chunk size, in rows, for a chunked data set whose rows take
/// `bytes_per_row` bytes each, such that a chunk is of the order of a megabyte.
/// The result is capped at `max_rows`, which should be the number of rows that
/// are written in one go, so that chunks do not straddle write operations;
/// `max_rows == 0` means that there is no such cap. At least one row is
/// returned, because a chunked data set cannot have empty chunks.
std::size_t chunk_size_in_rows(std::size_t bytes_per_row,
                               std::size_t max_rows = 0);

/// Return a human-readable representation of a number of bytes, using the
/// largest of the units B, kB, MB, GB and TB in which the value comes out at
/// one or more. As everywhere else in Pepper, the units go in decimal steps of
/// 1000, not in steps of 1024.
std::string format_memory_size(std::size_t bytes);

#endif
