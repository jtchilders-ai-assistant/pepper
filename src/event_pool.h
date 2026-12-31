// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef PEPPER_EVENT_POOL_H
#define PEPPER_EVENT_POOL_H

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

/** \brief Plans batches such that the events of a pool are independent.
 *
 *  Selecting a process and a helicity configuration independently for each of
 *  n trial events is equivalent to first drawing from a multinomial
 *  distribution how many of them each (process, helicity) pair receives, and
 *  then generating these events pair by pair. Hence, all events of a batch
 *  can share a process, and all events of a helicity block can share a
 *  helicity configuration, without correlating the events of a complete pool.
 *
 *  This is only true for complete pools: stopping within a pool skews the
 *  composition of the sample. The events of a pool are ordered by process, so
 *  they must be shuffled before using only a part of them, see Event_store.
 */
class Event_pool {
public:
  struct Batch {
    int process {0};
    /// Active helicity index for each helicity block (empty if helicities are
    /// not sampled)
    std::vector<int> helicities;
    /// Number of events to use in each helicity block, starting from its first
    std::vector<int> n_events;
    long n_trials() const;
  };

  Event_pool(int batch_size, int block_size, std::uint64_t seed);

  /// Plan a new pool. The outer index of the helicity weights is the process;
  /// they are empty if helicities are not sampled.
  void fill(long n_trials, const std::vector<double>& process_weights,
            const std::vector<std::vector<double>>& helicity_weights);

  /// Return the numbers 0, ..., n - 1 in random order.
  std::vector<std::size_t> random_order(std::size_t n);

  /// Number of trial events of the current pool
  long n_trials() const { return n_pool_trials; }

  /// Drop the remaining batches of the current pool.
  void abandon() { next = batches.size(); }

  bool empty() const { return next == batches.size(); }
  size_t n_batches() const { return batches.size(); }
  const Batch& pop() { return batches[next++]; }

private:
  std::vector<long> multinomial(long n, const std::vector<double>& weights);

  int batch_size, block_size;
  std::mt19937_64 gen;
  std::vector<Batch> batches;
  size_t next {0};
  long n_pool_trials {0};
};

#endif
