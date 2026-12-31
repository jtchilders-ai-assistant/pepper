// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "event_pool.h"

#include <algorithm>
#include <cassert>
#include <numeric>

long Event_pool::Batch::n_trials() const
{
  return std::accumulate(n_events.cbegin(), n_events.cend(), 0L);
}

Event_pool::Event_pool(int _batch_size, int _block_size, std::uint64_t seed)
    : batch_size {_batch_size}, block_size {_block_size}, gen {seed}
{
  assert(batch_size > 0 && block_size > 0);
}

std::vector<long> Event_pool::multinomial(long n,
                                          const std::vector<double>& weights)
{
  std::vector<long> counts(weights.size(), 0);
  double left {std::accumulate(weights.cbegin(), weights.cend(), 0.0)};
  // the last non-zero weight receives the remainder, regardless of rounding
  size_t last {weights.size()};
  while (last > 0 && !(weights[last - 1] > 0.0))
    --last;
  assert(last > 0);
  for (size_t i {0}; i < last && n > 0; ++i) {
    if (i + 1 == last) {
      counts[i] = n;
      break;
    }
    const double p {std::clamp(weights[i] / left, 0.0, 1.0)};
    counts[i] = std::binomial_distribution<long> {n, p}(gen);
    n -= counts[i];
    left -= weights[i];
  }
  return counts;
}

std::vector<std::size_t> Event_pool::random_order(std::size_t n)
{
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t {0});
  std::shuffle(order.begin(), order.end(), gen);
  return order;
}

void Event_pool::fill(long n_trials, const std::vector<double>& process_weights,
                      const std::vector<std::vector<double>>& helicity_weights)
{
  batches.clear();
  next = 0;
  n_pool_trials = n_trials;
  const int n_blocks {(batch_size - 1) / block_size + 1};
  const std::vector<long> process_counts {
      multinomial(n_trials, process_weights)};
  for (size_t i {0}; i < process_counts.size(); ++i) {
    if (process_counts[i] == 0)
      continue;
    const bool sampled {!helicity_weights.empty()};
    const std::vector<long> counts {
        sampled ? multinomial(process_counts[i], helicity_weights[i])
                : std::vector<long> {process_counts[i]}};
    int block {n_blocks};
    for (size_t h {0}; h < counts.size(); ++h) {
      for (long left {counts[h]}; left > 0; ++block) {
        if (block == n_blocks) {
          batches.push_back({static_cast<int>(i), {}, {}});
          batches.back().n_events.assign(n_blocks, 0);
          if (sampled)
            batches.back().helicities.assign(n_blocks, static_cast<int>(h));
          block = 0;
        }
        // the last block of a batch can be smaller than the others
        const int capacity {
            std::min(block_size, batch_size - block * block_size)};
        const int n {static_cast<int>(std::min<long>(left, capacity))};
        batches.back().n_events[block] = n;
        if (sampled)
          batches.back().helicities[block] = static_cast<int>(h);
        left -= n;
      }
    }
  }
}
