// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "event_store.h"

#include "event_handle.h"

#include <cassert>
#include <numeric>
#include <utility>

namespace {

// Call f for each number that is stored for event i. This defines the layout
// of the stored data for reading, writing and determining its size.
template <typename Host_data, typename F>
void for_each_number(Host_data& h, int i, int r_hel_idx,
                     bool with_random_numbers, F&& f)
{
  f(h.w(i));
  f(h.ps_w(i));
  f(h.me2(i));
  f(h.mu2(i));
  f(h.alpha_s(i));
  f(h.x1(i));
  f(h.x2(i));
  if (h.xfx1.extent(0) > 0) {
    f(h.xfx1(i));
    f(h.xfx2(i));
  }
  for (int p {0}; p < h.n_ptcl; ++p) {
    f(h.e(i, p));
    f(h.px(i, p));
    f(h.py(i, p));
    f(h.pz(i, p));
  }
  if (!with_random_numbers)
    return;
  f(h.jacobian_psi(i));
  for (size_t j {0}; j < h.r.extent(1); ++j)
    f(h.r(i, j));
  if (h.helicity_treatment == Pepper::Helicity_treatment::sampled)
    f(h.r_hel(r_hel_idx));
}

std::size_t count_numbers(const Event_handle& evt, bool with_random_numbers)
{
  std::size_t n {0};
  for_each_number(evt.h, 0, 0, with_random_numbers,
                  [&n](const double&) { ++n; });
  return n;
}

} // namespace

void Event_store::clear()
{
  resize(0);
  order.clear();
  trials.clear();
  next = 0;
  _n_unassigned_trials = 0;
}

std::size_t Event_store::bytes_per_event(const Event_handle& evt,
                                         bool with_random_numbers)
{
  return count_numbers(evt, with_random_numbers) * sizeof(double) +
         sizeof(Labels) + sizeof(std::size_t) + sizeof(long);
}

void Event_store::resize(std::size_t n)
{
  numbers.resize(n * n_columns);
  labels.resize(n);
}

void Event_store::remove_loaded_events()
{
  std::vector<double> kept_numbers;
  std::vector<Labels> kept_labels;
  kept_numbers.reserve(n_available() * n_columns);
  kept_labels.reserve(n_available());
  for (size_t i {next}; i < order.size(); ++i) {
    const auto first {numbers.cbegin() +
                      static_cast<std::ptrdiff_t>(order[i] * n_columns)};
    kept_numbers.insert(kept_numbers.end(), first,
                        first + static_cast<std::ptrdiff_t>(n_columns));
    kept_labels.push_back(labels[order[i]]);
  }
  resize(0);
  numbers.insert(numbers.end(), kept_numbers.cbegin(), kept_numbers.cend());
  labels.insert(labels.end(), kept_labels.cbegin(), kept_labels.cend());
  trials.erase(trials.begin(),
               trials.begin() + static_cast<std::ptrdiff_t>(next));
  order.resize(labels.size());
  std::iota(order.begin(), order.end(), std::size_t {0});
  next = 0;
}

void Event_store::start_pool(const Event_handle& evt, bool _with_random_numbers,
                             std::size_t n_expected)
{
  assert(labels.size() == order.size());
  assert(n_available() == 0 || with_random_numbers == _with_random_numbers);
  remove_loaded_events();
  with_random_numbers = _with_random_numbers;
  n_columns = count_numbers(evt, with_random_numbers);
  n_expected += labels.size();
  numbers.reserve(n_expected * n_columns);
  labels.reserve(n_expected);
}

void Event_store::add_event(const Event_handle& evt, int i, int r_hel_idx)
{
  for_each_number(evt.h, i, r_hel_idx, with_random_numbers,
                  [this](const double& x) { numbers.push_back(x); });
  labels.push_back(
      {evt.proc_idx, evt.h.flav_channels(i),
       evt.h.active_lc_conf_idx.extent(0) > 0 ? evt.h.active_lc_conf_idx(i)
                                              : 0});
}

void Event_store::add(const Event_handle& evt, int n)
{
  // the helicity random numbers have been expanded to one per event
  for (int i {0}; i < n; ++i)
    add_event(evt, i, i);
}

void Event_store::add_planned(const Event_handle& evt,
                              const Event_pool::Batch& batch, int block_size)
{
  for (size_t b {0}; b < batch.n_events.size(); ++b) {
    const int first {static_cast<int>(b) * block_size};
    for (int i {first}; i < first + batch.n_events[b]; ++i)
      add_event(evt, i, static_cast<int>(b));
  }
}

void Event_store::finish_pool(Event_pool& pool)
{
  _n_unassigned_trials += pool.n_trials();
  const size_t n_before {order.size()};
  const size_t n_new {labels.size() - n_before};
  if (n_new == 0)
    return;
  for (const size_t i : pool.random_order(n_new))
    order.push_back(n_before + i);
  // Give the remainder to random events. It would bias the result for a part of
  // the events if it depended on their position.
  const long n_events {static_cast<long>(n_new)};
  const auto n_remainder = static_cast<size_t>(_n_unassigned_trials % n_events);
  trials.resize(order.size(), _n_unassigned_trials / n_events);
  const std::vector<std::size_t> remainder_order {pool.random_order(n_new)};
  for (size_t i {0}; i < n_remainder; ++i)
    ++trials[n_before + remainder_order[i]];
  _n_unassigned_trials = 0;
}

void Event_store::discard_unfinished_pool()
{
  resize(order.size());
}

long Event_store::take_unassigned_trials()
{
  return std::exchange(_n_unassigned_trials, 0L);
}

long Event_store::load_next(Event_handle& evt, int n)
{
  assert(static_cast<size_t>(n) <= n_available());
  if (with_random_numbers &&
      evt.h.helicity_treatment == Pepper::Helicity_treatment::sampled &&
      evt.h.r_hel.extent(0) < static_cast<size_t>(n))
    Kokkos::resize(evt.h.r_hel, n);
  evt.event_procs.resize(n);
  evt.event_trials.resize(n);
  long n_trials {0};
  for (int i {0}; i < n; ++i, ++next) {
    const double* x {&numbers[order[next] * n_columns]};
    for_each_number(evt.h, i, i, with_random_numbers,
                    [&x](double& y) { y = *x++; });
    const Labels& l {labels[order[next]]};
    evt.event_procs[i] = l.proc;
    evt.h.flav_channels(i) = l.flav_channel;
    if (evt.h.active_lc_conf_idx.extent(0) > 0)
      evt.h.active_lc_conf_idx(i) = l.leading_colour_conf;
    evt.event_trials[i] = trials[next];
    n_trials += trials[next];
  }
  return n_trials;
}
