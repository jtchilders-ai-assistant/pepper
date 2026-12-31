// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef PEPPER_EVENT_STORE_H
#define PEPPER_EVENT_STORE_H

#include "event_pool.h"

#include <cstddef>
#include <vector>

class Event_handle;

/** \brief Keeps the generated events of an Event_pool in host memory, such
 *  that they can be written out in random order.
 *
 *  Events are copied from and to the host-side data of an Event_handle, and
 *  only the data that event writers use is kept. Since consecutive events do
 *  not share their process anymore, use Event_handle::event_proc_idx() to find
 *  out about the process of a loaded event.
 *
 *  The events of a pool are added batch by batch. Then finish_pool() must be
 *  called to make them available. Another pool can be added before all events
 *  have been loaded, in which case its events are loaded after the present
 *  ones.
 */
class Event_store {
public:
  /// Remove all events and trials.
  void clear();

  /// Prepare for adding a pool with about `n_expected` events. Random numbers
  /// are only kept if this is asked for.
  void start_pool(const Event_handle&, bool with_random_numbers,
                  std::size_t n_expected);

  /// Add the first n events on the host, which must have been filtered by
  /// Event_handle::pull_nonzero_events_from_device().
  void add(const Event_handle&, int n);

  /// Add all events on the host that are used by the given batch, including
  /// those with a zero weight.
  void add_planned(const Event_handle&, const Event_pool::Batch&,
                   int block_size);

  /// Shuffle the events that have been added since start_pool(), and make them
  /// available. The trials of the pool are spread evenly over its events. If
  /// there are none, the trials are kept for the next pool instead.
  void finish_pool(Event_pool&);

  /// Remove the events that have been added since start_pool().
  void discard_unfinished_pool();

  /// Number of events that are available
  std::size_t n_available() const { return order.size() - next; }

  /// Trials of finished pools that could not be assigned to any event so far
  long n_unassigned_trials() const { return _n_unassigned_trials; }
  long take_unassigned_trials();

  /// Copy the next n events to the first rows on the host, and return their
  /// number of trials.
  long load_next(Event_handle&, int n);

  /// Host memory needed for a single event
  static std::size_t bytes_per_event(const Event_handle&,
                                     bool with_random_numbers);

private:
  void add_event(const Event_handle&, int i, int helicity_random_number_idx);
  void resize(std::size_t);
  void remove_loaded_events();

  bool with_random_numbers {false};

  // one row of `n_columns` numbers for each event
  std::vector<double> numbers;
  std::size_t n_columns {0};
  struct Labels {
    int proc, flav_channel, leading_colour_conf;
  };
  std::vector<Labels> labels;

  // the events of finished pools, in the order in which they are loaded, and
  // the trials of each of them, in the same order
  std::vector<std::size_t> order;
  std::vector<long> trials;
  std::size_t next {0};
  long _n_unassigned_trials {0};
};

#endif
