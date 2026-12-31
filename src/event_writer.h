/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef EVENT_WRITER_H
#define EVENT_WRITER_H

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class Event_handle;
class Flavour_process;
class Pdf_and_alpha_s;
class Process;
struct Rng;
struct MC_result;
struct Settings;

enum class Event_output_format { none, debug, hepmc3, lhef, hdf5 };
std::ostream& operator<<(std::ostream& os, Event_output_format);

// LHE particle status codes (ISTUP), see hep-ph/0109068
enum class Lhef_particle_status {
  incoming = -1,
  outgoing = 1,
  intermediate_space_like_propagator_with_preserved_x_and_q2 = -2,
  intermediate_resonance_with_preserved_mass = 2,
  intermediate_resonance_for_documentation_only = 3,
  incoming_beam = -9
};

class Event_writer {

public:
  virtual ~Event_writer() = default;

  virtual Event_output_format format() const = 0;

  // This is called right before and after event generation (i.e. any calls to
  // write_n are guaranteed to happen between these calls), and can be
  // optionally overridden by derived classes.
  virtual void initialise(const Process&, const Pdf_and_alpha_s&) {};
  virtual void finalise(const MC_result&) {};

  // Write the first n events from Event_handle, taking into account the full
  // event generation's MC_result, the number of non-zero events in the batch,
  // and the number of trials of this batch (potentially including previous
  // all-zero batches).
  virtual void write_n(const Event_handle&, int n, const MC_result&,
                       long n_nonzero, long n_trials, const Process&) = 0;

  // Some writers might prefer to print zero-weight events. An example would be
  // a writer used for debugging purposes.
  virtual bool prints_zero_events() const { return false; };

  // Some writers might prefer that write_n is called even if all events in a
  // batch are zero, independently of whether zero-weight events are printed or
  // not. An example would be writers that need to synchronise via MPI, or
  // writers that can account for n_trials independently of non-zero events.
  virtual bool wants_zero_batches() const { return false; };

  // Some writers might want a purely n_batches based event generation target.
  // E.g. because they do a collective write-out via MPI, and a target
  // that depends on some other target (e.g. the Monte-Carlo error)
  // would potentially lead to synchronisation errors.
  virtual bool wants_n_batches_based_mc_target() const { return false; };

  // Independent events are generated in pools, which are shuffled before they
  // are written out, see Event_store. This only keeps the event data that is
  // commonly used by writers. Writers that need more must return false, in
  // which case the events of a pool are written batch by batch instead.
  virtual bool supports_shuffled_events() const { return true; };

  // Some writers will want event-wise leading-colour information.
  virtual bool prints_leading_colour_information() const { return false; };

  // Some writers might want the momentum fractions x and the PDF values x*f(x)
  // of the incoming partons.
  virtual bool prints_pdf_information() const { return false; };

  // Some writers might opt for event-wise random-numbers information.
  virtual bool prints_random_number_information() const { return false; };

  // Tell the writer how many batches of events each rank is expected to
  // generate, or zero if that is not known ahead of time, as is the case when
  // the event generation target is a maximum Monte-Carlo error. This is only a
  // hint, which writers may use to lay out their output; generating more or
  // fewer batches than announced is fine. Must be called before initialise().
  void set_expected_n_batches(long n) { _expected_n_batches = n; }

protected:
  explicit Event_writer(Rng&);

  long expected_n_batches() const { return _expected_n_batches; }

  // Spread `n_trials` trials over the `n_nonzero` non-zero events among the
  // first `n` events of the Event_handle, returning one trial count per
  // non-zero event, to be consumed in event order. The
  // counts sum to `n_trials` exactly, which is what keeps the total cross
  // section normalised once the zero-weight events of the batch are dropped:
  // every event gets `n_trials / n_nonzero`, and the first `n_trials %
  // n_nonzero` of them get one more.
  //
  // Which events receive that extra trial is randomised, so that an event's
  // trial count does not correlate with its position within the batch. The
  // draws come from Rng::trials_generator(), which is seeded from the run's
  // `[main] seed`, so the assignment is reproducible: two runs of the same
  // setup write the same trial counts.
  //
  // Events from an Event_store already have randomly assigned trials, which are
  // used as they are. Only trials that do not belong to any of the non-zero
  // events, e.g. those of preceding all-zero batches, are spread as above.
  std::vector<std::size_t> distribute_trials(const Event_handle&, int n,
                                             long n_trials, long n_nonzero);

private:
  // Owned by the Generator, which outlives every writer it installs.
  Rng& rng;

  long _expected_n_batches {0};
};

std::unique_ptr<Event_writer> create_event_writer(const Settings&, Rng&);

#endif
