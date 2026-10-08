/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2024 Joshua Isaacson
 * SPDX-FileCopyrightText: © 2025 Carla Lopez
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_GENERATOR_H
#define PEPPER_GENERATOR_H

#include "pepper/config.h"
#include "pepper/process.h"

#include "chili_outlier_filter.h"
#include "cuts.h"
#include "event_handle.h"
#include "event_reader.h"
#include "event_writer.h"
#include "helicity_configurations.h"
#include "monte_carlo.h"
#include "pdf_and_alpha_s.h"
#include "process.h"
#include "progress.h"
#include "recursion.h"
#include "rng.h"
#include "scale_setter.h"
#include <memory>

namespace Pepper {
struct Vec4;
}

namespace HighFive {
class File;
}

struct MC_batch_generation_data;
struct Settings;

/** \brief Monte-Carlo event generator class.
 *
 *  This class has the high-level control over the generation of Monte-Carlo events.
 *  This includes all warm-up phases necessary for optimising the event generation
 *  (and unweighting), and the write-out of the events.
 */
class Generator {
public:
  Generator(Settings&);
  ~Generator();
  void find_active_helicity_configurations();
  void optimise_event_generation();
  void setup_and_optimise_event_unweighting();
  MC_result generate_batches();
  void generate_batch(MC_batch_generation_data&);
  const Event_handle& event_data() const { return evt; }
  Event_handle& event_data() { return evt; }
  const BG_recursion& bg_recursion() const { return bg; }
  Process& process_group() { return proc; }
  Helicity_configurations& helicity_configurations() { return hel_conf; }

  void fill_random_numbers(Event_handle&);

  /// generate a phase-space point and return external momenta
  std::vector<Pepper::Vec4> generate_momenta();

  /// return external momenta
  std::vector<Pepper::Vec4> momenta();

  /// return |ME|^2 for the given set of external momenta
  double me2(const std::vector<Pepper::Vec4>&);

  /// return |ME|^2 for the given set of external momenta, with one external
  /// polarization vector fixed
  double me2(const std::vector<Pepper::Vec4>&, int fixed_external_current_idx,
             const Pepper::CVec4& fixed_external_current);

  /// return |ME|^2 for the given random numbers, to be used as specified in the
  /// random number sets
  double me2(const std::vector<Pepper::Random_number_sets>& included_random_number_sets,
             const std::vector<double>& random_numbers);

  /// precalculates all external currents (for a physical process group,
  /// the resulting currents will correspond to the last flavour process group
  /// only, if process summing is enabled, and to a random flavour process group
  /// otherwise, hence this function probably makes sense only when a single
  /// partonic channel is used)
  void precalculate_all_external_states(const std::vector<Pepper::Vec4>&);

  Pepper::CVec4 external_state(int ptcl_idx, Helicity hel);

  /// return helicity treatment (i.e. whether we use sampling, summing, ...)
  Pepper::Helicity_treatment helicity_treatment()
  {
    return hel_conf.settings().treatment;
  }

  void set_mc_targets(const MC_targets& t) { mc_targets = t; }

  void set_rng_enabled(bool flag) { rng_enabled = flag; }
  void reset_rng() { rng.reset(); }

  // io functions
  void initialise_io_for_batch_generation();
  void finalise_io_for_batch_generation(MC_batch_generation_data);

  /** \brief Fill an externally-owned HDF5 file with LHEH5 events.
   *
   *  Performs lazy optimisation (event generation and, unless disabled,
   *  unweighting), then generates events into a transient Hdf5_writer that
   *  targets @p file until @p n_events unweighted events have been written or
   *  generation is otherwise interrupted. The RNG state is preserved across
   *  successive calls, so each call produces a fresh batch of events.
   *
   *  The first call resets the RNG once the lazy optimisation is done, so
   *  that the events do not depend on how many random numbers that
   *  optimisation consumed -- it consumes none at all when its results come
   *  from the cache. generate_batches() resets at the same point, for the
   *  same reason.
   *
   *  @return the number of unweighted events actually written.
   */
  size_t fill_lheh5_buffer(HighFive::File& file, size_t n_events);

private:
  // initialisation helpers
  void initialise_event_output(const Settings&);
  /// Register the host-side event-data components that the given writer
  /// consumes, and derive the batch-completion requirement from it. Must be
  /// called for *every* writer that is installed as `event_writer`, including
  /// the transient one used by fill_lheh5_buffer: the device-to-host copies in
  /// Event_handle::pull_events_from_device and
  /// Event_handle::pull_nonzero_events_from_device are gated on these
  /// components, so a writer installed without declaring them would read
  /// never-initialised host data on any backend where the host and device
  /// memory spaces differ (i.e. on GPUs).
  void declare_required_event_data_components(const Event_writer&,
                                              const Settings&);

  // warm-up helpers
  void print_integration_info(double elapsed_s) const;
  double rescaled_n_nonzero_min(double n_nonzero_min) const;

  // Event-generation helpers
  /// Must be called after warm-up, because the event generation efficiencies
  /// must be known.
  void ensure_mc_targets_compatibility();

  /// Return how many batches each rank is expected to generate to reach the
  /// current Monte-Carlo targets, or zero if that cannot be estimated ahead of
  /// time. Passed on to the event writer as a hint, cf.
  /// Event_writer::set_expected_n_batches.
  long expected_n_batches() const;
  void evaluate_points(Event_handle&);
  void perform_colour_sum(Event_handle&, Helicity_configurations&);
  double prefactor() const;
public:
  void fill_momenta_and_apply_cuts(Event_handle&);
private:
  void report_run_statistics(const MC_batch_generation_data&,
                             const Progress::Event_generation_observer&) const;
  void reset_diagnostics() const;

  Settings* settings {nullptr};
  MC_targets mc_targets;
  Process proc;
  Event_reader event_reader;
  Rng rng;
  Cuts cuts;
  Chili_outlier_filter chili_outlier_filter;
  Helicity_configurations hel_conf;
  bool should_precalculate_all_external_states;
  Event_handle evt;
  BG_recursion bg;
  bool me2_only;
  std::unique_ptr<Event_writer> event_writer;
  std::unique_ptr<Scale_setter> scale_setter;

  // We share a progress formatter in both optimization phases to enable
  // consistent formatting across the phases, hence we use a shared pointer.
  std::shared_ptr<Progress::Singleline_formatter>
      optimization_results_formatter {
          std::make_shared<Progress::Singleline_formatter>()};

  Pdf_and_alpha_s pdf_and_alpha_s;
  Phase_space_settings ps_settings;
  mutable double write_events_duration {0.0};
  mutable double evaluate_points_duration {0.0};
  mutable double recursion_duration {0.0};
  mutable double phase_space_duration {0.0};
  mutable double fill_p_and_do_first_ps_w_update_duration {0.0};
  mutable double phase_space_weights_duration {0.0};
  mutable double me2_update_duration {0.0};
  mutable long n_negative {0};
  mutable long n_nan {0};

  Diagnostics diagnostics;
  bool rng_enabled {true};
  /// Whether the first fill_lheh5_buffer() call has already reset the RNG.
  bool lheh5_buffer_rng_reset_done {false};
};

#endif
