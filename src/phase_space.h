/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_PHASE_SPACE_H
#define PEPPER_PHASE_SPACE_H

#include "vec4.h"
#include <memory>
#include <vector>

class Event_handle;
class Flavour_process;
struct Settings;

/** \brief Monte-Carlo phase-space generator abstract class.
 *
 * This abstract class defines the interface for the generation
 * of Monte-Carlo phase-space points.
 * A phase-space generator takes as input random numbers for each event,
 * and maps them to the output, a set of physical four-momenta
 * for all external particles of each event.
 * Optionally, a secondary mapping is used to first remap the random numbers
 * to achieve better phase-space efficiency.
 * The Jacobians of both maps are multiplied to the phase-space weight
 * of each event.
 */
class Phase_space_generator {

public:
  Phase_space_generator(double _e_cms)
      : e_cms {_e_cms},
        _flux_factor {1.0 / (2 * e_cms * e_cms)}
  {
  }
  virtual ~Phase_space_generator() = default;

  double flux_factor() const { return _flux_factor; }

  // Functions that must be overridden by derived classes

  /// Unique phase-space generator name
  virtual std::string name() const = 0;

  /// Map random numbers to fill momenta
  /// and do a first phase-space weight update.
  /// This might also fill the longitudinal momentum fraction `x1` and `x2`
  /// for the incoming particles.
  virtual void fill_p_and_do_first_ps_w_update(Event_handle&) const = 0;

  /// Do a second (and last) phase-space weight update
  virtual void do_second_ps_w_update(Event_handle&) const = 0;

  // Optional optimisation function that can be overridden by derived classes.
  // The default implementation does nothing.
  // TODO: We use both optimise and train to indicate the same thing, do we not?
  // Let's unify that nomenclature.
  virtual void update_weights_and_train(Event_handle&);
  virtual void add_training_data(Event_handle& evt);
  virtual void optimise();
  virtual void stop_optimisation();
  virtual void bias_phase_space(Event_handle& evt);

  // Optional method to report run statistics at the end of the run.
  // The default implementation does nothing.
  virtual void report_run_statistics(const Flavour_process&) {}

  // Optional optimisation function that can be overridden by derived classes.
  // The default implementation prints an error and exits.
  virtual void set_fixed_momenta(const std::vector<Vec4>&);

  // Optionally reserve n random numbers to be generated for each event.
  // The default implementation does nothing and returns 0.
  virtual int n_random_numbers() const { return 0; }

  // Optionally declare that the generator does not support running on device.
  // The default implementation returns false.
  virtual bool is_host_only() const { return false; }

  // Optionally declare that the generator allows optimisation.
  // The default implementation returns true.
  virtual bool allows_optimisation() const { return true; }

  // Optionally declare that the generator supports multiple flavour procs.
  // The default implementation returns true.
  virtual bool allows_multiple_flavour_processes() const { return true; }

  // Optionally declare that the momenta are already symmetrised with respect
  // to the beam direction, i.e. that the event generation must not shuffle
  // the z direction again. This is the case when the momenta are read back in
  // from an event file, where the shuffling has already been applied.
  // The default implementation returns false.
  virtual bool provides_symmetrised_momenta() const { return false; }

  // Optionally declare that points can be generated,
  // where the energy of initial- and/or final-state particles becomes NaN,
  // and where the invariant mass of the initial state
  // might exceed the centre-of-mass energy.
  virtual bool requires_chili_outlier_filter() const { return false; }

  // Optionally declar that the phase-space generator supports phase-space
  // biasing.
  // The default returns false.
  virtual bool allows_phase_space_biasing() const { return false; }

  // Optionally reset random number generator if the phase space uses its own.
  // The default implementation does nothing.
  virtual void reset_rng() {}

  // Optionally write to/read from cache. The cache directory belongs to
  // the owning Process and is passed in explicitly so that concurrent
  // Process instances do not have to coordinate through global state.
  // The default implementations do nothing.
  virtual void write_to_cache(const std::string& process_cache,
                              const std::string& procname);
  virtual void read_from_cache(const std::string& process_cache,
                               const std::string& procname);

  // Optionally reset performance timers.
  virtual void reset_diagnostics() const {}

protected:
  double e_cms;
  bool should_optimise {false};

private:
  double _flux_factor;
};

std::unique_ptr<Phase_space_generator>
create_phase_space_generator(const Settings&, const Flavour_process&);

#endif
