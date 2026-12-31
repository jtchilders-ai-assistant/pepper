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

#ifndef PEPPER_PROCESS_GROUP_H
#define PEPPER_PROCESS_GROUP_H

#include "pepper/policies.h"
#include "colour_summer.h"
#include "flavour_process.h"
#include "helicity_configurations.h"
#include "helicity_configurations_mask.h"
#include "paths.h"
#include "process_survey_data.h"
#include "permutations.h"
#include "phase_space.h"
#include "unweighter.h"
#include <limits>
#include <memory>
#include <string>

struct Rng;
class Flavour_process_spec;

// Translate an OpenLoops-like process specifier, e.g. "ppeejjj", into the name
// of the corresponding process file, e.g. "z3j.csv"; specifiers that do not
// begin with "pp" are returned unchanged.
std::string process_file_name(std::string spec);

class Process {

public:
  Process(Settings&);

  void update_enabled_helicities(Event_handle&) const;
  void update_helicity_selection_weights(Event_handle&) const;
  void update_particles(Event_handle&) const;
  /// Make sure the event handle carries particle flavors, which e.g. the cuts
  /// need, even before advance() is called for the first time. In that case,
  /// those of the first flavor process are used; otherwise, those of the last
  /// selected flavor process are kept.
  void ensure_particles_are_set(Event_handle&) const;
  void update_helicity_weights(Event_handle&) const;

  /// Use the given process for the next call of advance() instead of a random
  /// one; only has an effect if processes are sampled.
  void select_next(int i) { _next = i; }
  double selection_weight(int i) const { return selection_weights[i]; }
  double helicity_selection_weight(int i, int h) const
  {
    return procs[i].helicity_selection_weight(h);
  }

  // selection weights
  void set_selection_weights_from_means();
  void set_selection_weights_from_variances();
  void enforce_minimum_selection_weight(double);
  void set_selection_weights_from_weight_maxima();
  void set_selection_weights_from_stream(std::istream&);
  void write_selection_weights_to_stream(std::ostream&);

  void initialise_helicity_selection_weights();
  void optimise_helicity_selection_weights();

  Phase_space_generator& ps_generator() const
  {
    const int id = (_current != -1) ? _current : 0;
    return *ps_gens[id];
  }
  Phase_space_generator& ps_generator(int i) const { return *ps_gens[i]; }

  const Permutations& permutations() const { return perms[_current]; }
  const Permutations& permutations(int i) const { return perms[i]; }

  // Number of auxiliary photon currents to reserve for the combined gamma/Z
  // computation; identical across flavour channels. Use channel 0 so this is
  // valid before a channel is selected (at Event_handle setup, _current is -1).
  int n_aux() const { return perms[0].n_aux(); }
  const Colour_summer& colour_summer() const
  {
    return colour_summers[_current];
  }

  const Unweighter& unweighter() const { return unweighters[_current]; }

  std::string uid() const { return _uid; }
  std::string current_uid() const { return procs[_current].uid(); }

  // Per-Process directory layout, computed in the constructor by
  // Paths::create_process_paths(). Always read paths through these
  // accessors rather than through the Paths::process_* globals so that
  // concurrent Process instances (e.g. Sherpa driving multiple Pepper
  // processes for a multi-jet merged sample) keep distinct caches.
  const std::string& process_cache()       const { return _paths.cache; }
  const std::string& process_diagnostics() const { return _paths.diagnostics; }
  const std::string& process_temp()        const { return _paths.temp; }
  const std::string& process_logs()        const { return _paths.logs; }

  int n_ptcl() const { return n; };
  int n_lepton_pairs() const { return procs.front().n_lepton_pairs(); };
  int n_lepton_antilepton_pairs() const
  {
    return procs.front().n_lepton_pairs();
  };
  int n_lepton_neutrino_pairs() const
  {
    return procs.front().n_lepton_neutrino_pairs();
  };
  int max_n_perm() const;
  int max_n_perm_qcd() const;
  // max. no. of active helicities across all flavour process groups
  int max_n_active_helicities() const;
  // no. of active helicity summed over all flavour process groups
  int total_n_active_helicities() const;
  const Helicity_configurations_mask& helicity_mask() const
  {
    return helicities_masks[_current];
  }
  int n_active_helicities() const
  {
    return helicities_masks[_current].n_enabled();
  }
  int n_active_helicities(int idx) const
  {
    return helicities_masks[idx].n_enabled();
  }
  void set_helicity_enabled(int idx, bool flag)
  {
    helicities_masks[_current].set_enabled(idx, flag);
  }

  double averaging_factor(const Helicity_settings& s) const
  {
    if (dummy_averaging_factors_enabled)
      return 1.0;
    return procs[_current].averaging_factor(s);
  }
  double initial_state_symmetry_factor() const
  {
    if (dummy_symmetry_factors_enabled)
      return 1.0;
    return procs[_current].initial_state_symmetry_factor();
  }
  double final_state_symmetry_factor() const
  {
    if (dummy_symmetry_factors_enabled)
      return 1.0;
    return procs[_current].final_state_symmetry_factor();
  }
  double sampling_factor() const
  {
    double fac {1.0};
    if (_treatment == Pepper::Process_treatment::sampled) {
      fac *= 1.0 / selection_weights[_current];
    }
    return fac;
  }
  double sampling_factor(int i) const
  {
    double fac {1.0};
    if (_treatment == Pepper::Process_treatment::sampled) {
      fac *= 1.0 / selection_weights[i];
    }
    return fac;
  }

  void full_reset();
  void reset();
  bool advance(Event_handle&, Rng&);

  Pepper::Process_treatment treatment() const { return _treatment; }
  Pepper::Process_treatment set_treatment(Pepper::Process_treatment t)
  {
    return _treatment = t;
  }
  void set_fixed_flavor_group_index(int i)
  {
    _treatment = Pepper::Process_treatment::fixed;
    _fixed_index = i;
  }

  int current() const { return _current; }
  Flavour_process& current_flavour_process() { return procs[_current]; }
  const Flavour_process& current_flavour_process() const { return procs[_current]; }
  const Flavour_process& flavour_process(int i) const { return procs[i]; }
  int n_procs() const { return _n_procs; }

  const Flavour_process& operator[](int i) { return procs[i]; }
  const Flavour_process& operator[](int i) const { return procs[i]; }

  void set_fixed_momenta(const std::vector<Vec4>& mom)
  {
    for (auto& ps_gen : ps_gens)
      ps_gen->set_fixed_momenta(mom);
  }

  bool has_optimised_active_helicities() const
  {
    return !should_optimise_active_helicities;
  }
  bool is_optimised_for_event_generation() const
  {
    return !should_optimise_event_generation;
  }
  bool is_optimised_for_event_unweighting() const
  {
    return !should_optimise_event_unweighting;
  }
  bool has_partial_results() const
  {
    return !survey_data.partial_results.empty();
  }
  bool has_partial_max_weights() const
  {
    return !survey_data.partial_max_weights.empty();
  }
  void start_active_helicity_optimisation();
  void stop_active_helicity_optimisation();
  void start_optimisation();
  void stop_optimisation();
  void start_integration();
  void stop_integration();
  void start_iteration();
  void stop_iteration();
  void update_iter_stats(int n_trials, int n_passed);
  void update_iter_weights(double weight, double ps_bias = 1.0);
  void add_helicity_training_data_to_flavour_process(int,double);
  void report_run_statistics() const;
  bool training_has_saturated() const;
  double expected_efficiency() const { return survey_data.expected_efficiency; }

  // optimisation
  // TODO: These member variables should not be exposed. Finish porting
  // integration-specific data to Process_integrator to resolve this.
  Process_survey_data survey_data;
  bool optimising {false};
  bool integrating {false};

  // max epsilon used in the unweighting for this process
  double max_eps {0.01};

private:
  // Initialisation helpers
  void initialise_and_validate_processes_from_settings(Settings&);
  void initialise_and_validate_helicity_handling(Settings&);
  void initialise_and_validate_phase_space_generators(Settings&);

  // Helpers to add processes using a file or parton process specification
  void add_processes_from_file_spec(const Settings&, std::string);
  void add_flavour_process(const Settings&, const Flavour_process_spec&);
  bool is_process_with_particles_valid(const Flavour_process_spec&) const;

  // Helpers for writing to the cache
  void write_event_unweighting_info_to_file();
  void write_event_generation_info_to_file();
  void write_process_information_to_cache();

  // process information
  std::string _uid;
  Paths::Process_paths _paths;
  int _n_procs {0};
  int n {0};
  int n_max_quark_pairs {std::numeric_limits<int>::max()};

  // Flavor process group selection
  int _current {-1};
  int _last {-1};
  int _next {-1};
  int _fixed_index {-1};
  bool needs_reset {false};
  Pepper::Process_treatment _treatment {Pepper::Process_treatment::sampled};
  std::vector<double> selection_weights;

  // flavour process groups (in each of the following vectors,
  // there is one entry per flavour process group)
  std::vector<Flavour_process> procs;
  std::vector<Permutations> perms;
  std::vector<Colour_summer> colour_summers;
  std::vector<Helicity_configurations_mask> helicities_masks;
  std::vector<std::unique_ptr<Phase_space_generator>> ps_gens;
  std::vector<Unweighter> unweighters;

  // optimisation
  bool should_optimise_active_helicities {true};
  bool should_optimise_event_generation {true};
  bool should_optimise_event_unweighting {true};
  bool should_write_cached_results {true};

  // debugging
  bool dummy_averaging_factors_enabled {false};
  bool dummy_symmetry_factors_enabled {false};
};

#endif
