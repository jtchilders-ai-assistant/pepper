/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2024 Joshua Isaacson
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SETTINGS_H
#define PEPPER_SETTINGS_H

#include "diagnostics.h"
#include "helicity_configurations.h"
#include "math.h"
#include "monte_carlo.h"
#include "print.h"

#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "src/compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <cereal/types/map.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/string.hpp>
PEPPER_SUPPRESS_WARNINGS_POP
#include "cereal_filesystem.h" // IWYU pragma: keep

class Argument_parser;

struct Standard_model_settings {

  bool particle_data_empty() const
  {
    return active_particles.empty() && masses.empty() && decay_widths.empty();
  }

  // EW couplings, and mixing angles
  Electroweak_scheme ew_scheme {Electroweak_scheme::gmu};
  Gmu_cms_alpha_qed_convention gmu_cms_alpha_qed_convention {
      Gmu_cms_alpha_qed_convention::abs};
  double alpha_em {1.0 / 128.802223295};
  double sin2_theta_w {0.23155};
  double GF {1.16639e-5};

  // Particle data: being enabled, masses, and widths
  std::map<Ptcl_num, bool> active_particles;
  std::map<Ptcl_num, double> masses;
  std::map<Ptcl_num, double> decay_widths;

  // If you add a member variable, consider to also add it to serialize().

  template <class Archive> void serialize(Archive& ar)
  {
    ar(ew_scheme,
       gmu_cms_alpha_qed_convention,
       alpha_em,
       sin2_theta_w,
       GF,
       active_particles,
       masses,
       decay_widths);
  }
};

struct Phase_space_settings {
  struct Vegas_settings {
    int n_bins {100};
    double alpha {0.8};
    // If you add a member variable, consider to also add it to serialize().
    template <class Archive> void serialize(Archive& ar)
    {
      ar(n_bins, alpha);
    }
  };

  struct Warmup_settings {
    int n_iter {10};
    double n_nonzero_min {10000.0};
    double n_nonzero_min_growth_factor {1.0};
    // The convergence-based stopping criterion is disabled by default
    // (threshold = 0.0) and is currently only supported for the optimisation
    // stage; when it is enabled, n_iter acts as a maximum instead of a fixed
    // number of iterations.
    double convergence_threshold {0.0};
    int n_converged_iter {3};
    // If you add a member variable, consider to also add it to serialize().
    template <class Archive> void serialize(Archive& ar)
    {
      ar(n_iter, n_nonzero_min, n_nonzero_min_growth_factor,
         convergence_threshold, n_converged_iter);
    }
  };

  std::string generator {"Basic Chili"};
  std::string optimiser {"Vegas"};
  Vegas_settings vegas;
  bool write_cached_results {true};
  bool use_cached_results_if_possible {true};
  std::filesystem::path cache_path {"pepper_cache"};
  bool integration_info_output_enabled {false};
  bool helicity_integrator_enabled {true};
  Warmup_settings optimisation {15, 1e4, 1.0};
  Warmup_settings integration {3, 5e4, 1.0};
  std::string bias {"None"};
  // If you add a member variable, consider to also add it to serialize().

  template <class Archive> void serialize(Archive& ar)
  {
    ar(generator,
       optimiser,
       vegas,
       write_cached_results,
       use_cached_results_if_possible,
       cache_path,
       integration_info_output_enabled,
       helicity_integrator_enabled,
       optimisation,
       integration,
       bias);
  }
};

struct Cuts_settings {
  double pT_min {20.0};
  double y_max {std::numeric_limits<double>::infinity()};
  double dR_min {0.4};
  double e_cms {13600};
  // Invariant mass of lepton-antilepton or lepton-antineutrino pairs
  double ll_m2_min {1.0};
  double ll_m2_max {std::numeric_limits<double>::infinity()};
  double ll_pT_min {0.0};
  // If you add a member variable, consider to also add it to serialize().
  template <class Archive> void serialize(Archive& ar)
  {
    ar(pT_min, y_max, dR_min, e_cms, ll_m2_min, ll_m2_max, ll_pT_min);
  }
};

/** \brief Main settings struct.
 *
 *  This struct handles all settings that can be changed by the user.
 *
 *  This includes the definition of defaults.
 */
struct Settings {

  Settings();
  void resolve_device_specific_settings();
  void resolve_mpi_rank_dependent_settings();
  void mpi_sync();

  // main settings
  std::vector<std::string> process_specs;
  int n_max_quark_pairs {std::numeric_limits<int>::max()};
  long batch_size {8};
  long cpu_batch_size {-1};
  long gpu_batch_size {-1};
  MC_targets mc_targets;
  // Generate independent events by planning pools of batches, see Event_pool.
  bool independent_events_enabled {false};
  long n_batches_per_pool {1000};
  // Limit on the host memory for the events of a pool, in bytes per rank
  long event_pool_memory {1024L * 1024 * 1024};
  Helicity_settings helicity_settings;
  Msg::Colourfulness msg_colourfulness {Msg::colourfulness};
  Msg::Verbosity msg_verbosity {Msg::verbosity};
  std::string device_id_spec {"-1"};
  int device_id {-1};
  int seed_offset {0};
  Pepper::Scale_setter_spec scale2 {};
  double e_cms {13600};
  double max_eps {0.01};
  // Stop after process setup (find_active_helicity_configurations + writing
  // the resolved runcard). Lets the user inspect the resolved settings
  // without waiting for the full run to complete.
  bool init_only {false};
  // If you add a member variable, consider to also add it to serialize().

  // dev settings
  bool me2_only {false};
  bool dummy_averaging_factors_enabled {false};
  bool dummy_symmetry_factors_enabled {false};
  bool dummy_colour_factors_allowed {false};
  bool deterministic_random_numbers_enabled {true};
  Diagnostics diagnostics {Diagnostic::none};
  std::string diagnostics_path {"pepper_diagnostics"};
  // If you add a member variable, consider to also add it to serialize().

  // events settings
  std::string event_input_path;
  std::string event_output_path;
  bool event_output_disabled {false};
  bool lhef_event_output_enabled {false};
  bool zero_weight_event_output_enabled {false};
  bool unweighting_disabled {false};
  bool particles_output_enabled {true};
  bool leading_colour_flow_output_enabled {true};
  bool random_numbers_output_enabled {false};
  // Target size in bytes of the in-memory event cache of the event writer,
  // per MPI rank. The writer derives from it how many events (or batches of
  // events) it caches before flushing them to disk. Zero means that the cache
  // is unbounded, i.e. that all events are held in memory until the writer is
  // finalised. Only the HDF5 writer caches events at the moment.
  long event_cache_size {64000000};
  // If you add a member variable, consider to also add it to serialize().

  // phase-space settings
  Phase_space_settings phase_space;

  // Model settings
  Standard_model_settings sm_params;
  double fixed_alpha_s {-1.0}; /// "-1.0" -> dynamically set using LHAPDF

  // PDF settings
  bool pdf_disabled {false};
  std::string pdfset {"NNPDF30_nlo_as_0118"};
  int pdfmember {0};

  // selector settings
  Cuts_settings cuts;

  // NLO settings
  struct NLOSettings {
    bool enabled {false};
    std::string mode {"full"}; // full | born | vi | real
    double mu_r_factor {1.0};
    double mu_f_factor {1.0};
    template <class Archive> void serialize(Archive& ar)
    {
      ar(enabled, mode, mu_r_factor, mu_f_factor);
    }
  } nlo;

  // other settings
  std::filesystem::path data_path;

  // If you add a member variable, consider to also add it to serialize().

  template <class Archive> void serialize(Archive& ar)
  {
    ar(// main settings
       process_specs,
       n_max_quark_pairs,
       batch_size,
       cpu_batch_size,
       gpu_batch_size,
       mc_targets,
       independent_events_enabled,
       n_batches_per_pool,
       event_pool_memory,
       helicity_settings,
       msg_colourfulness,
       msg_verbosity,
       device_id_spec,
       device_id,
       seed_offset,
       scale2,
       e_cms,
       max_eps,
       init_only,
       // dev settings
       me2_only,
       dummy_averaging_factors_enabled,
       dummy_symmetry_factors_enabled,
       dummy_colour_factors_allowed,
       deterministic_random_numbers_enabled,
       diagnostics,
       diagnostics_path,
       // events settings
       event_input_path,
       event_output_path,
       event_output_disabled,
       lhef_event_output_enabled,
       zero_weight_event_output_enabled,
       unweighting_disabled,
       particles_output_enabled,
       leading_colour_flow_output_enabled,
       random_numbers_output_enabled,
       event_cache_size,
       // phase-space settings
       phase_space,
       // Standard Model settings
       sm_params,
       fixed_alpha_s,
       // PDF settings
       pdf_disabled,
       pdfset,
       pdfmember,
       // selector settings
       cuts,
       // NLO settings
       nlo,
       // other settings
       data_path
    );
  }
};

#endif
