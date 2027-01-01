// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2024 Joshua Isaacson
// SPDX-FileCopyrightText: © 2025 Carla Lopez
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/vec4.h"

#include "generator.h"
#include "colour_summer.h"
#include "helicity_configurations_mask.h"
#include "math.h"
#include "mpi.h"
#include "nlo/nlo_engine.h"
#include "print.h"
#include "process_integrator.h"
#include "run_statistics.h"
#include "settings.h"
#include "shuffle_z_direction.h"
#include "signal_checker.h"
#include "timing.h"

#if HDF5_FOUND
#include "hdf5_writer.h"
#include <highfive/H5File.hpp>
#endif
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

using Pepper::Helicity_treatment;
using Pepper::Process_treatment;

namespace {
// The inclusive e+e- -> q qbar NLO correction implemented in
// src/nlo/nlo_engine.h is only valid for a massless e+e- -> d dbar
// process.  Identify it from the actual flavour content instead of from a
// runcard string so that, in a multi-process run, the constant correction is
// never applied to a different process.
bool is_ee_to_ddbar(const Flavour_process& proc)
{
  if (proc.n_ptcl() != 4)
    return false;
  const Ptcl_num p0 {proc[0]};
  const Ptcl_num p1 {proc[1]};
  const Ptcl_num p2 {proc[2]};
  const Ptcl_num p3 {proc[3]};
  return p0 == -p1 && std::abs(p0) == 11 && p2 == -p3 && std::abs(p2) == 1;
}
} // namespace

Generator::Generator(Settings& s)
    : settings {&s},
      mc_targets {s.mc_targets},
      proc {s},
      event_reader {s.event_input_path},
      rng {s},
      cuts {s.cuts},
      chili_outlier_filter {s.e_cms, s.diagnostics},
      hel_conf {s.helicity_settings, proc.n_ptcl()},
      should_precalculate_all_external_states {hel_conf.settings().treatment ==
                                               Helicity_treatment::summed},
      evt {proc, hel_conf.settings(), s.batch_size,
           proc.ps_generator().n_random_numbers(),
           scale_setter_n_random_numbers(s.scale2)},
      me2_only {s.me2_only},
      scale_setter {create_scale_setter(s.scale2)},
      pdf_and_alpha_s {s},
      ps_settings {s.phase_space},
      diagnostics {s.diagnostics}
{
  if (s.independent_events_enabled)
    n_batches_per_pool = std::max(s.n_batches_per_pool, 1L);
  event_pool_memory = static_cast<size_t>(std::max(s.event_pool_memory, 0L));
  bg.configure_neutral_gauge_boson(proc.n_lepton_pairs());
  initialise_nlo(s);

  if (s.batch_size > 0 && !mc_targets.are_trivial())
    initialise_event_output(s);

  if (scale_setter->is_fixed())
    pdf_and_alpha_s.set_fixed_mu2(scale_setter->fixed_mu2());
}

void Generator::initialise_event_output(const Settings& s)
{
  event_writer = create_event_writer(s, rng);
  if (!event_writer)
    return;
  declare_required_event_data_components(*event_writer, s);
}

void Generator::initialise_nlo(const Settings& s)
{
  if (!s.nlo.enabled)
    return;

  bool has_ee_to_ddbar = false;
  for (int i {0}; i < proc.n_procs(); ++i)
    has_ee_to_ddbar = has_ee_to_ddbar || is_ee_to_ddbar(proc.flavour_process(i));
  if (!has_ee_to_ddbar)
    return;

  if (s.nlo.mode == "born") {
    nlo_weight_factor = 1.0;
    return;
  }
  if (s.fixed_alpha_s <= 0.0) {
    WARN("The e+e- -> d db NLO correction currently requires a fixed "
         "alpha_s; leaving this run at LO.");
    return;
  }

  const double s_hat = s.e_cms * s.e_cms;
  const double mu2 = scale_setter->is_fixed() ? scale_setter->fixed_mu2()
                                              : s_hat;
  const double mu_r = std::sqrt(mu2) * s.nlo.mu_r_factor;
  nlo_weight_factor = pepper::nlo::ee2j_weight_factor(
      s_hat, mu_r, s.fixed_alpha_s, s.nlo.mode);
  INFO("NLO e+e- -> d db: mode = ", s.nlo.mode, ", alpha_s = ",
       s.fixed_alpha_s, ", mu_r = ", mu_r,
       " GeV, inclusive weight factor = ", nlo_weight_factor);
}

void Generator::declare_required_event_data_components(
    const Event_writer& writer, const Settings& s)
{
  // The component bitmask is only ever OR'ed into, so re-declaring the same
  // components for a later writer is idempotent and safe.
  if (writer.prints_leading_colour_information())
    evt.add_required_nonzero_event_data_components(
        Event_data_component::leading_colour_configuration);
  if (writer.prints_pdf_information())
    evt.add_required_nonzero_event_data_components(
        Event_data_component::pdf_information);
  if (writer.prints_random_number_information()) {
#if HELICITY_BLOCK_SIZE > 1
    if (s.helicity_settings.treatment == Helicity_treatment::sampled &&
        s.batch_size > 1) {
      WARN("Random number output is enabled, but event batch size (= ",
           s.batch_size, ") > 1. Blocks of ", HELICITY_BLOCK_SIZE,
           " will share the same random number used for helicity sampling."
           " If you need uncorrelated helicity sampling,"
           " then the event batch size must be set to 1."
           " Please contact the authors for additional information.");
    }
#else
    (void)s;
#endif
    evt.add_required_nonzero_event_data_components(
        Event_data_component::random_numbers);
    evt.add_required_nonzero_event_data_components(
        Event_data_component::jacobian_psi);
  }
  mc_targets.should_finish_with_nonzero_batch =
      !(writer.prints_zero_events() || writer.wants_zero_batches());
}

Generator::~Generator()
{
  using namespace Timing;
  register_duration({Task::Event_generation, Task::Output},
                    write_events_duration);
  register_duration({Task::Event_generation, Task::Recursion},
                    recursion_duration);
  register_duration({Task::Event_generation, Task::Recursion, Task::ME2_update},
                    me2_update_duration);
  register_duration({Task::Event_generation, Task::Phase_space},
                    phase_space_duration);
  register_duration(
      {Task::Event_generation, Task::Phase_space, Task::Momenta_and_weights},
      fill_p_and_do_first_ps_w_update_duration);
  register_duration(
      {Task::Event_generation, Task::Phase_space, Task::Update_weights},
      phase_space_weights_duration);

  using namespace Run_statistics;
  if (diagnostics & Diagnostic::negative_events)
    register_occurences("Negative events", n_negative);
  if (diagnostics & Diagnostic::nan_events)
    register_occurences("NaN events", n_nan);
}

void Generator::find_active_helicity_configurations()
{
  if (proc.has_optimised_active_helicities())
    return;
  Kokkos::Profiling::pushRegion(__func__);

  proc.start_active_helicity_optimisation();

  VERBOSE("");
  STATUS("Run helicity configuration optimization ...");

  // Make a copy of the main event loop's helicity settings, as we might need
  // to some adjustments next.
  Helicity_settings hel_settings {hel_conf.settings()};

  if (hel_settings.treatment == Helicity_treatment::fixed) {
    // For now, we only optimise to filter out non-zero helicity
    // configuration. Hence, if a fixed configuration is to be used, there is
    // nothing to do.
    proc.stop_active_helicity_optimisation();
    Kokkos::Profiling::popRegion();
    return;
  }

  if (hel_settings.treatment == Helicity_treatment::sampled)
    // If the main event loop is supposed to sample helicities, we have to
    // switch to summing here to ensure that we test all helicities,
    // even with a single test event.
    hel_settings.treatment = Helicity_treatment::summed;

  // Otherwise, we just use the helicity settings of the main event loop.
  // Note that this is essential for cached summing, because
  // we must test both helicity alternatives before deciding
  // if their *sum* gives zero, only then can we safely disable the
  // configuration.

  rng.reset(Rng_stage::warmup);
  proc.ps_generator().reset_rng();

  // Use custom objects configured for helicity summing, and average |ME_h|^2
  // for each helicity configuration h over phase-space points. Each helicity
  // block gets its own configuration, so a batch evaluates many at once.
  Helicity_configurations _hel_conf {hel_settings, proc.n_ptcl()};
  const int n_events {std::max(HELICITY_BLOCK_SIZE, evt.h.batch_size)};
  Event_handle _evt {proc, hel_settings, n_events,
                     proc.ps_generator().n_random_numbers(),
                     scale_setter_n_random_numbers(settings->scale2)};

  const Pepper::Process_treatment proc_treatment {proc.treatment()};
  proc.set_treatment(Process_treatment::summed);

  const int n_helicities {_hel_conf.n_helicities()};
  std::vector<std::vector<double>> me2_sums(
      proc.n_procs(), std::vector<double>(n_helicities, 0.0));
  std::vector<std::vector<int>> n_points(
      proc.n_procs(), std::vector<int>(n_helicities, 0));
  // Give up if no phase-space point is accepted for a large number of trials
  // in a row, e.g. if the phase-space generator can not generate points that
  // pass the cuts, instead of looping forever.
  constexpr long max_n_rejected_points {1'000'000};
  long n_rejected_points {0};
  bool all_done {false};
  while (!all_done) {
    rng.fill(_evt);
    _evt.reset_weights();

    // We can use the same phase-space points for all flavor channels
    // of our process. Hence let's fill them and check cuts once for all.
    proc.reset();
    proc.advance(_evt, rng);
    fill_momenta_and_apply_cuts(_evt);
    if (_evt.n_nonzero() == 0) {
      n_rejected_points += _evt.h.batch_size;
      if (n_rejected_points >= max_n_rejected_points)
        throw std::runtime_error {
            "The helicity configuration optimization did not find any "
            "phase-space point with a non-zero weight in " +
            std::to_string(n_rejected_points) +
            " trials. Check that the cuts can be passed, and that the "
            "phase-space generator supports them (e.g. Chili requires a "
            "minimum jet transverse momentum)."};
      continue;
    }
    n_rejected_points = 0;
    _evt.pull_weights_from_device();

    all_done = true;
    for (proc.reset(); proc.advance(_evt, rng);) {
      const int p {proc.current()};
      std::vector<int> missing_confs;
      for (int h {0}; h < n_helicities; ++h)
        if (proc.helicity_mask().enabled(h) &&
            n_points[p][h] < HELICITY_BLOCK_SIZE)
          missing_confs.push_back(h);
      if (missing_confs.empty())
        continue;
      all_done = false;

      for (int b {0}; b < _evt.h.n_helicity_blocks; ++b)
        _evt.h.hel_conf_idx(b) = missing_confs[b % missing_confs.size()];
      Kokkos::deep_copy(_evt.device.hel_conf_idx, _evt.h.hel_conf_idx);

      _hel_conf.precalculate_all_external_states(_evt);
      Colour_summer::reset_sums(_evt);
      perform_colour_sum(_evt, _hel_conf);
      _evt.pull_me2_from_device();
      for (int i {0}; i < _evt.h.batch_size; ++i) {
        const int h {_evt.h.hel_conf_idx(i / HELICITY_BLOCK_SIZE)};
        me2_sums[p][h] += _evt.h.me2(i);
        if (_evt.h.w(i) != 0.0)
          ++n_points[p][h];
      }
    }
  }

  // Analytically vanishing configurations give rounding noise of <~1e-27
  // relative to the largest one; physical ones drop by ~1e-2 per extra gluon.
  constexpr double relative_threshold {1e-20};
  for (proc.reset(); proc.advance(_evt, rng);) {
    const int proc_idx {proc.current()};
    std::vector<double> me2(n_helicities, 0.0);
    for (int i {0}; i < n_helicities; ++i)
      if (n_points[proc_idx][i] > 0)
        me2[i] = me2_sums[proc_idx][i] / n_points[proc_idx][i];
    double max_me2 {0.0};
    for (int i {0}; i < n_helicities; ++i)
      max_me2 = std::max(max_me2, me2[i]);
    for (int i {0}; i < n_helicities; ++i) {
      const bool is_zero {me2[i] <= relative_threshold * max_me2};
      if (Mpi::is_main_rank() && Msg::verbosity >= Msg::Verbosity::debug) {
        print(Msg::label_prefix, MARK_DEBUG, std::setw(3), i, " (");
        for (int p {0}; p < evt.h.n_ptcl; ++p) {
          print(calculate_helicity(i, p));
        }
        print("): ");
        if (is_zero)
          println(Msg::red, "inactive", Msg::reset);
        else
          println(Msg::green, "active", Msg::reset);
      }
      if (is_zero) {
        // Configure the *proper* helicity configurations object
        // to ignore this helicity configuration
        // since the corresponding color-summed ME evaluates to zero.
        proc.set_helicity_enabled(i, false);
      }
      // NOTE: Do not activate helicity configurations
      // that have already been disabled.
      // This might be the case when cached_summing is used,
      // because the Helicity_configurations object
      // will have already disabled some of its configs.
    }

    if (proc.n_active_helicities() < 1) {
      ERROR("All helicity configurations gave a vanishing amplitude during "
            "optimization for `" +
            proc.current_uid() +
            "'. This indicates that this process is invalid.");
      std::exit(1);
    }

    VERBOSE(proc.current_uid(), " -> ",
            proc.n_active_helicities(), " of ", hel_conf.n_helicities(),
            " helicity configurations are active");
  }

  proc.stop_active_helicity_optimisation();

  // reset everything
  proc.set_treatment(proc_treatment);
  proc.full_reset();

  VERBOSE("Done");
  Kokkos::Profiling::popRegion();
}

void Generator::fill_random_numbers(Event_handle& _evt)
{
  Kokkos::Profiling::pushRegion(__func__);
  rng.fill(_evt);
#if !KOKKOS_LHAPDF_FOUND
  // In case the KOKKOS LHAPDF version is not used, we should fall back to
  // the CPU LHAPDF version
  if (Kokkos::device_id() != -1 && pdf_and_alpha_s.pdf_enabled()) {
    WARN_ONCE(
        "Pulling random numbers for flavor process selection from "
        "device due to missing device implementation. To avoid this, "
        "configure Pepper with an LHAPDF version featuring device support.");
    evt.pull_flav_proc_random_numbers_from_device();
  }
#endif
  Kokkos::Profiling::popRegion();
}

void Generator::fill_momenta_and_apply_cuts(Event_handle& _evt)
{
  Kokkos::Profiling::pushRegion(__func__);
  Timer timer;
  if (proc.ps_generator().is_host_only()) {
    _evt.pull_phase_space_weights_from_device();
  }
  proc.ps_generator().fill_p_and_do_first_ps_w_update(_evt);
  if (proc.ps_generator().is_host_only()) {
    // When Pairing pepper with a host-only PS generator, we need to push
    // the momenta and weights to the device for the remaining processing
    _evt.push_momenta_to_device();
    _evt.push_x12_to_device();
    _evt.push_phase_space_weights_to_device();
  }
  fill_p_and_do_first_ps_w_update_duration += timer.elapsed();
  if (proc.ps_generator().requires_chili_outlier_filter()) {
    chili_outlier_filter.run(_evt);
  }
  cuts.fill(_evt);
  if (proc.ps_generator().allows_phase_space_biasing()) {
    // It is important that this happens only after the Chili outliers
    // have been removed to make sure that potential NaNs
    // have been filtered out.
    proc.ps_generator().bias_phase_space(_evt);
  }
  phase_space_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
}

void Generator::report_run_statistics(
    const MC_batch_generation_data& batch_gen_data,
    const Progress::Event_generation_observer& progress_observer) const
{
  if (Msg::verbosity >= Msg::Verbosity::verbose) {
    double ps_eff {1.0};
    if (batch_gen_data.result.n_trials > 0) {
      ps_eff = static_cast<double>(batch_gen_data.result.n_nonzero_after_cuts) /
               static_cast<double>(batch_gen_data.result.n_trials);
    }

    double unw_eff {1.0};
    if (batch_gen_data.result.n_nonzero_after_cuts > 0) {
      unw_eff = static_cast<double>(batch_gen_data.result.n_nonzero) /
                static_cast<double>(batch_gen_data.result.n_nonzero_after_cuts);
    }

    VERBOSE(" -> phase-space efficiency: ", ps_eff * 100.0, " %");
    if (proc.unweighter().enabled()) {
      VERBOSE(" -> unweighting efficiency: ", unw_eff * 100.0, " %");
#if !CUDA_FOUND
      VERBOSE(" -> no. of overweight events: ", evt.h.n_overweight());
      VERBOSE(" -> max. overweight: ", evt.h.max_overweight());
#endif
    }
    double kish {batch_gen_data.result.kish_sample_size()};
    VERBOSE(" -> Kish sample size: ", kish, " (",
            kish / batch_gen_data.result.n_nonzero * 100.0, " %)");
  }

  if (Msg::verbosity >= Msg::Verbosity::info) {
    const double elapsed_s {progress_observer.elapsed_s()};
    {
      // Calculating n_events can easily result in an integer overflow.
      // Therefore, we immediately cast to double.
      const double n_events {static_cast<double>(batch_gen_data.batch) *
                             evt.h.batch_size};
      const double elapsed_s_per_event {elapsed_s / n_events};
      INFO(" -> Time per weighted event: ", elapsed_s_per_event, "s (",
           3600.0 / elapsed_s_per_event, " events per hour)");
    }
    if (proc.unweighter().enabled()) {
      const double n_events {
          static_cast<double>(batch_gen_data.result.n_nonzero)};
      if (n_events == 0) {
        INFO(" -> Time per unweighted event: Unknown"
             " (no unweighted events generated)");
      }
      else {
        const double elapsed_s_per_event {elapsed_s / n_events};
        INFO(" -> Time per unweighted event: ", elapsed_s_per_event, "s (",
             3600.0 / elapsed_s_per_event, " events per hour)");
      }
    }
  }
}

void Generator::optimise_event_generation()
{
  if (proc.is_optimised_for_event_generation() ||
      ps_settings.optimisation.n_iter < 1)
    return;
  Kokkos::Profiling::pushRegion(__func__);

  VERBOSE("");
  STATUS("Optimize event sampling ...");

  const int batch_size {evt.h.batch_size};
  if (batch_size < 1) {
    ERROR("Optimization can not be done with batch size < 1.");
    std::exit(-1);
  }

  proc.start_optimisation();

  double n_nonzero_min {ps_settings.optimisation.n_nonzero_min};
  n_nonzero_min = rescaled_n_nonzero_min(n_nonzero_min);

  // Set up objects that observe and statistically analyze the iterations.
  Progress::Optimisation_observer progress_observer {
      ps_settings.optimisation.n_iter,
      ps_settings.optimisation.n_nonzero_min_growth_factor};
  progress_observer.set_formatter(optimization_results_formatter);
  Common_mean_estimator mean_estimator;
  mean_estimator.reserve(ps_settings.optimisation.n_iter);
  Convergence_checker convergence_checker {
      ps_settings.optimisation.convergence_threshold,
      ps_settings.optimisation.n_converged_iter};
  Signal_checker signal_checker {
      static_cast<size_t>(std::max(1, 100 / batch_size))};

  std::ofstream summary_ofstream;
  if (diagnostics & Diagnostic::optimisation) {
    // Write out additional iteration data
    summary_ofstream.open(proc.process_diagnostics() + "/optimisation.csv");
    summary_ofstream << "itn, xs, xs_err, wgt_avg, wgt_avg_err, chi2/dof, Q\n";
  }

  for (int n_iter {0}; n_iter < ps_settings.optimisation.n_iter ||
                       !proc.training_has_saturated();
       n_iter++) {

    proc.start_iteration();
    progress_observer.start_step();

    while (proc.survey_data.iter_result.n_nonzero <
           static_cast<long>(std::ceil(n_nonzero_min))) {

      if (signal_checker.check())
        goto optimization_interrupted;

      fill_random_numbers(evt);

      for (proc.reset(); proc.advance(evt, rng);) {
        evt.reset_weights();
        evt.reset_phase_space_weights();
        fill_momenta_and_apply_cuts(evt);
        int n_passed = evt.n_nonzero();
        // TODO: Add shortcut in case there are zero events that passed the cuts.
        if (n_passed != 0) {
          evaluate_points(evt);
        }
        proc.update_iter_stats(batch_size, n_passed);

        evt.pull_weights_from_device();
        evt.pull_biases_from_device();

        // Pull active helicity configurations if needed for optimising
        // the sampling over them.
        const bool should_train_helicity_sampling {
            n_passed != 0 &&
            hel_conf.settings().treatment == Helicity_treatment::sampled};
        if (should_train_helicity_sampling) {
          evt.pull_active_helicity_configuration_indexes_from_device();
        }

        for (int i {0}; i < batch_size; ++i) {
          if (should_train_helicity_sampling) {
            // Add helicity optimisation data.
            int b = i / HELICITY_BLOCK_SIZE;
            proc.add_helicity_training_data_to_flavour_process(
                evt.h.active_hel_conf_idx(b), evt.h.w(i) * evt.h.ps_bias(i));
          }
          // Update Monte-Carlo statistics.
          proc.update_iter_weights(evt.h.w(i), evt.h.ps_bias(i));
        }

        // Add phase-space optimisation data.
        if (!me2_only) {
          proc.ps_generator().add_training_data(evt);
        }
      }

      // Give transient per-batch feedback on the ongoing step, based on the
      // data gathered on this rank so far (the local iteration data has not
      // been MPI-reduced yet at this point).
      if (Mpi::is_main_rank()) {
        MC_result live_result {proc.survey_data.unbiased_result};
        live_result += proc.survey_data.unbiased_iter_result;
        progress_observer.print_live_info(
            live_result, n_iter + 1, proc.survey_data.iter_result.n_nonzero,
            static_cast<long>(std::ceil(n_nonzero_min)), Mpi::n_ranks() > 1);
      }
    }

    proc.stop_iteration();

    mean_estimator.add_observation(proc.survey_data.unbiased_iter_result);

    if (Mpi::is_main_rank()) {
      progress_observer.print_info(proc.survey_data.unbiased_result,
                                   n_iter + 1);
      print_integration_info(progress_observer.elapsed_s());
      if (summary_ofstream.is_open()) {
        summary_ofstream << n_iter + 1 << ", "
                         << proc.survey_data.unbiased_iter_result.mean() << ", "
                         << proc.survey_data.unbiased_iter_result.stddev()
                         << ", " << mean_estimator.mean() << ", "
                         << mean_estimator.stddev() << ", "
                         << mean_estimator.chi2() / mean_estimator.dof() << ", "
                         << mean_estimator.qvalue() << '\n';
      }
    }

    n_nonzero_min *= ps_settings.optimisation.n_nonzero_min_growth_factor;
    if (ps_settings.helicity_integrator_enabled &&
        hel_conf.settings().treatment == Helicity_treatment::sampled)
      proc.optimise_helicity_selection_weights();
    proc.set_selection_weights_from_variances();

    // Check for an early stop due to convergence, using the intensive
    // integrand error of the iteration, which is independent of the number of
    // points per iteration (relevant when n_nonzero_min_growth_factor > 1).
    // unbiased_iter_result has been MPI-summed in stop_iteration, hence the
    // decision to break is consistent across all ranks. The saturation
    // requirement ensures that no process is left without nonzero points.
    const MC_result& iter_res {proc.survey_data.unbiased_iter_result};
    convergence_checker.add_observation(iter_res.integrand_stddev() /
                                        std::abs(iter_res.mean()));
    if (convergence_checker.has_converged() && proc.training_has_saturated()) {
      if (Mpi::is_main_rank())
        INFO(" -> Phase-space optimization converged after ", n_iter + 1,
             " iteration", n_iter > 0 ? "s" : "");
      break;
    }

  } // end iter loop

optimization_interrupted:
  // finalise
  proc.set_selection_weights_from_variances();
  proc.stop_optimisation();

  signal_checker.throw_if_interrupted();

  // reset everything
  proc.full_reset();

  VERBOSE("Done");
  Kokkos::Profiling::popRegion();
}

void Generator::setup_and_optimise_event_unweighting()
{
  if (proc.is_optimised_for_event_unweighting())
    return;
  Kokkos::Profiling::pushRegion(__func__);

  VERBOSE("");
  STATUS("Optimize event unweighting ...");

  const int batch_size {evt.h.batch_size};
  if (batch_size < 1) {
    ERROR("Optimization can not be done with batch size < 1.");
    std::exit(-1);
  }

  Process_integrator integrator{proc, diagnostics};
  integrator.start();

  double n_nonzero_min {ps_settings.integration.n_nonzero_min};
  n_nonzero_min = rescaled_n_nonzero_min(n_nonzero_min);

  // we want at least one batch for each subprocess in each iteration
  proc.enforce_minimum_selection_weight(
      batch_size * proc.survey_data.phase_space_efficiency / n_nonzero_min);

  // If the phase-space optimisation has not been run, there are no partial mean
  // absolute weights. These are required by the integrator to scale the weight
  // histograms used to apply the epsilon prescription for the weight maximum
  // determination. In this case we set n_iter_start to a negative value,
  // to trigger a warm-up phase to fill the partial mean absolute weights.
  int n_iter_start {0};
  if (proc.survey_data.partial_mean_abs_weights.empty()) {
    proc.survey_data.partial_mean_abs_weights.resize(proc.n_procs());
    n_iter_start = -1;
  }

  // Set up objects that observe the iterations and check for conditions.
  Progress::Optimisation_observer progress_observer {
      ps_settings.integration.n_iter,
      ps_settings.integration.n_nonzero_min_growth_factor};
  progress_observer.set_formatter(optimization_results_formatter);
  Signal_checker signal_checker {
      static_cast<size_t>(std::max(1, 100 / batch_size))};

  for (int n_iter {n_iter_start};
       n_iter < ps_settings.integration.n_iter || !integrator.has_saturated();
       n_iter++) {

    integrator.start_iteration();
    progress_observer.start_step();

    while (proc.survey_data.iter_result.n_nonzero <
           static_cast<long>(std::ceil(n_nonzero_min))) {

      if (signal_checker.check())
        goto integration_interrupted;

      fill_random_numbers(evt);

      for (proc.reset(); proc.advance(evt, rng);) {
        evt.reset_weights();
        evt.reset_phase_space_weights();
        fill_momenta_and_apply_cuts(evt);
        int n_passed = evt.n_nonzero();
        if (n_passed != 0) {
          evaluate_points(evt);
        }
        proc.update_iter_stats(batch_size, n_passed);

        evt.pull_weights_from_device();
        evt.pull_biases_from_device();

        for (int i {0}; i < batch_size; ++i) {
          if (n_iter >= 0) {
            // Update Monte-Carlo statistics.
            integrator.add_weight(evt.h.w(i), evt.h.ps_bias(i));
          }
          else {
            // If we are still doing warm-up, we bypass the integrator
            // and update process Monte-Carlo statistics only.
            proc.integrating = false;
            proc.update_iter_weights(evt.h.w(i), evt.h.ps_bias(i));
            proc.integrating = true;
          }
        }
      }

      // Give transient per-batch feedback on the ongoing step, based on the
      // data gathered on this rank so far (the local iteration data has not
      // been MPI-reduced yet at this point).
      if (n_iter >= 0 && Mpi::is_main_rank()) {
        MC_result live_result {proc.survey_data.unbiased_result};
        live_result += proc.survey_data.unbiased_iter_result;
        progress_observer.print_live_info(
            live_result, n_iter + 1, proc.survey_data.iter_result.n_nonzero,
            static_cast<long>(std::ceil(n_nonzero_min)), Mpi::n_ranks() > 1);
      }
    }

    integrator.stop_iteration();

    // Past n_iter the loop only continues because some process has no nonzero
    // point yet. Name them, instead of spinning without explanation.
    if (n_iter >= ps_settings.integration.n_iter &&
        !integrator.has_saturated()) {
      std::string unreached;
      for (int i {0}; i < proc.n_procs(); ++i) {
        if (proc.survey_data.partial_results[i].sum == 0.0)
          unreached += " " + std::to_string(i);
      }
      WARN_ONCE("Integration is running past n_iter because process(es)",
                unreached, " have not received a single nonzero point. If the"
                " selection weights do not sum to one these are unreachable and"
                " the run will never terminate; check for a preceding"
                " minimum-selection-weight warning.");
    }

    if (n_iter >= 0) {
      if (Mpi::is_main_rank()) {
        progress_observer.print_info(proc.survey_data.unbiased_result,
                                     n_iter + 1);
        print_integration_info(progress_observer.elapsed_s());
      }
      n_nonzero_min *= ps_settings.integration.n_nonzero_min_growth_factor;
    }
    else {
      if (Mpi::is_main_rank()) {
        INFO("Warm-up step: ", proc.survey_data.unbiased_result);
        print_integration_info(progress_observer.elapsed_s());
      }
      if (n_iter + 1 == 0) {
        // this has been the last warm-up iteration,
        // calculate mean absolute weights
        // that are required for weight histogram scaling ...
        proc.survey_data.update_partial_mean_abs_weights();
        // ... and reset results and progress
        progress_observer.reset();
        proc.start_integration();
      }
    }

  } // end iter loop

integration_interrupted:
  integrator.stop();

  signal_checker.throw_if_interrupted();

  VERBOSE("Done");
  Kokkos::Profiling::popRegion();
}

double Generator::rescaled_n_nonzero_min(double n_nonzero_min) const
{
  Kokkos::Profiling::pushRegion(__func__);
  // rescale n_nonzero_min by the number of distinct "buckets" of the
  // Monte-Carlo
  if (ps_settings.helicity_integrator_enabled &&
      hel_conf.settings().treatment == Helicity_treatment::sampled) {
    const int total_n_active_helicities {proc.total_n_active_helicities()};
    VERBOSE("Rescale n_nonzero_min by total number of distinct flavor and "
            "helicity configurations (",
            total_n_active_helicities, "): ", n_nonzero_min, " -> ",
            n_nonzero_min * total_n_active_helicities);
    n_nonzero_min *= total_n_active_helicities;
  }
  else {
    const int n_procs {proc.n_procs()};
    VERBOSE("Rescale n_nonzero_min by number of distinct flavor configurations (",
            n_procs, "): ", n_nonzero_min, " -> ", n_nonzero_min * n_procs);
    n_nonzero_min *= n_procs;
  }
  // rescale n_nonzero_min by the inverse of the number of ranks
  n_nonzero_min /= Mpi::n_ranks();
  Kokkos::Profiling::popRegion();
  return n_nonzero_min;
}

void Generator::print_integration_info(double elapsed_s) const
{
  Kokkos::Profiling::pushRegion(__func__);
  if (Mpi::is_main_rank()) {
    int idx = 0;
    for (const auto& res : proc.survey_data.unbiased_partial_results) {
      double rel_unc {1.0};
      if (res.mean() != 0.0)
        rel_unc = res.stddev() / res.mean();
      if (Msg::verbosity > Msg::Verbosity::info) {
        std::cerr << Msg::label_prefix << " -> " << proc[idx].uid() << " "
                  << Msg::green << res.mean() << " +- " << res.stddev() << " pb"
                  << Msg::reset << " (" << rel_unc * 100.0 << " %"
                  << ")\n";
      }
      idx++;
    }
  }

  if (Mpi::is_main_rank() && ps_settings.integration_info_output_enabled) {
    const auto oldprecision = std::cout.precision(12);
    const MC_result& result {proc.survey_data.unbiased_result};
    std::cout << "sum_w: " << result.sum
              << ", sum_w2: " << result.sum2
              << ", time elapsed: " << elapsed_s << " s"
              << ", n_nonzero: " << result.n_nonzero
              << " of " << result.n_trials << "\n";
    std::cout.precision(oldprecision);
  }
  Kokkos::Profiling::popRegion();
}

void Generator::initialise_io_for_batch_generation()
{
  event_reader.initialise();
  event_reader.validate(mc_targets, evt, proc, hel_conf.settings().treatment);

  if (event_writer) {
    event_writer->set_expected_n_batches(expected_n_batches());
    event_writer->initialise(proc, pdf_and_alpha_s);
  }
}

void Generator::finalise_io_for_batch_generation(MC_batch_generation_data batch_gen_data)
{
  if (event_writer)
    event_writer->finalise(batch_gen_data.result);
}

size_t Generator::fill_lheh5_buffer(HighFive::File& file, size_t n_events)
{
#if HDF5_FOUND
  Kokkos::Profiling::pushRegion(__func__);

  // Lazy warmup. Each helper is idempotent: it bails out immediately if its
  // optimisation phase has already run, so subsequent calls do no extra work.
  optimise_event_generation();
  if (!settings->unweighting_disabled)
    setup_and_optimise_event_unweighting();

  // Install a transient Hdf5_writer targeting the caller-owned file. Its
  // destructor flushes any remaining cached events when we tear it down.
  auto previous_writer = std::move(event_writer);
  event_writer = std::make_unique<Hdf5_writer>(file, *settings, rng);

  // Override targets for this fill: ask for n_events unweighted events.
  const MC_targets saved_targets = mc_targets;
  MC_targets buffer_targets;
  buffer_targets.n_min_nonzero = static_cast<long>(n_events);
  mc_targets = buffer_targets;

  // Declare what the transient writer needs pulled back to the host. This is
  // not covered by initialise_event_output, which only ever sees the writer
  // created in the constructor -- and which is not even called when the
  // Monte-Carlo targets are trivial, as they are when Pepper is driven through
  // this entry point. It must run after the targets have been replaced above,
  // because it also sets should_finish_with_nonzero_batch on the active ones.
  declare_required_event_data_components(*event_writer, *settings);

  // With event pools, each rank writes the same number of times regardless of
  // the target.
  if (n_batches_per_pool == 0)
    ensure_mc_targets_compatibility();

  event_writer->set_expected_n_batches(expected_n_batches());
  event_writer->initialise(proc, pdf_and_alpha_s);

  // Start the event stream at the seed, but only once. The lazy optimisation
  // above draws random numbers when it actually runs, and none at all when it
  // loads its results from the cache, so without this the first buffer would
  // come out differently depending on whether the cache was warm. Subsequent
  // calls must NOT reset: they have to continue the stream and produce fresh
  // events, rather than repeat the previous buffer.
  if (!lheh5_buffer_rng_reset_done) {
    lheh5_buffer_rng_reset_done = true;
    rng.reset(Rng_stage::generation);
    proc.ps_generator().reset_rng();
    event_pool.reset();
  }

  VERBOSE("Fill LHEH5 buffer with ", n_events, " events ...");

  if (n_batches_per_pool > 0) {
    if (!event_pool)
      create_event_pool();
    const MC_result result {fill_lheh5_buffer_from_event_pools(n_events)};
    event_writer->finalise(result);
    event_writer.reset();
    event_writer = std::move(previous_writer);
    mc_targets = saved_targets;
    Kokkos::Profiling::popRegion();
    return static_cast<size_t>(result.n_nonzero);
  }

  // Batch loop. Since this is typically called repeatedly by an external
  // driver, progress is only reported at verbose level, using single-line
  // updates that stay readable when the output is interleaved with the
  // driver's. The target is reached once the per-rank number of non-zero
  // events, scaled by the number of ranks, reaches n_events, cf.
  // MC_targets::check, so we report the progress of the main rank against its
  // share.
  const bool print_progress {Mpi::is_main_rank() &&
                             Msg::verbosity >= Msg::Verbosity::verbose};
  const long n_nonzero_target_per_rank {
      (static_cast<long>(n_events) + Mpi::n_ranks() - 1) / Mpi::n_ranks()};
  Progress::Optimisation_observer progress_observer {0, 1.0};
  progress_observer.start_step();
  Signal_checker signal_checker {
      static_cast<size_t>(std::max(1, 100 / evt.h.batch_size))};
  MC_batch_generation_data batch_gen_data {evt.h.batch_size, mc_targets};
  for (; !signal_checker.check() && !batch_gen_data.done();
       batch_gen_data.next()) {
    generate_batch(batch_gen_data);
    if (batch_gen_data.event_input_depleted)
      break;
    if (print_progress)
      progress_observer.print_live_info(
          batch_gen_data.result, batch_gen_data.result.n_nonzero,
          n_nonzero_target_per_rank, Mpi::n_ranks() > 1);
  }
  if (print_progress)
    progress_observer.print_final_live_info(
        batch_gen_data.result, batch_gen_data.result.n_nonzero,
        n_nonzero_target_per_rank, Mpi::n_ranks() > 1);

  event_writer->finalise(batch_gen_data.result);

  // Destroy the transient writer to flush its cache, then restore state.
  event_writer.reset();
  event_writer = std::move(previous_writer);
  mc_targets = saved_targets;

  Kokkos::Profiling::popRegion();
  return static_cast<size_t>(batch_gen_data.result.n_nonzero);
#else
  (void)file;
  (void)n_events;
  throw std::runtime_error(
      "Pepper was built without HDF5 support, so fill_lheh5_buffer is "
      "unavailable. Reconfigure with HDF5 enabled to use this API.");
#endif
}

void Generator::create_event_pool()
{
  event_store.clear();
  n_stored_trials = 0;
  n_stored_after_cuts = 0;
  event_pool = std::make_unique<Event_pool>(
      evt.h.batch_size, HELICITY_BLOCK_SIZE,
      static_cast<std::uint64_t>(rng.d() * 0x1p53));
}

long Generator::n_batches_left(const MC_result& total) const
{
  // All ranks have generated the same number of trials.
  const long n_ranks {Mpi::n_ranks()};
  const long n_done {total.n_trials / evt.h.batch_size / n_ranks};
  // Small pools are inefficient because each process can add a partly filled
  // batch, so do not go below the number of processes unless we have to.
  const long n_min {proc.n_procs()};

  const long n_expected {expected_n_batches()};
  if (n_expected > 0) {
    const long n_left {(n_expected - 1) / n_ranks + 1 - n_done};
    // the number of batches must be exact if it has been requested
    return mc_targets.n_min_batches > 0 ? std::max(n_left, 1L)
                                        : std::max(n_left, n_min);
  }

  // Otherwise, extrapolate to the requested Monte-Carlo error, after using a
  // small pool for a first estimate.
  if (n_done == 0)
    return std::max(n_min, 10L);
  if (total.mean() == 0.0)
    return n_batches_per_pool;
  const double rel_stddev {std::abs(total.stddev() / total.mean())};
  const double n_total {static_cast<double>(n_done) *
                        square(rel_stddev / mc_targets.max_rel_stddev)};
  // Add a small margin to avoid ending up right below the target.
  const double n_left {std::ceil(1.05 * n_total) - static_cast<double>(n_done)};
  return static_cast<long>(std::clamp(
      n_left, static_cast<double>(n_min),
      static_cast<double>(std::max(n_batches_per_pool, n_min))));
}

bool Generator::stores_events_of_pool() const
{
  return event_pool && event_writer && event_writer->supports_shuffled_events();
}

void Generator::fill_event_pool(long n_max_batches)
{
  long n {std::min(n_batches_per_pool, n_max_batches)};

  if (stores_events_of_pool()) {
    const bool with_random_numbers {
        event_writer->prints_random_number_information()};
    const double events_per_batch {
        evt.h.batch_size * (event_writer->prints_zero_events()
                                ? 1.0
                                : proc.survey_data.expected_efficiency)};
    const double n_events_max {
        static_cast<double>(event_pool_memory) /
        static_cast<double>(
            Event_store::bytes_per_event(evt, with_random_numbers))};
    const double n_batches_max {
        std::max(1.0, std::floor(n_events_max / events_per_batch))};
    if (static_cast<double>(n) > n_batches_max) {
      n = static_cast<long>(n_batches_max);
      if (n < 5L * proc.n_procs())
        WARN_ONCE("The memory limit for pools of independent events only allows"
                  " for ", n, " batches per pool, for ", proc.n_procs(),
                  " processes. This is inefficient, because each process can"
                  " add a partly filled batch. Consider to increase"
                  " main.event_pool_memory or to reduce the batch size.");
    }
    event_store.start_pool(
        evt, with_random_numbers,
        static_cast<size_t>(1.05 * static_cast<double>(n) * events_per_batch));
  }

  std::vector<double> process_weights;
  std::vector<std::vector<double>> helicity_weights;
  for (int i {0}; i < proc.n_procs(); ++i) {
    process_weights.push_back(proc.selection_weight(i));
    if (hel_conf.settings().treatment == Helicity_treatment::sampled) {
      helicity_weights.emplace_back();
      for (int h {0}; h < proc.n_active_helicities(i); ++h)
        helicity_weights.back().push_back(proc.helicity_selection_weight(i, h));
    }
  }
  event_pool->fill(std::max(n, 1L) * evt.h.batch_size, process_weights,
                   helicity_weights);
}

void Generator::store_events(int n_nonzero, const Event_pool::Batch& planned)
{
  if (event_writer->prints_zero_events())
    event_store.add_planned(evt, planned, HELICITY_BLOCK_SIZE);
  else
    event_store.add(evt, n_nonzero);
}

void Generator::write_stored_events(MC_batch_generation_data& data)
{
  Timer timer;
  event_store.finish_pool(*event_pool);
  const size_t n_events {event_store.n_available()};

  // Use as many calls as there were batches without partly filled ones. This
  // number is the same for all ranks, as required by collective writes, and
  // ensures that the events of each call fit into a batch.
  const auto n_calls =
      static_cast<size_t>(event_pool->n_trials() / evt.h.batch_size);
  for (size_t i {0}; i < n_calls; ++i) {
    const int n {static_cast<int>(n_events * (i + 1) / n_calls -
                                  n_events * i / n_calls)};
    if (n == 0 && !event_writer->wants_zero_batches())
      continue;
    long n_trials {event_store.load_next(evt, n)};
    if (event_writer->wants_zero_batches())
      n_trials += event_store.take_unassigned_trials();
    long n_nonzero {0};
    for (int j {0}; j < n; ++j)
      n_nonzero += (evt.h.w(j) != 0.0);
    event_writer->write_n(evt, n, data.result, n_nonzero, n_trials, proc);
  }
  evt.event_procs.clear();
  evt.event_trials.clear();
  write_events_duration += timer.elapsed();
}

MC_result Generator::fill_lheh5_buffer_from_event_pools(size_t n_events)
{
  const long n_ranks {Mpi::n_ranks()};
  const long n_target {(static_cast<long>(n_events) + n_ranks - 1) / n_ranks};
  Signal_checker signal_checker {
      static_cast<size_t>(std::max(1, 100 / evt.h.batch_size))};

  // Add another pool to the store, and return false if this is interrupted.
  const auto add_pool = [&]() {
    fill_event_pool(n_batches_per_pool);
    VERBOSE("Generate a pool of independent events with ",
            event_pool->n_batches(), " batches ...");
    MC_batch_generation_data data {evt.h.batch_size, mc_targets};
    for (; !event_pool->empty(); data.next()) {
      if (signal_checker.check()) {
        event_pool->abandon();
        event_store.discard_unfinished_pool();
        return false;
      }
      generate_batch(data);
    }
    event_store.finish_pool(*event_pool);
    n_stored_trials += data.result.n_trials;
    n_stored_after_cuts += data.result.n_nonzero_after_cuts;
    return true;
  };

  MC_result result;
  bool interrupted {false};
  while (!interrupted && result.n_nonzero < n_target) {
    // Always write complete batches, even if this needs events of two pools,
    // such that the number of write_n calls is the same for all ranks.
    size_t n {static_cast<size_t>(
        std::min<long>(n_target - result.n_nonzero, evt.h.batch_size))};
    while (!interrupted && event_store.n_available() < n)
      interrupted = !add_pool();
    n = std::min(n, event_store.n_available());

    const long n_trials {event_store.load_next(evt, static_cast<int>(n))};
    long n_nonzero {0};
    for (size_t i {0}; i < n; ++i) {
      const double w {evt.h.w(i)};
      result.sum += w;
      result.sum2 += w * w;
      n_nonzero += (w != 0.0);
    }
    result.n_nonzero += n_nonzero;
    result.n_trials += n_trials;
    if (n_stored_trials > 0) {
      const long n_after_cuts {static_cast<long>(
          static_cast<double>(n_stored_after_cuts) *
          (static_cast<double>(n_trials) /
           static_cast<double>(n_stored_trials)))};
      result.n_nonzero_after_cuts += n_after_cuts;
      n_stored_after_cuts -= n_after_cuts;
      n_stored_trials -= n_trials;
    }
    event_writer->write_n(evt, static_cast<int>(n), result, n_nonzero, n_trials,
                          proc);
  }
  evt.event_procs.clear();
  evt.event_trials.clear();
  return result;
}

void Generator::generate_event_pools(
    MC_batch_generation_data& data, Signal_checker& signal_checker,
    Progress::Event_generation_observer& progress_observer)
{
  // All ranks must generate the same number of pools of the same size, because
  // events might be written collectively. Hence, all decisions are based on
  // numbers that have been summed over the ranks.
  MC_result total;
  while (true) {
    // If the last pools had no non-zero events, their trials can only be taken
    // into account by writing another event.
    size_t n_unassigned_trials {0};
    if (stores_events_of_pool() && !event_writer->wants_zero_batches())
      n_unassigned_trials =
          static_cast<size_t>(event_store.n_unassigned_trials());
    Mpi::all_sum_sizes(n_unassigned_trials);
    // Partly filled batches must not count as full ones, hence use the number
    // of trials.
    if (n_unassigned_trials == 0 &&
        data.targets.check_total(total.n_trials / data.batch_size, total))
      return;

    const MC_result result_before_pool {data.result};
    fill_event_pool(n_batches_left(total));
    size_t n_interrupted_ranks {0};
    for (; !event_pool->empty(); data.next()) {
      if (signal_checker.check()) {
        n_interrupted_ranks = 1;
        break;
      }
      if (Mpi::is_main_rank() && data.batch > 0)
        progress_observer.print_info(data.result, data.batch,
                                     data.estimate_n_batches());
      generate_batch(data);
    }

    Mpi::all_sum_sizes(n_interrupted_ranks);
    if (n_interrupted_ranks > 0) {
      // The composition of an incomplete pool is skewed, so do not use it.
      if (!event_writer || stores_events_of_pool()) {
        size_t n_discarded {static_cast<size_t>(data.result.n_nonzero -
                                                result_before_pool.n_nonzero)};
        Mpi::all_sum_sizes(n_discarded);
        WARN("Event generation has stopped before a pool of independent events"
             " was complete. Its ",
             n_discarded, " non-zero events are discarded.");
        data.result = result_before_pool;
      }
      else {
        WARN("Event generation has stopped before a pool of independent events"
             " was complete. The composition of the sample is therefore"
             " skewed.");
      }
      return;
    }

    if (stores_events_of_pool())
      write_stored_events(data);
    total = data.result;
    total.all_mpi_sum();
  }
}

MC_result Generator::generate_batches()
{
  Kokkos::Profiling::pushRegion(__func__);
  reset_diagnostics();

  if (evt.h.batch_size < 1) {
    VERBOSE();
    STATUS("Skipping event generation: batch size < 1");
    return {};
  }

  ensure_mc_targets_compatibility();
  if (mc_targets.are_trivial()) {
    VERBOSE();
    STATUS("Skipping event generation: no events requested");
    Kokkos::Profiling::popRegion();
    return {};
  }

  VERBOSE();
  STATUS("Generate events ...");
  INFO("Target: ", mc_targets);

  initialise_io_for_batch_generation();

  Signal_checker signal_checker {
      static_cast<size_t>(std::max(1, 100 / evt.h.batch_size))};

  rng.reset(Rng_stage::generation);
  proc.ps_generator().reset_rng();

  event_pool.reset();
  if (n_batches_per_pool > 0 && !event_reader.has_input())
    create_event_pool();

  Kokkos::Profiling::pushRegion(std::string(__func__) + "::batch-loop");
  Progress::Event_generation_observer progress_observer {0, 1.0};
  MC_batch_generation_data batch_gen_data {evt.h.batch_size, mc_targets};
  if (event_pool)
    generate_event_pools(batch_gen_data, signal_checker, progress_observer);
  for (; !event_pool && !signal_checker.check() && !batch_gen_data.done();
       batch_gen_data.next()) {
    Kokkos::Profiling::pushRegion(std::string("batch_") +
                                  std::to_string(batch_gen_data.batch));

    if (Mpi::is_main_rank() && batch_gen_data.batch > 0) {
      progress_observer.print_info(batch_gen_data.result, batch_gen_data.batch,
                                   batch_gen_data.estimate_n_batches());
      if (batch_gen_data.did_continue_due_to_zero_batch)
        VERBOSE(
            "Last batch was zero. ",
            "Continuing to end on a batch with at least one non-zero event.");
    }

    generate_batch(batch_gen_data);
    if (batch_gen_data.event_input_depleted)
      break;

    Kokkos::Profiling::popRegion(); // end batch_N
  }
  event_pool.reset();
  event_store.clear();
  if (Mpi::is_main_rank())
    progress_observer.print_final_info(batch_gen_data);
  Kokkos::Profiling::popRegion(); // end batch_loop

  Kokkos::Profiling::pushRegion("batch-finalize");

  if (Mpi::n_ranks() > 1) {
    batch_gen_data.result.all_mpi_sum();
    STATUS("Report event generation results for all MPI ranks ...");
    INFO(batch_gen_data.result);
  }

  finalise_io_for_batch_generation(batch_gen_data);

  proc.report_run_statistics();
  report_run_statistics(batch_gen_data, progress_observer);

  signal_checker.throw_if_interrupted();

  VERBOSE("Done");

  Kokkos::Profiling::popRegion(); // end batch-finalize
  Kokkos::Profiling::popRegion(); // end __func__
  return batch_gen_data.result;
}

// Select the planned helicity configurations and disable unused events
static void apply_planned_batch(Event_handle& evt,
                                const Event_pool::Batch& planned)
{
  if (!planned.helicities.empty()) {
    // The helicity kernel selects the first configuration for which the
    // cumulative selection weight exceeds the random number of the block.
    std::vector<double> centers;
    double sum {0.0};
    for (int h {0}; h < evt.h.n_active_helicities(); ++h) {
      const double w {evt.h.hel_selection_weights(h)};
      centers.push_back(sum + 0.5 * w);
      sum += w;
    }
    for (int b {0}; b < evt.h.n_helicity_blocks; ++b)
      evt.h.r_hel(b) = centers[planned.helicities[b]];
    evt.push_helicity_sampling_random_numbers_to_device();
  }
  Kokkos::View<int*> n_events {
      Kokkos::ViewAllocateWithoutInitializing("n_planned_events"),
      planned.n_events.size()};
  const auto host {Kokkos::create_mirror_view(n_events)};
  for (size_t b {0}; b < planned.n_events.size(); ++b)
    host(b) = planned.n_events[b];
  Kokkos::deep_copy(n_events, host);
  const auto& w {evt.device.w};
  Kokkos::parallel_for(
      "disable_unplanned_events",
      Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, evt.h.batch_size),
      KOKKOS_LAMBDA(const int& i) {
        if (i % HELICITY_BLOCK_SIZE >= n_events(i / HELICITY_BLOCK_SIZE))
          w(i) = 0.0;
      });
}

void Generator::generate_batch(MC_batch_generation_data& batch_gen_data)
{
  const int batch_size {evt.h.batch_size};
  event_reader.set_offset(batch_gen_data.batch * static_cast<size_t>(batch_size));
  if (event_reader.has_input() &&
      event_reader.n_events_remaining() < batch_size) {
    WARN("Stopping event generation before reaching targets (",
        batch_gen_data.targets, "), because there are not enough events left in"
        " the event file \"", event_reader.path(), "\".");
    batch_gen_data.event_input_depleted = true;
    return;
  }

  if (rng_enabled){
    // If the RNG is not enabled, we do not fill random numbers. This is 
    // necessary when we fill the event handle with random numbers from the
    // Python interface, e.g. when using Pyper.
    fill_random_numbers(evt);
  }

  // Give the event reader a chance to overwrite random numbers (note that
  // currently we always fill all random numbers first and then the event
  // reader can overwrite whatever it feels like. It would be more efficient
  // to only fill random numbers that are not read in, but that would also
  // complicate the implementation for a use case that's not performance
  // critical so far).
  event_reader.read_random_numbers_if_available(evt);

  int n_passed {0}, n_nonzero {0};

  const Event_pool::Batch* planned {nullptr};
  long n_batch_trials {batch_size};
  if (event_pool && !event_pool->empty()) {
    planned = &event_pool->pop();
    proc.select_next(planned->process);
    n_batch_trials = planned->n_trials();
  }

  for (proc.reset(); proc.advance(evt, rng);) {

    evt.reset_weights();
    if (planned)
      apply_planned_batch(evt, *planned);

    // Give the event reader a chance to set phase-space weights,
    // otherwise reset them.
    if (!event_reader.read_phase_space_weights_if_available(evt))
      evt.reset_phase_space_weights();

    fill_momenta_and_apply_cuts(evt);
    n_passed = evt.n_nonzero();
    n_nonzero = n_passed;
    if (n_passed != 0) {
      evaluate_points(evt);
      // the matrix element or the PDFs can be zero, too
      n_nonzero = evt.n_nonzero();
    }
    if (proc.unweighter().enabled()) {
      Kokkos::Profiling::pushRegion("unweight");
      proc.unweighter().unweight(evt);
      n_nonzero = evt.n_nonzero();
      Kokkos::Profiling::popRegion();
    }

    // Update no. of negative and NaN events
    // TODO: consider to add these to batch_gen_data and rename init/finalise io -> init/finalise batch event generation
    if (diagnostics & Diagnostic::negative_events)
      n_negative += evt.n_negative();
    if (diagnostics & Diagnostic::nan_events)
      n_nan += evt.n_nan();

    // Update running Monte-Carlo sums
    Kokkos::Profiling::pushRegion("xs_sum");
    batch_gen_data.result.sum += evt.xs_sum();
    batch_gen_data.result.sum2 += evt.xs2_sum();
    Kokkos::Profiling::popRegion();
  }

  // Update current Monte-Carlo result
  batch_gen_data.result.n_trials += n_batch_trials;
  batch_gen_data.result.n_nonzero_after_cuts += n_passed;
  batch_gen_data.result.n_nonzero += n_nonzero;

  const bool should_store {planned && stores_events_of_pool()};
  if (!should_store)
    batch_gen_data.n_trials_since_last_write += n_batch_trials;

  if (event_writer) {
    Kokkos::Profiling::pushRegion("event_writer");
    Timer timer;

    if (n_nonzero != 0 || event_writer->prints_zero_events() ||
        (event_writer->wants_zero_batches() && !should_store)) {
      // We usually only write non-zero events to not waste I/O, but if the
      // event writer wants to print zero-weight events or otherwise process
      // all-zero batches, we pass them on to it.

      if (n_nonzero != 0 &&
          event_writer->prints_leading_colour_information()) {
        Kokkos::Profiling::pushRegion("select_leading_colour_configuration");
        proc.colour_summer().select_leading_colour_configuration(evt);
        Kokkos::Profiling::popRegion();
      }

      // As we might only write non-zero events, we need to take into account
      // the zeros by multiplying with n_nonzero / n_batch. Since we might
      // have skipped entire batches with zeros only, we have to take them
      // into account here also, by adding
      // n_zero_batches_since_last_event_output * batch_size to calculate
      // n_batch.
      const long n_trials {batch_gen_data.n_trials_since_last_write};
      batch_gen_data.n_trials_since_last_write = 0;
      batch_gen_data.n_zero_batches_since_last_write = 0;

      // Now the weights are correct and we can pass the event batch data to
      // the write.
      int n {batch_size};
      if (event_writer->prints_zero_events()) {
        evt.pull_events_from_device();
      }
      else {
        evt.pull_nonzero_events_from_device(n_nonzero);
        n = n_nonzero;
      }

      // symmetrise the initial states if necessary
      if (evt.h.ptcl(0) != evt.h.ptcl(1))
        shuffle_z_direction_n(
            evt, rng, n, !proc.ps_generator().provides_symmetrised_momenta());
      if (should_store) {
        store_events(n_nonzero, *planned);
      }
      else {
        Kokkos::Profiling::pushRegion("write_n");
        event_writer->write_n(evt, n, batch_gen_data.result, n_nonzero,
                              n_trials, proc);
        Kokkos::Profiling::popRegion();
      }
    }
    else if (!should_store) {
      // We could not pass an all-zero-weight event batch to the event
      // writer, remember this for a correct weight normalisation later.
      batch_gen_data.n_zero_batches_since_last_write++;
    }
    write_events_duration += timer.elapsed();
    Kokkos::Profiling::popRegion(); // end event-writer
  }
}

void Generator::precalculate_all_external_states()
{
  for (proc.reset(); proc.advance(evt, rng);) {
    hel_conf.precalculate_all_external_states(evt);
  }
  evt.pull_currents_from_device();
}

void Generator::evaluate_batch(Helicity_configurations& _hel_conf,
                               Batch_weight weight)
{
  const bool with_phase_space_weights {
      weight == Batch_weight::phase_space_weight_times_me2};
  Colour_summer::reset_sums(evt);
  proc.ensure_particles_are_set(evt); // the cuts need them
  cuts.fill(evt);
  if (evt.n_nonzero() != 0) {
    if (with_phase_space_weights)
      proc.ps_generator().do_second_ps_w_update(evt);
    calculate_me2_for_given_momenta(_hel_conf);
  }
  if (with_phase_space_weights)
    evt.multiply_weights_by_phase_space_weights_and_me2();
  else
    evt.multiply_weights_by_me2();
}

void Generator::calculate_me2_for_given_momenta(
    Helicity_configurations& _hel_conf)
{
  for (proc.reset(); proc.advance(evt, rng);) {
    scale_setter->fill_scales(evt);
    if (should_precalculate_all_external_states) {
      _hel_conf.precalculate_all_external_states(evt);
    }
    const Helicity_configurations_mask mask {
        _hel_conf.restricted_mask(proc.helicity_mask())};
    for (_hel_conf.reset(evt); _hel_conf.advance(evt, mask);) {
      if (!should_precalculate_all_external_states) {
        _hel_conf.precalculate_external_states(evt);
      }
      perform_colour_sum(evt, _hel_conf);
    }
    // cf. evaluate_points: a host-side coupling update needs the host's me2
    if (!pdf_and_alpha_s.updates_me2_on_device())
      evt.pull_me2_from_device();
    pdf_and_alpha_s.update_me2(evt, proc);
    if (!pdf_and_alpha_s.updates_me2_on_device())
      evt.push_me2_to_device();
  }
}

long Generator::expected_n_batches() const
{
  if (mc_targets.n_min_batches > 0)
    return mc_targets.n_min_batches;
  if (mc_targets.n_min_nonzero > 0) {
    // Translate the event-based target into the number of batches needed to
    // reach it, the same way ensure_mc_targets_compatibility() does for
    // writers that cannot work with an event-based target in the first place.
    MC_targets targets {mc_targets};
    targets.replace_n_min_nonzero_with_n_min_batches_target(
        proc.survey_data.expected_efficiency * evt.h.batch_size);
    return targets.n_min_batches;
  }
  // The remaining target is a maximum Monte-Carlo error, for which the number
  // of batches is only known once we are done.
  return 0;
}

void Generator::ensure_mc_targets_compatibility()
{
  if (!event_writer)
    return;

  if (!event_writer->wants_n_batches_based_mc_target())
    return;

  if (mc_targets.n_min_nonzero > 0) {
    INFO("Adjusting event generation target because writing ",
         event_writer->format(), " events requires a fixed no. of batches");
    INFO(" -> Original target: ", mc_targets);
    mc_targets.replace_n_min_nonzero_with_n_min_batches_target(
        proc.survey_data.expected_efficiency * evt.h.batch_size);
    INFO(" -> Adjusted target: ", mc_targets);
  }

  if (!std::isinf(mc_targets.max_rel_stddev)) {
    ERROR("Using a maximum error target is not supported when writing out ",
          event_writer->format(), " events.");
    std::exit(-1);
  }
}

void Generator::evaluate_points(Event_handle& _evt)
{
  Kokkos::Profiling::pushRegion(__func__);

  Kokkos::Profiling::pushRegion("fill_scales");
  scale_setter->fill_scales(_evt);
  Kokkos::Profiling::popRegion();

  // Host-only phase space or PDF evaluation might need the weights
  // to decide whether they process an event or not.
  if ((!me2_only && proc.ps_generator().is_host_only()) ||
      !pdf_and_alpha_s.updates_me2_on_device()) {
    _evt.pull_weights_from_device();
  }

  // Update phase-space weights
  if (!me2_only) {
    Kokkos::Profiling::pushRegion("update_weights");

    Timer timer;

    if (proc.ps_generator().is_host_only()) {
      _evt.pull_phase_space_weights_from_device();
    }

    proc.ps_generator().do_second_ps_w_update(_evt);

    if (proc.ps_generator().is_host_only()) {
      _evt.push_phase_space_weights_to_device();
    }

    const double duration {timer.elapsed()};
    phase_space_weights_duration += duration;
    phase_space_duration += duration;

    Kokkos::Profiling::popRegion();
  }

  if (should_precalculate_all_external_states) {
    Kokkos::Profiling::pushRegion("precalculate_all_external_states");
    hel_conf.precalculate_all_external_states(_evt);
    Kokkos::Profiling::popRegion();
  }

  // Before computing new matrix elements we reset the old ones.
  Colour_summer::reset_sums(_evt);

  for (hel_conf.reset(_evt); hel_conf.advance(_evt, proc.helicity_mask());) {

    if (!should_precalculate_all_external_states) {
      Kokkos::Profiling::pushRegion("precalculate_external_states");
      hel_conf.precalculate_external_states(_evt);
      Kokkos::Profiling::popRegion();
    }

    perform_colour_sum(_evt, hel_conf);
  }
  if (!me2_only &&
      (hel_conf.settings().treatment == Helicity_treatment::sampled)) {
    Kokkos::Profiling::pushRegion("update_helicity_weights");
    proc.update_helicity_weights(_evt);
    Kokkos::Profiling::popRegion();
  }

  if (!pdf_and_alpha_s.updates_me2_on_device()) {
    _evt.pull_me2_from_device();
  }

  // Update ME2 results with PDF and AlphaS weights
  pdf_and_alpha_s.update_me2(_evt, proc);

  if (!pdf_and_alpha_s.updates_me2_on_device()) {
    _evt.push_me2_to_device();
  }

  // Multiply event weights with phase-space and ME2 results
  _evt.multiply_weights_by_phase_space_weights_and_me2();

  Kokkos::Profiling::popRegion(); // end __func__
}

void Generator::perform_colour_sum(Event_handle& _evt,
                                   Helicity_configurations& _hel_conf)
{
  Kokkos::Profiling::pushRegion("Generator::perform_colour_sum");
  Timer timer;
  for (int qcd_perm_idx {0}, perm_idx {0};
       qcd_perm_idx < proc.permutations().n_qcd(); ++qcd_perm_idx) {
    bg.reset_matrix_elements(_evt, _hel_conf, qcd_perm_idx);
    for (int qed_perm_idx {0};
         qed_perm_idx < proc.permutations().n_qed(qcd_perm_idx);
         ++qed_perm_idx, ++perm_idx) {
      bg.prepare(_evt, _hel_conf, proc.permutations(), perm_idx);
      bg.reset_internal_currents(_evt);
      bg.perform(_evt);
      bg.update_matrix_elements(_evt, _hel_conf, proc.permutations(), perm_idx,
                                qcd_perm_idx);
    }
  }
  Timer timer_me2;
  proc.colour_summer().update_me2(_evt, _hel_conf.settings(), prefactor());
  if (_evt.device.lc_w.extent(0) > 0)
    proc.colour_summer().update_leading_colour_weights(_evt,
                                                       _hel_conf.settings());
  me2_update_duration += timer_me2.elapsed();
  recursion_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
}

double Generator::prefactor() const
{
  Kokkos::Profiling::pushRegion(__func__);
  double prefac {1.0};
  prefac *= proc.averaging_factor(hel_conf.settings());
  prefac *= proc.final_state_symmetry_factor();
  prefac *= proc.sampling_factor();
  prefac *= hel_conf.sampling_factor(proc.n_active_helicities());
  if (is_ee_to_ddbar(proc.current_flavour_process()))
    prefac *= nlo_weight_factor;
  if (!me2_only) {
    prefac *= proc.ps_generator().flux_factor();
    prefac *= 3.89379656e8; // conversion from natural units to GeV
  }
  if (hel_conf.settings().parity_symmetric_summing())
    prefac *= 2.0;
  if (pdf_and_alpha_s.pdf_enabled())
    prefac *= proc.initial_state_symmetry_factor();
  Kokkos::Profiling::popRegion();
  // TODO: divide by the number of fixed currents times 2.0
  return prefac;
}

void Generator::reset_diagnostics() const
{
  recursion_duration = 0.0;
  me2_update_duration = 0.0;
  phase_space_duration = 0.0;
  evaluate_points_duration = 0.0;
  fill_p_and_do_first_ps_w_update_duration = 0.0;
  phase_space_weights_duration = 0.0;
  bg.reset_diagnostics();
  cuts.reset_diagnostics();
  chili_outlier_filter.reset_diagnostics();
  proc.ps_generator().reset_diagnostics();
  hel_conf.reset_diagnostics();
  rng.reset_diagnostics();
  pdf_and_alpha_s.reset_diagnostics();
}
