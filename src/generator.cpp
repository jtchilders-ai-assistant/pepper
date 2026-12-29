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
#include "math.h"
#include "mpi.h"
#include "paths.h"
#include "print.h"
#include "process_integrator.h"
#include "run_statistics.h"
#include "settings.h"
#include "kokkos.h"
#include "signal.h"
#include "shuffle_z_direction.h"
#include "timing.h"
#include <fstream>
#include <iomanip>
#include <cstdlib>

using Pepper::Helicity_treatment;
using Pepper::Process_treatment;

Generator::Generator(Settings& s)
    : mc_targets {s.mc_targets},
      proc {s},
      event_reader {s.event_input_path},
      rng {s},
      cuts {s.cuts},
      chili_outlier_filter {s.e_cms, s.diagnostics},
      hel_conf {s.helicity_settings, proc.n_ptcl()},
      should_precalculate_all_external_states {hel_conf.settings().treatment ==
                                               Helicity_treatment::summed},
      evt {proc, hel_conf.settings(), s.batch_size,
           proc.ps_generator().n_random_numbers()},
      me2_only {s.me2_only},
      scale_setter {create_scale_setter(s.scale2_spec)},
      pdf_and_alpha_s {s},
      ps_settings {s.phase_space},
      diagnostics {s.diagnostics}
{
  if (s.batch_size > 0 && !mc_targets.are_trivial())
    initialise_event_output(s);

  if (scale_setter->is_fixed())
    pdf_and_alpha_s.set_fixed_mu2(scale_setter->fixed_mu2());
}

void Generator::initialise_event_output(const Settings& s)
{
  event_writer = create_event_writer(s);
  if (!event_writer)
    return;

  if (event_writer->prints_leading_colour_information())
    evt.add_required_nonzero_event_data_components(
        Event_data_component::leading_colour_configuration);
  if (event_writer->prints_random_number_information()) {
    if (Pepper_kokkos::device_id() != -1) {
      if (!s.unweighting_disabled) {
        ERROR("Random number output is not yet supported for unweighted "
              "event generation on CUDA devices.");
        std::exit(1);
      }
    }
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
#endif
    evt.add_required_nonzero_event_data_components(
        Event_data_component::random_numbers);
  }
  mc_targets.should_finish_with_nonzero_batch =
      !(event_writer->prints_zero_events() ||
        event_writer->wants_zero_batches());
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
  STATUS("Run helicity configuration optimisation ...");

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

  rng.reset();
  proc.ps_generator().reset_rng();

  // Use custom objects configured for helicity summing and with batches
  // consisting of a single event only, to find all helicities
  // that are zero anyway.
  Helicity_configurations _hel_conf {hel_settings, proc.n_ptcl()};
  Event_handle _evt {proc, hel_settings, 1,
                   proc.ps_generator().n_random_numbers()};

  const Pepper::Process_treatment proc_treatment {proc.treatment()};
  proc.set_treatment(Process_treatment::summed);

  for (int b {0}; b < 1; ++b) {

    rng.fill(_evt);
    _evt.reset_weights();

    // We can use the same phase-space point for all flavor channels
    // of our process. Hence let's fill it and check cuts once for all of them.
    proc.reset();
    proc.advance(_evt, rng);
    const int n_passed = fill_momenta_and_apply_cuts(_evt);
    if (n_passed == 0) {
      b--;
      continue;
    }

    for (proc.reset(); proc.advance(_evt, rng);) {

      _hel_conf.precalculate_all_external_states(_evt);
      const int n_helicities {_hel_conf.n_helicities()};
      std::vector<double> me2(n_helicities, 0.0);
      for (_hel_conf.reset(_evt);
           _hel_conf.advance(_evt, proc.helicity_mask());) {
        proc.reset_me2(_evt);
        perform_colour_sum(_evt, _hel_conf);
        _evt.pull_me2_from_device();
        me2[_evt.h.hel_conf_idx(0)] = _evt.h.me2(0);
      }

      for (int i {0}; i < n_helicities; ++i) {
        if (Mpi::is_main_rank() && Msg::verbosity >= Msg::Verbosity::debug) {
          print(MARK_DEBUG, std::setw(3), i, " (");
          for (int p {0}; p < evt.h.n_ptcl; ++p) {
            print(calculate_helicity(i, p));
          }
          print("): ");
          if (me2[i] == 0.0)
            println(Msg::red, "inactive", Msg::reset);
          else
            println(Msg::green, "active", Msg::reset);
        }
        if (me2[i] == 0.0) {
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
              "optimisation for `" +
              proc.current_uid() +
              "'. This indicates that this process is invalid.");
        std::exit(1);
      }

      VERBOSE(proc.current_uid(), " -> ",
              proc.n_active_helicities(), " of ", hel_conf.n_helicities(),
              " helicity configurations are active");
    }

  }

  proc.stop_active_helicity_optimisation();

  // reset everything
  proc.set_treatment(proc_treatment);
  proc.full_reset();

  VERBOSE("Done");
  Kokkos::Profiling::popRegion();
}

void Generator::fill_random_numbers(Event_handle& _evt, bool reset_weights)
{
  Kokkos::Profiling::pushRegion(__func__);
  rng.fill(_evt, reset_weights);
  if constexpr (PEPPER_LHAPDF_DEVICE_ENABLED == 0) {
    // In case the device-enabled LHAPDF version is not used, we should fall
    // back to the CPU LHAPDF version
    if (Pepper_kokkos::device_id() != -1 && pdf_and_alpha_s.pdf_enabled()) {
      WARN_ONCE(
          "Pulling random numbers for flavour process selection from "
          "device due to missing device implementation. To avoid this, "
          "configure Pepper with an LHAPDF version featuring device support.");
      evt.pull_flav_proc_random_numbers_from_device();
    }
  }
  Kokkos::Profiling::popRegion();
}

int Generator::fill_momenta_and_apply_cuts(Event_handle& _evt,
                                           bool defer_count)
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
  // The native cuts kernel also produces the exact post-cut non-zero count,
  // eliminating the separate count_nonzero reduction and its host round-trip.
  int n_nonzero {0};
  if (defer_count) {
    cuts.fill_and_count_async(_evt);
  } else {
    n_nonzero = cuts.fill_and_count(_evt);
  }
  if (proc.ps_generator().allows_phase_space_biasing()) {
    // It is important that this happens only after the Chili outliers
    // have been removed to make sure that potential NaNs
    // have been filtered out.
    proc.ps_generator().bias_phase_space(_evt);
  }
  phase_space_duration += timer.elapsed();
  Kokkos::Profiling::popRegion();
  return n_nonzero;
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
  STATUS("Optimise event sampling ...");

  const int batch_size {evt.h.batch_size};
  if (batch_size < 1) {
    ERROR("Optimisation can not be done with batch size < 1.");
    std::exit(-1);
  }

  proc.start_optimisation();

  double n_nonzero_min {ps_settings.optimisation.n_nonzero_min};
  n_nonzero_min = rescaled_n_nonzero_min(n_nonzero_min);

  // set up objects that observe and statistically analyse the iteration
  Progress::Optimisation_observer progress_observer {
      ps_settings.optimisation.n_iter,
      ps_settings.optimisation.n_nonzero_min_growth_factor};
  Common_mean_estimator mean_estimator;
  mean_estimator.reserve(ps_settings.optimisation.n_iter);
  Signal_checker signal_checker {
      static_cast<size_t>(std::min(1, 100 / batch_size))};

  std::ofstream summary_ofstream;
  if (diagnostics & Diagnostic::optimisation) {
    // Write out additional iteration data
    summary_ofstream.open(Paths::process_diagnostics + "/optimisation.csv");
    summary_ofstream << "itn, xs, xs_err, wgt_avg, wgt_avg_err, chi2/dof, Q\n";
  }

  for (int n_iter {0}; n_iter < ps_settings.optimisation.n_iter ||
                       !proc.training_has_saturated();
       n_iter++) {

    signal_checker.check();

    proc.start_iteration();

    while (proc.survey_data.iter_result.n_nonzero <
           static_cast<long>(std::ceil(n_nonzero_min))) {
      fill_random_numbers(evt);

      for (proc.reset(); proc.advance(evt, rng);) {
        evt.reset_weights_and_phase_space_weights();
        const int n_passed = fill_momenta_and_apply_cuts(evt);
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
    }

    proc.stop_iteration();

    mean_estimator.add_observation(proc.survey_data.unbiased_iter_result);

    progress_observer.print_info(proc.survey_data.unbiased_result, n_iter + 1);
    print_integration_info(progress_observer.elapsed_s());
    if (summary_ofstream.is_open()) {
      summary_ofstream << n_iter + 1 << ", "
                       << proc.survey_data.unbiased_iter_result.mean() << ", "
                       << proc.survey_data.unbiased_iter_result.stddev() << ", "
                       << mean_estimator.mean() << ", "
                       << mean_estimator.stddev() << ", "
                       << mean_estimator.chi2() / mean_estimator.dof() << ", "
                       << mean_estimator.qvalue() << '\n';
    }

    n_nonzero_min *= ps_settings.optimisation.n_nonzero_min_growth_factor;
    if (ps_settings.helicity_integrator_enabled &&
        hel_conf.settings().treatment == Helicity_treatment::sampled)
      proc.optimise_helicity_selection_weights();

  } // end iter loop

  // finalise
  proc.set_selection_weights_from_variances();
  proc.stop_optimisation();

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
  STATUS("Optimise event unweighting ...");

  const int batch_size {evt.h.batch_size};
  if (batch_size < 1) {
    ERROR("Optimisation can not be done with batch size < 1.");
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

  // Set up objects that observe the optimization and/or check for conditions.
  Progress::Optimisation_observer progress_observer {
      ps_settings.integration.n_iter,
      ps_settings.integration.n_nonzero_min_growth_factor};
  Signal_checker signal_checker {
      static_cast<size_t>(std::min(1, 100 / batch_size))};

  for (int n_iter {n_iter_start};
       n_iter < ps_settings.integration.n_iter || !integrator.has_saturated();
       n_iter++) {

    signal_checker.check();

    proc.start_iteration();

    while (proc.survey_data.iter_result.n_nonzero <
           static_cast<long>(std::ceil(n_nonzero_min))) {
      fill_random_numbers(evt);

      for (proc.reset(); proc.advance(evt, rng);) {
        evt.reset_weights_and_phase_space_weights();
        const int n_passed = fill_momenta_and_apply_cuts(evt);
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
    }

    proc.stop_iteration();

    if (n_iter >= 0) {
      progress_observer.print_info(proc.survey_data.unbiased_result,
                                   n_iter + 1);
      print_integration_info(progress_observer.elapsed_s());
      n_nonzero_min *= ps_settings.integration.n_nonzero_min_growth_factor;
    }
    else {
      INFO("Warm-up step: ", proc.survey_data.unbiased_result);
      print_integration_info(progress_observer.elapsed_s());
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

  integrator.stop();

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
    VERBOSE("Rescale n_nonzero_min by total number of distinct flavour and "
            "helicity configurations (",
            total_n_active_helicities, "): ", n_nonzero_min, " -> ",
            n_nonzero_min * total_n_active_helicities);
    n_nonzero_min *= total_n_active_helicities;
  }
  else {
    const int n_procs {proc.n_procs()};
    VERBOSE("Rescale n_nonzero_min by number of distinct flavour configurations (",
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
        std::cerr << " -> " << proc[idx].uid() << " " << Msg::green
                  << res.mean() << " +- " << res.stddev() << " pb" << Msg::reset
                  << " (" << rel_unc * 100.0 << " %"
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

  if (event_writer)
    event_writer->initialise(proc, pdf_and_alpha_s);
}

void Generator::finalise_io_for_batch_generation(MC_batch_generation_data batch_gen_data)
{
  if (event_writer)
    event_writer->finalise(batch_gen_data.result);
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
  STATUS("Generate events until ", mc_targets, " ...");

  initialise_io_for_batch_generation();

  rng.reset();
  proc.ps_generator().reset_rng();

  Kokkos::Profiling::pushRegion(std::string(__func__) + "::batch-loop");
  Progress::Event_generation_observer progress_observer {0, 1.0};
  MC_batch_generation_data batch_gen_data {evt.h.batch_size, mc_targets};
  for (; !batch_gen_data.done(); batch_gen_data.next()) {
    Kokkos::Profiling::pushRegion(std::string("batch_") +
                                  std::to_string(batch_gen_data.batch));

    if (batch_gen_data.batch > 0) {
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

  VERBOSE("Done");

  Kokkos::Profiling::popRegion(); // end batch-finalize
  Kokkos::Profiling::popRegion(); // end __func__
  return batch_gen_data.result;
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
    // The RNG kernel also initializes w and ps_w, so the common native path
    // below can skip the separate reset launch.
    fill_random_numbers(evt, true);
  }

  // give the event reader a chance to overwrite random numbers (note that
  // currently we always fill all random numbers first and then the event
  // reader can overwrite whatever it feels like; it would be more efficient
  // to only fill random numbers that are not read in, but that would also
  // complicate the implementation for a use case that's not performance
  // critical so far)
  event_reader.read_random_numbers_if_available(evt);

  int n_passed {0}, n_nonzero {0};

  // On the native SYCL path the cuts kernel can leave its exact post-cut
  // count in device-visible memory. Large batches virtually always contain
  // at least one surviving event, so avoid a blocking host readback just to
  // decide whether to run the matrix-element pipeline. The count is consumed
  // after the end-of-iteration fused reduction's single blocking wait.
  static const bool deferred_cut_count_disabled {
      std::getenv("PEPPER_DISABLE_DEFERRED_CUT_COUNT") != nullptr};
#if PEPPER_HAS_NATIVE_SYCL
  const bool defer_cut_count {
      !deferred_cut_count_disabled && batch_size >= 256};
#else
  const bool defer_cut_count {false};
#endif
  // Native SYCL can fold the final weight multiply, unweighting and the
  // xs/xs2/nonzero reduction into one launch. Keep the separate path when
  // diagnostics inspect w after unweighting, since those diagnostics run
  // before the fused reduction.
  bool fuse_final_tail {false};
#if PEPPER_HAS_NATIVE_SYCL
  static const bool tail_fusion_disabled {
      std::getenv("PEPPER_DISABLE_TAIL_FUSION") != nullptr};
  fuse_final_tail =
      !tail_fusion_disabled &&
      !(diagnostics & Diagnostic::negative_events) &&
      !(diagnostics & Diagnostic::nan_events);
#endif

  bool first_process_iteration {true};
  for (proc.reset(); proc.advance(evt, rng);) {

    // Give the event reader a chance to set phase-space weights. When it
    // does not (the common case), reset both weight arrays with a single
    // fused native kernel instead of two separate launches.
    const bool ps_weights_from_reader =
        event_reader.read_phase_space_weights_if_available(evt);
    if (ps_weights_from_reader) {
      evt.reset_weights();
    } else if (!rng_enabled || !first_process_iteration) {
      evt.reset_weights_and_phase_space_weights();
    }
    // When rng_enabled is true, Rng::fill(..., true) already initialized
    // both weight arrays in the random-number launch for the first process
    // iteration. Summed process treatments still reset on later iterations.
    first_process_iteration = false;

    n_passed = fill_momenta_and_apply_cuts(evt, defer_cut_count);
    n_nonzero = n_passed;
    if (defer_cut_count || n_passed != 0) {
      evaluate_points(evt, fuse_final_tail);
    }
    if (!fuse_final_tail && proc.unweighter().enabled()) {
      Kokkos::Profiling::pushRegion("unweight");
      proc.unweighter().unweight(evt);
      // n_nonzero is recomputed together with xs_sum/xs2_sum below in a
      // single fused reduction, so no separate sync is needed here.
      Kokkos::Profiling::popRegion();
    }
    const bool unweight_enabled = proc.unweighter().enabled();

    // Update no. of negative and NaN events
    // TODO: consider to add these to batch_gen_data and rename init/finalise io -> init/finalise batch event generation
    if (diagnostics & Diagnostic::negative_events)
      n_negative += evt.n_negative();
    if (diagnostics & Diagnostic::nan_events)
      n_nan += evt.n_nan();

    // Update running Monte-Carlo sums (fused single-kernel reduction,
    // one host<->device sync instead of three)
    Kokkos::Profiling::pushRegion("xs_sum");
    {
      double xs1 {0.0}, xs2 {0.0};
      int nz {0};
      if (fuse_final_tail) {
        proc.unweighter().finalize_weights_and_sums(evt, xs1, xs2, nz);
      }
      else {
        evt.xs_sum_xs2_sum_n_nonzero(xs1, xs2, nz);
      }
      // The fused reduction's blocking readback also publishes the post-cut
      // count written earlier on the in-order queue.
      if (defer_cut_count)
        n_passed = cuts.deferred_n_nonzero();
      batch_gen_data.result.sum += xs1;
      batch_gen_data.result.sum2 += xs2;
      // Preserve mainline semantics exactly: n_nonzero is only re-read
      // after unweighting when the unweighter is enabled; otherwise it
      // keeps the post-cut count captured right after fill_momenta_and_apply_cuts.
      if (unweight_enabled)
        n_nonzero = nz;
      else if (defer_cut_count)
        n_nonzero = n_passed;
    }
    Kokkos::Profiling::popRegion();
  }

  // Update current Monte-Carlo result
  batch_gen_data.result.n_trials += batch_size;
  batch_gen_data.result.n_nonzero_after_cuts += n_passed;
  batch_gen_data.result.n_nonzero += n_nonzero;

  if (event_writer) {
    Kokkos::Profiling::pushRegion("event_writer");
    Timer timer;

    if (n_nonzero != 0 || event_writer->prints_zero_events() ||
        event_writer->wants_zero_batches()) {
      // We usually only write non-zero events to not waste I/O, but if the
      // event writer wants to print zero-weight events or otherwise process
      // all-zero batches, we pass them on to it.

      if (n_nonzero != 0 &&
          event_writer->prints_leading_colour_information()) {
        Kokkos::Profiling::pushRegion("select_leading_colour_configuration");
        proc.colour_summer().select_leading_colour_configuration(
            evt, hel_conf.settings());
        Kokkos::Profiling::popRegion();
      }

      // As we might only write non-zero events, we need to take into account
      // the zeros by multiplying with n_nonzero / n_batch. Since we might
      // have skipped entire batches with zeros only, we have to take them
      // into account here also, by adding
      // n_zero_batches_since_last_event_output * batch_size to calculate
      // n_batch.
      const long n_trials {
          (1 + batch_gen_data.n_zero_batches_since_last_write) * batch_size};
      batch_gen_data.n_zero_batches_since_last_write = 0;

      // Now the weights are correct and we can pass the event batch data to
      // the write.
      int n {batch_size};
      if (event_writer->prints_zero_events()) {
        Kokkos::Profiling::pushRegion("pulls_from_device");
        evt.pull_weights_from_device();
	evt.pull_phase_space_weights_from_device();
        evt.pull_me2_from_device();
        evt.pull_momenta_from_device();
        evt.pull_scales_from_device();
        evt.pull_alpha_s_from_device();
        evt.pull_flavour_channels();
        evt.pull_biases_from_device();
        if (event_writer->prints_leading_colour_information()) {
          evt.pull_active_lc_conf_from_device();
        }
        if (event_writer->prints_random_number_information()) {
          evt.pull_random_numbers_from_device();
        }
        Kokkos::Profiling::popRegion();
      }
      else {
        evt.pull_nonzero_events_from_device();
        n = n_nonzero;
      }

      // symmetrise the initial states if necessary
      if (evt.h.ptcl(0) != evt.h.ptcl(1))
        shuffle_z_direction_n(evt, rng, n);
      Kokkos::Profiling::pushRegion("write_n");
      event_writer->write_n(evt, n, batch_gen_data.result, n_nonzero, n_trials, proc);
      Kokkos::Profiling::popRegion();
    }
    else {
      // We could not pass an all-zero-weight event batch to the event
      // writer, remember this for a correct weight normalisation later.
      batch_gen_data.n_zero_batches_since_last_write++;
    }
    write_events_duration += timer.elapsed();
    Kokkos::Profiling::popRegion(); // end event-writer
  }
}

void Generator::precalculate_all_external_states(
    const std::vector<Pepper::Vec4>& p)
{
  detail::configure_momentum_storage(evt.h);
  for (int ptcl {0}; ptcl < evt.n_ptcl(); ptcl++) {
    evt.h.set_p(0, ptcl, (ptcl < 2) ? -p[ptcl] : p[ptcl]);
  }
  evt.push_momenta_to_device();
  for (proc.reset(); proc.advance(evt, rng);) {
    hel_conf.precalculate_all_external_states(evt);
  }
  evt.pull_currents_from_device();
}

Pepper::CVec4 Generator::external_state(int ptcl_idx, Helicity hel)
{
  Pepper::CVec4 c;
  c[0] = evt.h.c0(0, ptcl_idx, hel);
  c[1] = evt.h.c1(0, ptcl_idx, hel);
  c[2] = evt.h.c2(0, ptcl_idx, hel);
  c[3] = evt.h.c3(0, ptcl_idx, hel);
  return c;
}

std::vector<Pepper::Vec4> Generator::generate_momenta()
{
  fill_random_numbers(evt);
  proc.ps_generator().fill_p_and_do_first_ps_w_update(evt);
  return momenta();
}

std::vector<Pepper::Vec4> Generator::momenta()
{
  if (!proc.ps_generator().is_host_only()) {
    evt.pull_momenta_from_device();
  }
  std::vector<Pepper::Vec4> p (evt.n_ptcl());
  for (int ptcl {0}; ptcl < evt.n_ptcl(); ptcl++) {
    p[ptcl] = {evt.h.e(0, ptcl), evt.h.px(0, ptcl), evt.h.py(0, ptcl), evt.h.pz(0, ptcl)};
    if (ptcl < 2)
      p[ptcl] = -p[ptcl];
  }
  return p;
}

double Generator::me2(const std::vector<Pepper::Vec4>& p)
{
  detail::configure_momentum_storage(evt.h);
  for (int ptcl {0}; ptcl < evt.n_ptcl(); ptcl++) {
    evt.h.set_p(0, ptcl, (ptcl < 2) ? -p[ptcl] : p[ptcl]);
  }
  evt.push_momenta_to_device();

  evt.h.w(0) = 1.0;
  evt.push_weights_to_device();

  proc.reset_me2(evt);
  const int n_passed = cuts.fill_and_count(evt);
  if (n_passed != 0) {
    for (proc.reset(); proc.advance(evt, rng);) {
      scale_setter->fill_scales(evt);
      if (should_precalculate_all_external_states) {
        hel_conf.precalculate_all_external_states(evt);
      }
      for (hel_conf.reset(evt); hel_conf.advance(evt, proc.helicity_mask());) {
        if (!should_precalculate_all_external_states) {
          hel_conf.precalculate_external_states(evt);
        }
        perform_colour_sum(evt, hel_conf);
      }
      pdf_and_alpha_s.update_me2(evt, proc);
    }
  }

  evt.multiply_weights_by_me2();
  evt.pull_weights_from_device();
  return evt.h.w(0);
}

double Generator::me2(const std::vector<Pepper::Vec4>& p,
                      int fixed_external_current_idx,
                      const Pepper::CVec4& fixed_external_current)
{
  detail::configure_momentum_storage(evt.h);
  for (int ptcl {0}; ptcl < evt.n_ptcl(); ptcl++) {
    evt.h.set_p(0, ptcl, (ptcl < 2) ? -p[ptcl] : p[ptcl]);
  }
  evt.push_momenta_to_device();

  evt.h.w(0) = 1.0;
  evt.push_weights_to_device();

  Helicity_configurations _hel_conf {hel_conf};
  _hel_conf.set_fixed_current(fixed_external_current_idx,
                              fixed_external_current);

  proc.reset_me2(evt);
  const int n_passed = cuts.fill_and_count(evt);
  if (n_passed != 0) {
    for (proc.reset(); proc.advance(evt, rng);) {
      scale_setter->fill_scales(evt);
      if (should_precalculate_all_external_states) {
        _hel_conf.precalculate_all_external_states(evt);
      }
      Helicity_configurations_mask mask {proc.helicity_mask()};
      for (size_t i {0}; i < mask.n(); i++) {
        if ((i & (1 << fixed_external_current_idx)) != 0)
          mask.set_enabled(static_cast<int>(i), false);
      }
      for (_hel_conf.reset(evt); _hel_conf.advance(evt, mask);) {
        if (!should_precalculate_all_external_states) {
          _hel_conf.precalculate_external_states(evt);
        }
        perform_colour_sum(evt, _hel_conf);
      }
      pdf_and_alpha_s.update_me2(evt, proc);
    }
  }

  evt.multiply_weights_by_me2();
  evt.pull_weights_from_device();
  return evt.h.w(0);
}

double Generator::me2(const std::vector<Pepper::Random_number_sets>& sets,
                      const std::vector<double>& r)
{
  // fill all random numbers using our RNG,
  // then overwrite the ones provided by the user
  fill_random_numbers(evt);
  evt.pull_random_numbers_from_device();
  int offset {0};
  for (auto set : sets) {
    switch (set) {
    case Pepper::Random_number_sets::phase_space:
      for (int i {0}; i < evt.h.n_phase_space_random_numbers; ++i)
        evt.h.r(0, i) = r[offset + i];
      offset += evt.h.n_phase_space_random_numbers;
      break;
    case Pepper::Random_number_sets::flavour_process_selection:
      evt.h.r_flav_proc(0) = r[offset++];
      break;
    case Pepper::Random_number_sets::leading_colour_configuration_selection:
      evt.h.r_lc_perm(0) = r[offset++];
      break;
    case Pepper::Random_number_sets::helicity_configuration_selection:
      evt.h.r_hel(0) = r[offset++];
      break;
    }
  }
  evt.push_random_numbers_to_device();

  evt.reset_weights_and_phase_space_weights();

  // map the random numbers to momenta and take
  // the corresponding phase-space weight into account
  proc.ps_generator().fill_p_and_do_first_ps_w_update(evt);

  // calculate the squared matrix element
  proc.reset_me2(evt);
  const int n_passed = cuts.fill_and_count(evt);
  if (n_passed != 0) {
    proc.ps_generator().do_second_ps_w_update(evt);
    for (proc.reset(); proc.advance(evt, rng);) {
      scale_setter->fill_scales(evt);
      if (should_precalculate_all_external_states) {
        hel_conf.precalculate_all_external_states(evt);
      }
      for (hel_conf.reset(evt); hel_conf.advance(evt, proc.helicity_mask());) {
        if (!should_precalculate_all_external_states) {
          hel_conf.precalculate_external_states(evt);
        }
        perform_colour_sum(evt, hel_conf);
      }
      pdf_and_alpha_s.update_me2(evt, proc);
    }
  }

  evt.multiply_weights_by_phase_space_weights_and_me2();
  evt.pull_weights_from_device();
  return evt.h.w(0);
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

void Generator::evaluate_points(Event_handle& _evt,
                               const bool defer_final_weight)
{
  Kokkos::Profiling::pushRegion(__func__);

  Scale_fusion_kind scale_kind = Scale_fusion_kind::none;
  bool fuse_sampled_state = false;
#if PEPPER_HAS_NATIVE_SYCL
  scale_kind = scale_setter->native_fusion_kind();
  // Sampled mode evaluates one external-state set per process group.  Fuse
  // its helicity draw and scale into the external-state launch.  Host-only
  // phase space, host-side PDF updates and precompute-all modes keep the
  // original sequence.
  fuse_sampled_state =
      !should_precalculate_all_external_states &&
      hel_conf.can_fuse_sampled_state() &&
      scale_kind != Scale_fusion_kind::none &&
      !proc.ps_generator().is_host_only() &&
      pdf_and_alpha_s.updates_me2_on_device();
#endif

  Kokkos::Profiling::pushRegion("fill_scales");
  if (!fuse_sampled_state)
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
  proc.reset_me2(_evt);

  hel_conf.reset(_evt);
  while (true) {
    bool active = false;
    if (fuse_sampled_state) {
      Kokkos::Profiling::pushRegion("precalculate_external_states");
      active = hel_conf.advance_fused_sampled(
          _evt, proc.helicity_mask(), scale_kind,
          scale_setter->fixed_mu2());
      Kokkos::Profiling::popRegion();
    }
    else {
      active = hel_conf.advance(_evt, proc.helicity_mask());
      if (active && !should_precalculate_all_external_states) {
        Kokkos::Profiling::pushRegion("precalculate_external_states");
        hel_conf.precalculate_external_states(_evt);
        Kokkos::Profiling::popRegion();
      }
    }
    if (!active)
      break;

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

  // Multiply event weights with phase-space and ME2 results. The native
  // generation hot path can defer this into the fused final reduction.
  if (!defer_final_weight)
    _evt.multiply_weights_by_phase_space_weights_and_me2();

  Kokkos::Profiling::popRegion(); // end __func__
}

void Generator::perform_colour_sum(Event_handle& _evt,
                                   Helicity_configurations& _hel_conf)
{
  Kokkos::Profiling::pushRegion("Generator::perform_colour_sum");
  Timer timer;
  // ME slots are overwritten (not accumulated) by the first QED permutation
  // of each QCD slot inside the fused kernel, so no pre-zeroing launch is
  // needed here; see update_matrix_element_kernel(first_qed).
  // Build the compact launch descriptors for the whole batch. The QED
  // permutation indices are contiguous across QCD groups, so a descriptor
  // only needs [qed_begin, qed_end); final_idx and pb are derived in-kernel
  // from the permutation view and the event particle ids. One descriptor per
  // QCD group covers all of its QED permutations sequentially in a single
  // work-item, which is exactly the old chunked accumulation order (the
  // intermediate acc_re/acc_im register values are identical), so no
  // cross-work-item dependency exists even for large QED groups.
  Fused_qcd_group_set group_set;
  bool group_overflow {false};
  for (int qcd_perm_idx {0}, perm_idx {0};
       qcd_perm_idx < proc.permutations().n_qcd(); ++qcd_perm_idx) {
    const int n_qed {proc.permutations().n_qed(qcd_perm_idx)};
    if (group_set.n_groups >= Fused_qcd_group_set::kMaxGroups) {
      group_overflow = true;
      break;
    }
    Fused_qcd_group& group {group_set.groups[group_set.n_groups++]};
    group.qcd_perm_idx = qcd_perm_idx;
    group.qed_begin = perm_idx;
    group.qed_end = perm_idx + n_qed;
    group.qed_base = 0;
    group.perm_sign = proc.permutations().sign(qcd_perm_idx);
    perm_idx += n_qed;
  }

  if (!group_overflow) {
    // One native launch for all QCD groups of this batch.
    bg.fused_prepare_perform_update_multi(_evt, _hel_conf,
                                          proc.permutations(), group_set);
  } else {
    // Descriptor capacity exceeded (very large multiplicity): preserve the
    // original per-group launch sequence exactly.
    for (int qcd_perm_idx {0}, perm_idx {0};
         qcd_perm_idx < proc.permutations().n_qcd(); ++qcd_perm_idx) {
      const int n_qed {proc.permutations().n_qed(qcd_perm_idx)};
      Fused_qcd_group group;
      group.qcd_perm_idx = qcd_perm_idx;
      group.qed_begin = perm_idx;
      group.qed_end = perm_idx + n_qed;
      group.qed_base = 0;
      group.perm_sign = proc.permutations().sign(qcd_perm_idx);
      perm_idx += n_qed;
      bg.fused_prepare_perform_update(_evt, _hel_conf,
                                      proc.permutations(), group);
    }
  }
  Timer timer_me2;
  proc.colour_summer().update_me2(_evt, _hel_conf.settings(), prefactor());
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
