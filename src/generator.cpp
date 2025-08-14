// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
// SPDX-FileCopyrightText: © 2024 Joshua Isaacson <isaacson@fnal.gov>
// SPDX-FileCopyrightText: © 2025 Carla Lopez <calopez@student.ethz.ch>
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
#include "shuffle_z_direction.h"
#include "timing.h"
#include <fstream>
#include <iomanip>

using Pepper::Helicity_treatment;

Generator::Generator(Settings& s, const SM_parameters& sm)
    : mc_targets {s},
      proc {s, sm},
      event_reader {s.event_input_path},
      rng {s},
      cuts {s.cuts},
      chili_outlier_filter {s.e_cms, s.diagnostics},
      hel_conf {s.helicity_settings, proc.n_ptcl()},
      should_precalculate_all_external_states {hel_conf.settings().treatment ==
                                               Helicity_treatment::summed},
      evt {proc, hel_conf.settings(), s.batch_size,
           proc.ps_generator().n_random_numbers()},
      bg {proc.n_ptcl(), sm},
      me2_only {s.me2_only},
      scale_setter {create_scale_setter(s.scale2_spec)},
      pdf_and_alpha_s {s, sm},
      ps_settings {s.phase_space},
      diagnostics {s.diagnostics}
{
  if (s.batch_size > 0 && !mc_targets.are_trivial())
    initialise_event_output(s, sm);

  if (scale_setter->is_fixed())
    pdf_and_alpha_s.set_fixed_mu2(scale_setter->fixed_mu2());
}

void Generator::initialise_event_output(const Settings& s, const SM_parameters& sm)
{
  event_writer = create_event_writer(s, sm);
  if (!event_writer)
    return;

  if (event_writer->prints_leading_colour_information())
    evt.add_required_nonzero_event_data_components(
        Event_data_component::leading_colour_configuration);
  if (event_writer->prints_random_number_information()) {
    if (Kokkos::device_id() != -1) {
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
      fill_momenta_and_weights_duration);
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

  const bool was_process_summing_enabled {proc.summing_enabled()};
  proc.set_summing_enabled(true);

  for (int b {0}; b < 1; ++b) {
    // TODO: Accidentally, we found that setting all momenta to zero
    // gives NaN MEs for all helicities that should be enabled.
    // Could this be the most numerically stable way even to find them?
    // You can test this by just commenting out the fill line.
    rng.fill(_evt);

    _evt.reset_weights();

    // We can use the same phase-space point for all flavour channels of our
    // process. Hence let's fill it and check cuts once for all of them.
    proc.reset();
    proc.advance(_evt, rng);
    fill_momenta_and_apply_cuts(_evt);
    const int n_passed = _evt.n_nonzero();
    if (!n_passed) {
      b--;
      continue;
    }

    for (proc.reset(); proc.advance(_evt, rng);) {

      _hel_conf.precalculate_all_external_states(_evt);
      std::vector<double> me2(_hel_conf.n_helicities(), 0.0);
      for (_hel_conf.reset(_evt);
           _hel_conf.advance(_evt, proc.helicity_mask());) {
        proc.reset_me2(_evt);
        perform_colour_sum(_evt, _hel_conf);
        _evt.pull_me2_from_device();
        me2[_evt.h.hel_conf_idx(0)] = _evt.h.me2(0);
      }

      for (size_t i {0}; i < me2.size(); ++i) {
        if (Mpi::is_main_rank() && Msg::verbosity >= Msg::Verbosity::debug) {
          print(MARK_DEBUG, " - ", std::setw(3), i, " (");
          for (int p {0}; p < evt.h.n_ptcl; ++p) {
            print(calculate_helicity(i, p));
          }
          print(") = ", std::setw(12), std::left, me2[i], std::right);
        }
        if (me2[i] == 0.0) {
          // Configure the *proper* helicity configurations object to ignore
          // this helicity configuration since the corresponding colour-summed
          // ME evaluates to zero.
          proc.set_helicity_enabled(i, false);
          if (Mpi::is_main_rank() && Msg::verbosity >= Msg::Verbosity::debug) {
            println(" -> disabled");
          }
        }
        else {
          if (Mpi::is_main_rank() && Msg::verbosity >= Msg::Verbosity::debug) {
            println();
          }
        }
        // NOTE: Do not activate helicity configurations that have already been
        // disabled.  This might be the case when cached_summing is used,
        // because the Helicity_configurations object will have already disabled
        // some of its configs.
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
  proc.set_summing_enabled(was_process_summing_enabled);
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
        "Pulling random numbers for flavour process selection from "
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
  proc.ps_generator().fill_momenta_and_weights(_evt);
  fill_momenta_and_weights_duration += timer.elapsed();
  if (proc.ps_generator().is_host_only()) {
    // When Pairing pepper with a host-only PS generator, we need to push
    // the momenta and weights to the device for the remaining processing
    _evt.push_momenta_to_device();
    _evt.push_x12_to_device();
    _evt.push_weights_to_device();
  }
  if (proc.ps_generator().requires_chili_outlier_filter()) {
    chili_outlier_filter.run(_evt);
  }
  cuts.fill(_evt);
  if (proc.ps_generator().allows_phase_space_biasing()) {
    // Important that this happens only after the cuts have been evaluated
    // to make sure that potential NaNs have been filtered out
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

  std::ofstream summary_ofstream;
  if (diagnostics & Diagnostic::optimisation) {
    // Write out additional iteration data
    summary_ofstream.open(Paths::process_diagnostics + "/optimisation.csv");
    summary_ofstream << "itn, xs, xs_err, wgt_avg, wgt_avg_err, chi2/dof, Q\n";
  }

  for (int n_iter {0}; n_iter < ps_settings.optimisation.n_iter ||
                       !proc.training_has_saturated();
       n_iter++) {

    proc.start_iteration();

    while (proc.survey_data.iter_result.n_nonzero <
           static_cast<long>(std::ceil(n_nonzero_min))) {
      fill_random_numbers(evt);

      for (proc.reset(); proc.advance(evt, rng);) {
        evt.reset_weights();
        fill_momenta_and_apply_cuts(evt);
        int n_passed = evt.n_nonzero();
        // TODO: Add shortcut in case there are zero events that passed the cuts.
        if (n_passed != 0) {
          evaluate_points(evt);
        }
        proc.update_iter_stats(batch_size, n_passed);

        evt.pull_weights_from_device();
        evt.pull_me2_from_device();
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
      batch_size * proc.survey_data.phasespace_efficiency / n_nonzero_min);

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

  Progress::Optimisation_observer progress_observer {
      ps_settings.integration.n_iter,
      ps_settings.integration.n_nonzero_min_growth_factor};
  for (int n_iter {n_iter_start};
       n_iter < ps_settings.integration.n_iter || !integrator.has_saturated();
       n_iter++) {

    proc.start_iteration();

    while (proc.survey_data.iter_result.n_nonzero <
           static_cast<long>(std::ceil(n_nonzero_min))) {
      fill_random_numbers(evt);

      for (proc.reset(); proc.advance(evt, rng);) {
        evt.reset_weights();
        fill_momenta_and_apply_cuts(evt);
        int n_passed = evt.n_nonzero();
        if (n_passed != 0) {
          evaluate_points(evt);
        }
        proc.update_iter_stats(batch_size, n_passed);

        evt.pull_weights_from_device();
        evt.pull_me2_from_device();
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
    const auto oldprecision = std::cout.precision(15);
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
    fill_random_numbers(evt);
  }

  // give the event reader a chance to overwrite random numbers (note that
  // currently we always fill all random numbers first and then the event
  // reader can overwrite whatever it feels like; it would be more efficient
  // to only fill random numbers that are not read in, but that would also
  // complicate the implementation for a use case that's not performance
  // critical so far)
  event_reader.read_random_numbers_if_available(evt);

  int n_passed {0}, n_nonzero {0};

  for (proc.reset(); proc.advance(evt, rng);) {

    // give the event reader a chance to set weights, otherwise reset them
    if (!event_reader.read_weights_if_available(evt))
      evt.reset_weights();

    fill_momenta_and_apply_cuts(evt);
    n_passed = evt.n_nonzero();
    n_nonzero = n_passed;
    if (n_passed != 0) {
      evaluate_points(evt);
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
  proc.ps_generator().fill_momenta_and_weights(evt);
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
  cuts.fill(evt);
  const int n_passed = evt.n_nonzero();
  if (n_passed != 0) {
    for (proc.reset(); proc.advance(evt, rng);) {
      scale_setter->fill_scales(evt);
      pdf_and_alpha_s.update_weights(evt, proc);
      if (should_precalculate_all_external_states) {
        hel_conf.precalculate_all_external_states(evt);
      }
      for (hel_conf.reset(evt); hel_conf.advance(evt, proc.helicity_mask());) {
        if (!should_precalculate_all_external_states) {
          hel_conf.precalculate_external_states(evt);
        }
        perform_colour_sum(evt, hel_conf);
      }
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
  cuts.fill(evt);
  const int n_passed = evt.n_nonzero();
  if (n_passed != 0) {
    for (proc.reset(); proc.advance(evt, rng);) {
      scale_setter->fill_scales(evt);
      pdf_and_alpha_s.update_weights(evt, proc);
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

  // map the random numbers to momenta and take
  // the corresponding phase-space weight into account
  evt.reset_weights();
  proc.ps_generator().fill_momenta_and_weights(evt);

  // calculate the squared matrix element
  proc.reset_me2(evt);
  cuts.fill(evt);
  const int n_passed = evt.n_nonzero();
  if (n_passed != 0) {
    proc.ps_generator().update_weights(evt);
    for (proc.reset(); proc.advance(evt, rng);) {
      scale_setter->fill_scales(evt);
      pdf_and_alpha_s.update_weights(evt, proc);
      if (should_precalculate_all_external_states) {
        hel_conf.precalculate_all_external_states(evt);
      }
      for (hel_conf.reset(evt); hel_conf.advance(evt, proc.helicity_mask());) {
        if (!should_precalculate_all_external_states) {
          hel_conf.precalculate_external_states(evt);
        }
        perform_colour_sum(evt, hel_conf);
      }
    }
    evt.pull_me2_from_device();
  }

  evt.multiply_weights_by_me2();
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

void Generator::evaluate_points(Event_handle& _evt)
{
  Kokkos::Profiling::pushRegion(__func__);
  Kokkos::Profiling::pushRegion("fill_scales");
  scale_setter->fill_scales(_evt);
  Kokkos::Profiling::popRegion();

  Kokkos::Profiling::pushRegion("update_weights");

  // before computing any new matrix elements we should reset the old ones
  proc.reset_me2(_evt);


  // We need to keep track of where the weights have been updated last, on
  // device or on host, in the following, because both the phase-space weight
  // and the pdf/alphas weights might either be host-only or not, depending on
  // the compile-time configuration and the run-time settings.
  // Note that we don't need to bother whether we actually have a host/device
  // split or not here, because the pull/push functions will just do nothgin if
  // there is only a host to begin with.
  bool last_weight_update_on_device {true};

  if (!me2_only) {
    // make sure the weights are where we need them to be
    if (last_weight_update_on_device && proc.ps_generator().is_host_only()) {
      _evt.pull_weights_from_device();
      last_weight_update_on_device = false;
    }
    // update phase-space weights
    Timer timer;
    proc.ps_generator().update_weights(_evt);
    const double duration {timer.elapsed()};
    phase_space_weights_duration += duration;
    phase_space_duration += duration;
  }

  // make sure the weights are where we need them to be
  if (last_weight_update_on_device &&
      !pdf_and_alpha_s.updates_weights_on_device()) {
    _evt.pull_weights_from_device();
    last_weight_update_on_device = false;
  }
  else if (!last_weight_update_on_device &&
           pdf_and_alpha_s.updates_weights_on_device()) {
    _evt.push_weights_to_device();
    last_weight_update_on_device = true;
  }

  // update PDF and AlphaS weights
  pdf_and_alpha_s.update_weights(_evt, proc);

  // push back weights if they have been updated on the host last
  if (!last_weight_update_on_device) {
    _evt.push_weights_to_device();
  }

  Kokkos::Profiling::popRegion();

  if (should_precalculate_all_external_states) {
    Kokkos::Profiling::pushRegion("precalculate_all_external_states");
    hel_conf.precalculate_all_external_states(_evt);
    Kokkos::Profiling::popRegion();
  }

  for (hel_conf.reset(_evt); hel_conf.advance(_evt, proc.helicity_mask());) {

    if (!should_precalculate_all_external_states) {
      Kokkos::Profiling::pushRegion("precalculate_external_states");
      hel_conf.precalculate_external_states(_evt);
      Kokkos::Profiling::popRegion();
    }

    perform_colour_sum(_evt, hel_conf);
  }
  _evt.multiply_weights_by_me2();
  if (!me2_only &&
      (hel_conf.settings().treatment == Helicity_treatment::sampled)) {
    Kokkos::Profiling::pushRegion("update_helicity_weights");
    proc.update_helicity_weights(_evt);
    Kokkos::Profiling::popRegion();
  }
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
      bg.update_matrix_elements(_evt, _hel_conf, proc.permutations(),
                                qcd_perm_idx);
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
  phase_space_duration = 0.0;
  evaluate_points_duration = 0.0;
  fill_momenta_and_weights_duration = 0.0;
  phase_space_weights_duration = 0.0;
  bg.reset_diagnostics();
  cuts.reset_diagnostics();
  chili_outlier_filter.reset_diagnostics();
  proc.ps_generator().reset_diagnostics();
  hel_conf.reset_diagnostics();
  rng.reset_diagnostics();
  pdf_and_alpha_s.reset_diagnostics();
}
