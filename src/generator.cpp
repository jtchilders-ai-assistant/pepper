#include "generator.h"
#include "config.h"
#include "floating_point_comparisons.h"
#include "mpi.h"
#include "paths.h"
#include "print.h"
#include "settings.h"
#include "timing.h"
#include <boost/histogram.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace fs = std::filesystem;

Generator::Generator(const Settings& s, const SM_parameters& sm)
    : proc {s, sm}, cuts {s.cuts}, hel_conf {s.helicity_settings,
                                                   proc.n_ptcl()},
      should_precalculate_all_external_states {hel_conf.settings().treatment ==
                                               Helicity_treatment::summed},
      evt {proc, hel_conf.settings(), s.batch_size},
      bg {proc.n_ptcl(), sm}, me2_only {s.me2_only},
      diagnostic_output_enabled {s.diagnostic_output_enabled},
      pdf {s}, integration_settings {s.integration}
{
  Paths::create_paths(s, proc);

  for(int i{0}; i<proc.n_procs(); ++i)
    unweighter.push_back({-1});

  // Only when an external lepton pair is present, we need to do another
  // recursion pass with the Z as a propagator (instead of the photon).
  if (proc.n_lepton_pairs() > 0 && sm.ew.z_enabled)
    active_neutral_gauge_bosons.push_back(Z);

  event_writer = create_event_writer(s, proc);
}

Generator::~Generator()
{
  Timing::register_duration("Event retrieval and output",
                            write_events_duration);
}

void Generator::optimise()
{
  VERBOSE("");
  STATUS("Run helicity configuration optimisation ...");

  // Make a copy of the main event loop's helicity settings, as we might need
  // to some adjustments next.
  Helicity_settings hel_settings {hel_conf.settings()};

  if (hel_settings.treatment == Helicity_treatment::fixed)
    // For now, we only optimise to filter out non-zero helicity
    // configuration. Hence, if a fixed configuration is to be used, there is
    // nothing to do.
    return;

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

  // Use custom objects configured for helicity summing and with batches
  // consisting of a single event only, to find all helicities
  // that are zero anyway.
  Helicity_configurations _hel_conf {hel_settings, proc.n_ptcl()};
  Event_data _evt {proc, hel_settings, 1};

  const bool was_process_summing_enabled {proc.set_summing_enabled(true)};

  for (int b {0}; b < 1; ++b) {
    // TODO: Accidentally, we found that setting all momenta to zero
    // gives NaN MEs for all helicities that should be enabled.
    // Could this be the most numerically stable way even to find them?
    // You can test this by just commenting out the fill line.
    rng.fill(_evt);

    // If we want to combine flavour processes with different final states
    // into one process, we should move this in the loop below.
    proc.reset();
    proc.advance(_evt);
    proc.ps_generator()->fill_momenta(_evt);
    cuts.fill(_evt);
    const int n_passed = _evt.n_nonzero();
    if (!n_passed) {
      b--;
      continue;
    }

    for (proc.reset(); proc.advance(_evt);) {

      _hel_conf.precalculate_all_external_states(_evt);
      std::vector<double> me2(_hel_conf.n_helicities(), 0.0);
      double me2_max {0.0};
      for (_hel_conf.reset(_evt);
           _hel_conf.advance(_evt, proc.helicity_mask());) {
        proc.reset_me2(_evt);
        perform_colour_sum(_evt, _hel_conf);
        _evt.pull_me2_from_device();
        me2[_evt.hel_conf_idx()[0]] = _evt.me2(0);
        me2_max = std::max(me2_max, std::abs(_evt.me2(0)));
      }
      DEBUG("ME2_max = ", me2_max);

      for (size_t i {0}; i < me2.size(); ++i) {
        if (Msg::verbosity >= Msg::Verbosity::debug) {
          print(MARK_DEBUG, " - ", std::setw(3), i, " (");
          for (int p {0}; p < evt.n_ptcl(); ++p) {
            print(calculate_helicity(i, p));
          }
          print(") = ", std::setw(12), std::left, me2[i], std::right);
        }
        if (almost_zero(me2[i], 1e-18 * me2_max)) {
          // Configure the *proper* helicity configurations object to ignore
          // this helicity configuration since the corresponding colour-summed
          // ME evaluates to zero.
          proc.set_helicity_enabled(i, false);
          if (Msg::verbosity >= Msg::Verbosity::debug) {
            println(" -> disabled");
          }
        }
        else {
          if (Msg::verbosity >= Msg::Verbosity::debug) {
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
              "'. This indicates that this process is invalid. "
              "Will exit.");
        exit(1);
      }

      VERBOSE(proc.current_uid(), " -> ",
              proc.n_active_helicities(), " of ", hel_conf.n_helicities(),
              " helicity configurations are active");
    }
  }

  // reset everything
  proc.set_summing_enabled(was_process_summing_enabled);
  proc.full_reset();

  VERBOSE("Done ");
}

void Generator::setup_unweighting()
{
  VERBOSE("");
  STATUS("Run unweighting optimisation step 1/2 (find mean weight and "
         "optimise) ...");

  const int batch_size {evt.batch_size()};
  proc.set_summing_enabled(integration_settings.process_summing_phase_opt);

  // try to load w_max from the cache
  // FIXME: do we want to have a single folder per process or do we want one per
  // Flavor Process Group
  // FIXME: need to do this once per flavor process group
  fs::path unweighting_path {Paths::cache + "/unweighting"};
  if (fs::exists(unweighting_path) &&
      integration_settings.use_cached_results_if_possible) {
    std::ifstream file {unweighting_path.string()};
    double w_max, eff;
    file >> w_max;
    file >> eff;
    proc.set_selection_weights_from_stream(file);
    VERBOSE("Will use cached results");
    VERBOSE("-> maximum weight: ", w_max);
    VERBOSE("-> expected overall efficiency: ", eff * 100, " %");
    VERBOSE("Done");
    // FIXME: this unweighter is meaningless, needs to be done once per flavor
    // process group
    unweighter[0].w_max = w_max;
    if (event_writer)
      event_writer->set_expected_n_nonzero_per_batch(eff * batch_size);
    return;
  }

  // Make weight histograms
  using namespace boost::histogram;
  axis::regular<double, axis::transform::log> r_log {100, 1.0e-4, 1.0e6};
  auto h = make_histogram(r_log);
  std::vector weight_histogramms {h};
  for (int i {1}; i < proc.n_procs(); ++i)
    weight_histogramms.push_back(make_histogram(r_log));

  // TODO: split this up
  double n_nonzero_min {integration_settings.n_nonzero_min_phase_opt};

  // the overall Monte-Carlo results (for both steps, or only the max-finding
  // step)
  MC_result result;
  std::vector<MC_result> partial_find_max_result(proc.n_procs());

  // TODO: maybe reinstate simpler logic when only a single process is present
  // when we sample processes, we also need partial results for each one
  std::vector<MC_result> partial_results(proc.n_procs());

  double mean_weight {0.0};
  double phasespace_efficiency {1.0};
  double unweighting_efficiency {1.0};
  bool did_find_mean {false};
  std::vector<double> w_max (proc.n_procs(), std::numeric_limits<double>::lowest());

  for (int n_iter {0};; n_iter++) {

    MC_result iter_result;

    std::vector<MC_result> partial_iter_results (proc.n_procs());

    while (iter_result.n_nonzero < n_nonzero_min) {
      // need to fill the random numbers for process selection. The remainings
      // random numbers will be diced again below
      rng.fill(evt);
      for (proc.reset(); proc.advance(evt);) {
        rng.fill(evt);
        proc.reset_me2(evt);
        proc.ps_generator()->fill_momenta(evt);
        cuts.fill(evt);

        int n_passed = evt.n_nonzero();
        if (n_passed != 0) {
          evaluate_points(evt);
        }

        evt.pull_weights_from_device();
        evt.pull_me2_from_device();

        partial_iter_results[proc.current()].n_trials += evt.batch_size();
        partial_iter_results[proc.current()].n_nonzero_after_cuts += n_passed;
        partial_iter_results[proc.current()].n_nonzero += n_passed;

        if(!proc.summing_enabled() || proc.current() == 0) {
          // we only update the iter_result once if process summing
          iter_result.n_trials += evt.batch_size();
          iter_result.n_nonzero_after_cuts += n_passed;
          iter_result.n_nonzero += n_passed;
        }

        // Update running Monte-Carlo sums and fill weight histogram
        for (int i {0}; i < batch_size; ++i) {
          const double weight {evt.w(i) * evt.me2(i)};

          // fill summed Monte Carlo result
          const double summed_weight {proc.sampling_factor() * weight};
          iter_result.sum += summed_weight;
          iter_result.sum2 += summed_weight * summed_weight;

          // Fill flavour-process dependent results / histogramms
          const auto cp = proc.current();
          partial_iter_results[cp].sum += weight;
          partial_iter_results[cp].sum2 += weight * weight;
          if (weight != 0.0 && did_find_mean) {
            weight_histogramms[cp](summed_weight / mean_weight);
            w_max[cp] = std::max(w_max[cp], summed_weight);
          }
        }

        // supply each ps generator with its training data
        if (!me2_only && !did_find_mean){
          proc.ps_generator()->add_training_data(evt);
        }

      } // end process loop

    } // end while loop


    // Update running Monte-Carlo sums and fill weight histogram
    // by filling partial monte carlo results into the filled one
    for (int i {0}; i<proc.n_procs(); ++i){
      partial_results[i] += partial_iter_results[i];
    }

#if 0
    // FIXME:
    // reinstate MPI
    iter_result.mpi_sum();
#endif

    // TODO: implement smart method to skip iterations
    // This could e.g. be useful when the integrator has not been optimised and
    // the initial xs has large uncertainties.
    result += iter_result;

    if (did_find_mean) {
      for (int i {0}; i < proc.n_procs(); ++i)
        partial_find_max_result[i] += partial_iter_results[i];
    }
    if (!did_find_mean)
      INFO("Step ", n_iter + 1, "/",
           integration_settings.n_iter_phase_opt, ": ", result);
    else
      INFO("Step ", n_iter + 1, "/",
           integration_settings.n_iter_phase_int, ": ", result);
    int idx = 0;
    for (auto res : partial_results) {
      double rel_unc {1.0};
      if (res.mean() != 0.0)
        rel_unc = res.stddev() / res.mean();
      if (Msg::verbosity > Msg::Verbosity::info) {
        std::cout << "  -> " << proc[idx].uid() << " " << Msg::green
                  << res.mean() << " +- " << res.stddev() << " pb" << Msg::reset
                  << " (" << rel_unc * 100.0 << " %"
                  << ")\n";
      }
      idx++;
    }

# if 0
    if (!proc.summing_enabled() && proc.n_procs() > 1) {
      for (int i {0}; i < proc.n_procs(); ++i) {
        partial_iter_results[i].mpi_sum();
        partial_results[i] += partial_iter_results[i];
      }
    }
# endif

    // adapt phase space generator
    if (!me2_only && !did_find_mean){
      for(int i{0}; i<proc.n_procs(); ++i)
        proc.ps_generator(i)->optimise();
    }

    if (!did_find_mean &&
        n_iter + 1 == integration_settings.n_iter_phase_opt) {
      did_find_mean = true;
      for (int i {0}; i < proc.n_procs(); ++i)
        proc.ps_generator()->stop_optimisation();
      mean_weight = result.sum / result.n_nonzero;
      phasespace_efficiency = double(result.n_nonzero) / result.n_trials;
      proc.set_summing_enabled(integration_settings.process_summing_phase_int);
      VERBOSE("-> mean non-zero weight: ", mean_weight);
      VERBOSE("Done");
      n_iter = -1;
      VERBOSE("");
      STATUS("Run unweighting optimisation step 2/2 (find maximum weight) ...");
    }

    // update selection weights
    if (did_find_mean) {
      proc.set_selection_weights_from_means(partial_results);
      if (n_iter + 1 == integration_settings.n_iter_phase_int) {
        break;
      }
    }
    else {
      proc.set_selection_weights_from_variances(partial_results);
    }

    // TODO split this up for optimisation and integration phase
    n_nonzero_min *= integration_settings.n_nonzero_min_growth_factor_phase_opt;

  } // end iter loop

  // synchronise histograms from all workers

#if 0
  for (auto x : indexed(h, coverage::all)) {
    double n_entries {*x};
    Mpi::sum_d(n_entries);
    if (Mpi::is_main_rank())
      h.at(x.index()) = n_entries;
  }
# endif

  // find "maximum" weight (allowing for at most 0.1 % of the cross section to
  // be coming from overweight events)
  double find_max_xs {0};
  for (auto pr : partial_find_max_result)
    find_max_xs += pr.mean();
  const double non_overweight_weight_sum {0.999 * find_max_xs};

  for (int i {0}; i < proc.n_procs(); ++i) {
    const auto res_i = partial_find_max_result[i];
    const auto h_i = weight_histogramms[i];
    const double mean_weight_i = res_i.sum / res_i.n_nonzero;
    double sum {0.0};
    double w_max_from_histo {1.0e6 * mean_weight_i};
    double last_nonzero {w_max_from_histo};
    for (auto x : indexed(h_i, coverage::all)) {
      sum += (*x) * x.bin(0).lower();
      if (sum >= non_overweight_weight_sum) {
        w_max_from_histo = x.bin(0).upper() * mean_weight_i;
        break;
      }
      if ((*x) > 0)
        last_nonzero = x.bin(0).upper() * mean_weight_i;
    }
    w_max_from_histo = std::min(w_max_from_histo, last_nonzero);
    // If we select the last filled bin to determine w_max_from_histo and then
    // take the right bin edge, we have w_max_from_histo > w_max. In that case,
    // we just use w_max.
#if 0
    Mpi::max_d(w_max);
#endif
    w_max[i] = std::min(w_max[i], w_max_from_histo);
#if 0
    Mpi::cast_d(w_max);
#endif
    // TODO: Use w (= phase space weight * me2) instead of w (= phase space
    // weight), such that we do not need to multiply w and me2 whenever we want
    // to get the full event weight.
  }

  // set up unweighting
  proc.set_selection_weights_from_weight_maxs(w_max);

  for (int i {0}; i < proc.n_procs(); ++i) {
    unweighter[i].w_max = w_max[i];
    // we need to reapply the selection weights after the unweighting is done
    unweighter[i].weight_factor = proc.selection_weight(i);
  }

  // FIXME: this is not a real unweighting efficiency
  unweighting_efficiency = mean_weight / w_max[0];
  if (event_writer)
    event_writer->set_expected_n_nonzero_per_batch(
        phasespace_efficiency * unweighting_efficiency * batch_size);

  if (Mpi::is_main_rank()) {
    std::ofstream file {unweighting_path.string()};
    // FIXME: this does not work properly at the moment
    // cf. FIXME at the beginning of method
    file << w_max << '\n';
    file << phasespace_efficiency * unweighting_efficiency << '\n';
    proc.write_selection_weights_to_stream(file);

    if (diagnostic_output_enabled) {
      // Output weight histogram in CSV format
      std::ofstream f {Paths::diagnostics + "/weight_histogram.dat"};
      f << "#mean_weight=" << mean_weight << '\n';
      // FIXME output the correct trials
      f << "#n_events=" << partial_find_max_result[0].n_trials << '\n';
      f << "Weight (left bin edge),Number of events\n";
      for (auto x : indexed(h, coverage::all)) {
        f << x.bin(0) << ',' << *x << '\n';
      }
    }
  }

  VERBOSE("-> maximum weight: ", w_max);

  // compute and print the partial unweighting efficiencies
  // as well as the expected mean unweighting efficiencies
  const double sum_of_wmax {std::accumulate(w_max.cbegin(), w_max.cend(), 0.0)};
  double mean_unw_eff {0};
  VERBOSE("Expected unweighting efficiencies:");
  for (int i {0}; i < proc.n_procs(); ++i) {
    const auto res_i = partial_find_max_result[i];
    const double mean_weight_i = res_i.sum / res_i.n_nonzero;
    mean_unw_eff += mean_weight_i / sum_of_wmax;
    VERBOSE(" -> ", proc[i].uid(),
            ", unw eff = ", mean_weight_i / w_max[i] * 100, " %");
  }
  // compute estimate mean unw. eff
  VERBOSE(" -> mean : ", mean_unw_eff * 100, " %");
  VERBOSE("Done");
}

MC_result Generator::generate_batches(int n_batches)
{
  VERBOSE();
  STATUS("Begin generating ", n_batches, " event batch(es) ...");
  // TODO also add intermediate outputs
  rng.reset();

  // Prepare calculation of running Monte-Carlo sums and results
  MC_result result;

  for (int b {0}, n_zero_batches_since_last_event_output {0}; b < n_batches;
       ++b) {
    rng.fill(evt);
    proc.reset_me2(evt);

    int n_passed, n_nonzero;

    for (proc.reset(); proc.advance(evt);) {

      proc.ps_generator()->fill_momenta(evt);
      cuts.fill(evt);
      n_passed = evt.n_nonzero();
      n_nonzero = n_passed;
      if (n_passed != 0) {
        evaluate_points(evt);
      }

      if (unweighter[proc.current()].enabled()) {
        unweighter[proc.current()].unweight(evt);
        n_nonzero = evt.n_nonzero();
      }

      // Update running Monte-Carlo sums
      result.sum += evt.xs_sum();
      result.sum2 += evt.xs2_sum();
    }

    // Update current Monte-Carlo result
    result.n_trials += evt.batch_size();
    result.n_nonzero_after_cuts += n_passed;
    result.n_nonzero += n_nonzero;

    if (event_writer) {
      Timer timer;

      if (n_nonzero != 0 || event_writer->prints_zero_events()) {
        // We usually only write non-zero events to not waste I/O, but if the
        // event writer wants to print zero-weight events, we pass them on to
        // it.

        // TODO: In write_n() etc., we use w*me2, which is a bit weird; So do
        // something like w *= me2 above.

        // As we might only write non-zero events, we need to take into account
        // the zeros by multiplying with n_nonzero / n_batch. Since we might
        // have skipped entire batches with zeros only, we have to take them
        // into account here also, by adding
        // n_zero_batches_since_last_event_output * batch_size to calculate
        // n_batch.
        const int n_trials {(1 + n_zero_batches_since_last_event_output) *
                            evt.batch_size()};
        n_zero_batches_since_last_event_output = 0;

        // Now the weights are correct and we can pass the event batch data to
        // the write.
        int n {evt.batch_size()};
#if CUDA_FOUND
        if (event_writer->prints_zero_events()) {
          evt.pull_weights_from_device();
          evt.pull_me2_from_device();
          evt.pull_momenta_from_device();
        }
        else {
          evt.pull_nonzero_events_from_device();
          n = n_nonzero;
        }
#endif
        event_writer->write_n(evt, n, result, n_nonzero, n_trials);
      }
      else {
        // We could not pass an all-zero-weight event batch to the event
        // writer, remember this for a correct weight normalisation later.
        n_zero_batches_since_last_event_output++;
        if (b == n_batches - 1) {
          // We do not want to end with an all-zero batch, as this would break
          // the normalisation of our event writeout. So, try again.
          VERBOSE("Last batch was zero. Continue to end on a batch with at least one non-zero event");
          b--;
        }
      }
      write_events_duration += timer.elapsed();
    }
  }

  result.mpi_sum();
  INFO(result);

  double ps_eff {1.0};
  if (result.n_trials > 0)
    ps_eff = result.n_nonzero_after_cuts / double(result.n_trials);

  double unw_eff {1.0};
  if (result.n_nonzero_after_cuts > 0)
    unw_eff = result.n_nonzero / double(result.n_nonzero_after_cuts);

  VERBOSE("-> phase-space efficiency: ", ps_eff * 100.0, " %");
  if (unweighter[proc.current()].enabled()) {
    VERBOSE("-> unweighting efficiency: ", unw_eff * 100.0, " %");
  }
  VERBOSE("Done");

  return result;
}

void Generator::evaluate_points(Event_data&){
  if (!me2_only) {
    proc.ps_generator()->update_weights(evt);
    pdf.update_weights(evt);
  }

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

void Generator::perform_colour_sum(Event_data& _evt,
                                   Helicity_configurations& _hel_conf)
{
  for (int qcd_perm_idx {0}, perm_idx {0};
       qcd_perm_idx < proc.permutations().n_qcd(); ++qcd_perm_idx) {
    bg.reset_matrix_elements(_evt, _hel_conf, qcd_perm_idx);
    for (int qed_perm_idx {0};
         qed_perm_idx < proc.permutations().n_qed(qcd_perm_idx);
         ++qed_perm_idx, ++perm_idx) {
      bg.prepare(_evt, _hel_conf, proc.permutations(), perm_idx);
      for (Ptcl_num boson : active_neutral_gauge_bosons) {
        bg.set_active_neutral_gauge_boson(boson);
        if (boson == PHOTON) {
          bg.reset_internal_currents(_evt);
        }
        else {
          bg.reset_internal_currents_for_qed_dependants(_evt);
        }
        bg.perform(_evt);
        bg.update_matrix_elements(_evt, _hel_conf, proc.permutations(),
                                  qcd_perm_idx);
      }
    }
  }
  proc.colour_summer().update_me2(_evt, _hel_conf.settings(), prefactor());
}

double Generator::prefactor() const
{
  double prefac {1.0};
  prefac *= proc.averaging_factor(hel_conf.settings());
  prefac *= proc.coupling_factor();
  prefac *= proc.final_state_symmetry_factor();
  prefac *= hel_conf.sampling_factor(proc.n_active_helicities());
  if (!me2_only) {
    prefac *= proc.ps_generator()->flux_factor();
    prefac *= 3.89379656e8; // conversion from natural units to GeV
  }
  if (hel_conf.settings().parity_symmetric_summing())
    prefac *= 2.0;
  return prefac;
}
