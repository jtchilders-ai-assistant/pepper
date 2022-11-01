#include "generator.h"
#include "floating_point_comparisons.h"
#include "print.h"
#include "rng.h"
#include "settings.h"
#include <iomanip>

//#define BG1_HELICITY_SAMPLING_COMPATIBILITY_MODE 1

Generator::Generator(const Settings& s, const SM_parameters& sm, Process _proc)
    : proc {std::move(_proc)}, perm {proc}, colour_summer {proc.qcd_only_uid(),
                                                           perm.n_qcd(), s},
      evt {proc, s.helicity_settings, perm.n(), s.batch_size},
      rambo {proc, 14000}, cuts {20.0, 2.5, 0.4}, hel_conf {s.helicity_settings,
                                                            perm,
                                                            proc.n_ptcl()},
      bg {proc.n_ptcl(), sm}, me2_only {s.me2_only}
{
  // Only when an external lepton pair is present, we need to do another
  // recursion pass with the Z as a propagator (instead of the photon).
  if (proc.n_lepton_pairs() > 0 && sm.ew.z_enabled)
    active_neutral_gauge_bosons.push_back(Z);

#if HepMC3_FOUND
  if (!s.event_output_disabled) {
    if (s.event_output_path != "") {
      hepmc3_writer = std::make_unique<Hepmc3_writer>(s.event_output_path);
    }
    else {
      hepmc3_writer = std::make_unique<Hepmc3_writer>(std::cout);
    }
  }
#endif
}

void Generator::optimise()
{
  // Make a copy of the main event loop's helicity settings, as we might need to
  // some adjustments next.
  Helicity_settings hel_settings {hel_conf.settings()};

#ifdef BG1_HELICITY_SAMPLING_COMPATIBILITY_MODE
  if (hel_settings.treatment == Helicity_treatment::sampled)
    INFO("Skip optimisation as we are in BG1 Helicity Sampling Compatibility Mode.");
  return;
#endif
  INFO("Run optimisation");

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
  const int n_qcd_perm {perm.n_qcd()};

  // Use custom objects configured for helicity summing and with batches
  // consisting of a single event only, to find all helicities
  // that are zero anyway.
  Event_data _evt {proc, hel_settings, perm.n(), 1};
  Helicity_configurations _hel_conf {hel_settings, perm, proc.n_ptcl()};

  for (int b {0}; b < 1; ++b) {
    // TODO: Accidentally, we found that setting all momenta to zero
    // gives NaN MEs for all helicities that should be enabled.
    // Could this be the most numerically stable way even to find them?
    // You can test this by just commenting out the fill_r line.
    _evt.fill_r();
    rambo.fill_momenta(_evt);
    cuts.fill(_evt);
    const int n_passed = _evt.n_nonzero();
    if (!n_passed) {
      b--;
      continue;
    }
    _hel_conf.precalculate_all_external_states(_evt, proc);
    std::vector<double> me2(_hel_conf.n_helicities(), 0.0);
    double me2_max {0.0};
    for (_hel_conf.reset(_evt); _hel_conf.advance(_evt);) {
      _evt.push_helicity_configurations_to_device();
      colour_summer.reset_me2(_evt);
      for (int qcd_perm_idx {0}, perm_idx {0}; qcd_perm_idx < n_qcd_perm;
           ++qcd_perm_idx) {
        bg.reset_matrix_elements(_evt, _hel_conf, qcd_perm_idx);
        for (int qed_perm_idx {0}; qed_perm_idx < perm.n_qed(qcd_perm_idx);
             ++qed_perm_idx, ++perm_idx) {
          bg.prepare(_evt, _hel_conf, perm, perm_idx);
          for (Ptcl_num boson : active_neutral_gauge_bosons) {
            bg.set_active_neutral_gauge_boson(boson);
            if (boson == PHOTON) {
              bg.reset_internal_currents(_evt);
            } else {
              bg.reset_internal_currents_for_qed_dependants(_evt);
            }
            bg.perform(_evt);
            bg.update_matrix_elements(_evt, _hel_conf, perm, qcd_perm_idx);
          }
        }
      }
      colour_summer.update_me2(_evt, _hel_conf.settings());

      _evt.pull_me2_from_device();
      me2[_evt.hel_conf_idx()[0]] = _evt.me2(0);
      me2_max = std::max(me2_max, std::abs(_evt.me2(0)));
    }
    DEBUG("ME2_max = ", me2_max);

    for (size_t i{0}; i < me2.size(); ++i) {
      if (Msg::verbosity >= Msg::Verbosity::debug) {
        print(MARK_DEBUG, " - ", std::setw(3), i, " (");
        for (int p {0}; p < evt.n_ptcl(); ++p) {
          print(calculate_helicity(i, p));
        }
        print(") = ", std::setw(12), std::left, me2[i], std::right);
      }
      if (almost_zero(me2[i], 1e-18 * me2_max)) {
        // Configure the *proper* helicity configurations object to ignore this
        // helicity configuration since the corresponding colour-summed ME
        // evaluates to zero.
        hel_conf.set_enabled(i, false);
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
      // disabled.  This might be the case when cached_summing is used, because
      // the Helicity_configurations object will have already disabled some of
      // its configs.
    }
  }
  
  if (hel_conf.n_active_helicities() < 1) {
    ERROR("All helicity configurations gave a vanishing amplitude during "
        "optimisation. This indicates that the process is invalid. "
        "Will exit.");
    exit(1);
  }

  VERBOSE("Active helicities: ", hel_conf.n_active_helicities(), " of ",
          hel_conf.n_helicities());
}

MC_result Generator::generate_batches(int n_batches)
{
  INFO("Begin generating ", n_batches, " event batch(es)");
  rng.reset();

  const int n_qcd_perm {perm.n_qcd()};

  const bool should_precalculate_all_external_states {
      hel_conf.settings().treatment == Helicity_treatment::summed};

  // Prepare calculation of running Monte-Carlo sums and results
  MC_result result;
  double sum {0.0};
  double sum2 {0.0};
  double prefac {1.0};
  prefac *= proc.averaging_factor(hel_conf.settings());
  prefac *= proc.coupling_factor();
  prefac *= proc.final_state_symmetry_factor();
  prefac *= hel_conf.sampling_factor();
  if (!me2_only) {
    prefac *= rambo.flux_factor();
    prefac *= 3.89379656e8; // conversion from natural units to GeV
  }
  if (hel_conf.settings().parity_symmetric_summing())
    prefac *= 2.0;

  for (int b {0}, n_zero_batches_since_last_event_output {0}; b < n_batches;
       ++b) {
    evt.fill_r();
    evt.debug_r(0);
    rambo.fill_momenta(evt);
    cuts.fill(evt);
    const int n_passed = evt.n_nonzero();
    if (n_passed != 0) {

      if (!me2_only)
        rambo.update_weights(evt);
      evt.debug_w(0);
      colour_summer.reset_me2(evt);
      evt.debug_p(0);

      if (should_precalculate_all_external_states) {
        hel_conf.precalculate_all_external_states(evt, proc);
      }

      for (hel_conf.reset(evt); hel_conf.advance(evt);) {
        evt.push_helicity_configurations_to_device();
        hel_conf.debug_current(evt);

        if (!should_precalculate_all_external_states) {
          hel_conf.precalculate_external_states(evt, proc);
        }
        evt.debug_c(0);

        for (int qcd_perm_idx {0}, perm_idx {0}; qcd_perm_idx < n_qcd_perm;
             ++qcd_perm_idx) {
          bg.reset_matrix_elements(evt, hel_conf, qcd_perm_idx);
          for (int qed_perm_idx {0}; qed_perm_idx < perm.n_qed(qcd_perm_idx);
               ++qed_perm_idx, ++perm_idx) {
            bg.prepare(evt, hel_conf, perm, perm_idx);
            for (Ptcl_num boson : active_neutral_gauge_bosons) {
              bg.set_active_neutral_gauge_boson(boson);
              if (boson == PHOTON) {
                bg.reset_internal_currents(evt);
              } else {
                bg.reset_internal_currents_for_qed_dependants(evt);
              }
              bg.perform(evt);
              bg.update_matrix_elements(evt, hel_conf, perm, qcd_perm_idx);
            }
          }
        }
        evt.debug_me(0);

        colour_summer.update_me2(evt, hel_conf.settings());
      }

      // Update running Monte-Carlo sums
      sum += evt.xs_sum();
      sum2 += evt.xs2_sum();

    }

    // Update current Monte-Carlo result
    const int n_events {(b + 1) * evt.batch_size()};
    result.mean = prefac * sum / n_events;
    if (n_events < 2)
      result.sigma = result.mean;
    else
      result.sigma = std::sqrt(
          (prefac * prefac * sum2 / n_events - result.mean * result.mean) /
          (n_events - 1));
    result.n_nonzero += n_passed;

#if HepMC3_FOUND && !CUDA_FOUND
    if (hepmc3_writer) {
      if (n_passed != 0) {
        // We only write non-zero events to not waste I/O.

        // TODO: Make this compatible with running on device:
        // - add CUDA-compatible implementation of apply_weight_prefactor
        // - pull event information from device (momenta, weights)
        // - perform the writing on the host asynchronously somehow,
        //   only wait if previous write is not concluded yet
        // TODO: In write(), we use w*me2, which is a bit weird; So do something
        // like w *= me2 above.

        // As we only write non-zero events, we need to take into account the
        // zeros by multiplying with n_passed / n_batch. Since we might have
        // skipped entire batches with zeros only, we have to take them into
        // account here also, by adding n_zero_batches_since_last_event_output *
        // batch_size to calculate n_batch.
        evt.apply_weight_prefactor(
            prefac * n_passed /
            ((1 + n_zero_batches_since_last_event_output) * evt.batch_size()));
        n_zero_batches_since_last_event_output = 0;

        // Now the weights are correct and we can pass the event batch data to
        // the write.
        hepmc3_writer->write(evt, result, b);
      }
      else {
        // All events in this batch have a zero weight, remember this for a
        // correct weight normalisation later.
        n_zero_batches_since_last_event_output++;
        if (b == n_batches - 1) {
          // We do not want to end with an all-zero batch, as this would break
          // the normalisation of our event writeout. So, try again.
          b--;
        }
      }
    }
#else
    (void)n_zero_batches_since_last_event_output;
#endif
  }

  return result;
}
