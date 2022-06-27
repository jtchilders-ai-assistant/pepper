#include "generator.h"
#include "floating_point_comparisons.h"
#include "print.h"
#include "rng.h"
#include "settings.h"
#include <chrono>

Generator::Generator(const Settings& s)
    : proc {s.process}, perm {proc}, colour_summer {proc.qcd_only_uid(),
                                                    perm.n_qcd(), s},
      evt {proc.n_ptcl(), s.helicity_settings, perm.n(), s.batch_size},
      rambo {proc.n_ptcl(), 14000, proc.masses()}, cuts {proc.n_ptcl(), 20.0,
                                                         2.5, 0.4},
      hel_conf {s.helicity_settings, perm, proc.n_ptcl()}, bg {proc.n_ptcl()},
      me2_only {s.me2_only}
{
}

void Generator::optimise()
{
  INFO("Run optimisation");
  // Make a copy of the main event loop's helicity settings, as we might need to
  // some adjustments next.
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

  init_random_seed();
  const int n_perm {perm.n()};
  int n_passed = 0;

  // Use custom objects configured for helicity summing and with batches
  // consisting of a single event only, to find all helicities
  // that are zero anyway.
  Event_data _evt {proc.n_ptcl(), hel_settings, n_perm, 1};
  Helicity_configurations _hel_conf {hel_settings, perm, proc.n_ptcl()};

  for (int b {0}; b < 1; ++b) {
    fill_random_numbers(_evt);
    rambo.fill_momenta(_evt);
    n_passed += cuts.fill(_evt);
    if (!n_passed) {
      b--;
      continue;
    }
    _hel_conf.precalculate_all_external_states(_evt, proc);
    std::vector<double> me2(_hel_conf.n_helicities(), 0.0);
    double me2_max {0.0};
    for (_hel_conf.reset(); _hel_conf.advance();) {
      colour_summer.reset_me2(_evt);
      for (int p {0}; p < n_perm; ++p) {
        bg.reset_matrix_elements(evt, hel_conf, p);
        bg.prepare(_evt, _hel_conf, perm, p);
        bg.perform(_evt);
        bg.update_matrix_elements(_evt, _hel_conf, perm, p);
      }
      colour_summer.update_me2(_evt, _hel_conf.settings());

      me2[_hel_conf.current()] = _evt.me2(0);
      me2_max = std::max(me2_max, std::abs(_evt.me2(0)));
    }

    for (size_t i{0}; i < me2.size(); ++i) {
      if (almost_zero(me2[i], 1e-18 * me2_max)) {
        // Configure the *proper* helicity configurations object to ignore this
        // helicity configuration since the corresponding colour-summed ME
        // evaluates to zero.
        hel_conf.set_enabled(i, false);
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
  hel_conf.debug_enabled_helicities(_evt);
}

MC_result Generator::generate_batches(int n_batches)
{
  INFO("Begin generating ", n_batches, " event batches");
  init_random_seed();

  double sum {0.0};
  double sum2 {0.0};

  const int n_perm {perm.n()};
  int n_nonzero = 0;

  const bool should_precalculate_all_external_states {
      hel_conf.settings().treatment == Helicity_treatment::summed};

  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int b {0}; b < n_batches; ++b) {
    fill_random_numbers(evt);
    rambo.fill_momenta(evt);
    const int n_passed = cuts.fill(evt);
    if (n_passed == 0)
      continue;
    n_nonzero += n_passed;
    if (!me2_only)
      rambo.update_weights(evt);
    colour_summer.reset_me2(evt);
    evt.debug_p(0);

    if (should_precalculate_all_external_states) {
      hel_conf.precalculate_all_external_states(evt, proc);
    }

    for (hel_conf.reset(); hel_conf.advance();) {
      hel_conf.debug_current(evt);

      if (!should_precalculate_all_external_states) {
        hel_conf.precalculate_external_states(evt, proc);
      }

      for (int p {0}; p < n_perm; ++p) {
        bg.reset_matrix_elements(evt, hel_conf, p);
#ifdef DEBUG_BG
        std::cout << "-----------------------------" << std::endl;
        std::cout << "Perm: " << hel_conf.current(evt, 0) << " | " << p << " (sign: " << perm.sign(p) << ")" << std::endl;
#endif
        bg.prepare(evt, hel_conf, perm, p);
        bg.perform(evt);
        bg.update_matrix_elements(evt, hel_conf, perm, p);
      }
      evt.debug_me(0);

      colour_summer.update_me2(evt, hel_conf.settings());
    }
    sum += evt.xs_sum();
    sum2 += evt.xs2_sum();
  }
  const auto t1 = std::chrono::high_resolution_clock::now();
  const auto t_tot =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  VERBOSE("Event loop duration: ", t_tot * 1e-6, " s");

  double prefac {1.0};
  prefac *= proc.averaging_factor(hel_conf.settings());
  prefac *= proc.coupling_factor();
  prefac *= proc.final_state_symmetry_factor();
  if (!me2_only) {
    prefac *= rambo.flux_factor();
    prefac *= 3.89379656e8; // conversion from natural units to GeV
  }
  if (hel_conf.settings().parity_symmetric_summing())
    prefac *= 2.0;

  const int n_events {n_batches * evt.batch_size()};
  MC_result result;
  result.mean = prefac * sum / n_events;
  if (n_events < 2)
    result.sigma = result.mean;
  else
    result.sigma = std::sqrt(
        (prefac * prefac * sum2 / n_events - result.mean * result.mean) /
        (n_events - 1));
  result.n_nonzero = n_nonzero;

  return result;
}
