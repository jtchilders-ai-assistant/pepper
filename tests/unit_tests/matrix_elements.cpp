// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "pepper/config.h"

#include "src/cuts.h"
#include "src/event_data.h"
#include "src/flavour_process.h"
#include "src/generator.h"
#include "src/library_interface.h"
#include "src/monte_carlo.h"
#include "src/recursion.h"
#include "src/system.h"
#include "src/utilities.h"
#include <iomanip>
#include <limits>

#include "phase_space_points.h"

using Pepper::Helicity_treatment;

Settings me_settings()
{
  // Adapt common test settings for matrix element tests
  Settings s {settings};
  s.helicity_settings.treatment = Helicity_treatment::summed;
  if (s.helicity_settings.summing_options == Helicity_summing_option::simple) {
    s.helicity_settings.summing_options |=
        (Helicity_summing_option::cached |
         Helicity_summing_option::parity_symmetric);
  }
  s.batch_size = 1;
  s.mc_targets.n_min_batches = 1;
  s.me2_only = true;
  s.event_output_disabled = true;
  s.phase_space.generator = "Rambo";
  s.phase_space.use_cached_results_if_possible = false;
  s.cuts.ll_m2_min = 0.0;
  s.cuts.ll_m2_max = std::numeric_limits<double>::infinity();
  s.cuts.ll_pT_min = 0.0;
  s.sm_params.active_particles[Z] = true;
  s.sm_params.ew_scheme = Electroweak_scheme::none;
  s.sm_params.alpha_em = 1.0 / 128.802223295;
  // NOTE: All masses that any test case switches on must also be listed here
  // with their default value. `check_points` resets the model by re-applying
  // `me_settings()`, and `sm_properties::configure` only touches the masses it
  // is explicitly given -- an omitted one would leak into subsequent tests.
  s.sm_params.masses[CHARM_QUARK] = 0.0;
  s.sm_params.masses[BOTTOM_QUARK] = 0.0;
  s.sm_params.masses[TOP_QUARK] = 173.21;
  s.sm_params.masses[Z] = 91.1876;
  s.sm_params.masses[W] = 80.379;
  s.sm_params.decay_widths[TOP_QUARK] = 0.0;
  s.sm_params.decay_widths[Z] = 2.4952;
  s.sm_params.decay_widths[W] = 2.085;
  s.fixed_alpha_s = 0.118;
  return s;
}

// Common settings for the di-boson / neutral-current gamma/Z cross-checks: the
// Sherpa "alphamZsW" (alpha(mZ)-mZ-sin(theta_W)) scheme with a complex Z mass,
// matched to the references generated with Sherpa (Comix). The neutral-boson
// content (Z-only / photon-only / full gamma/Z) is selected by the caller via
// active_particles[Z] / active_particles[PHOTON].
Settings zz_settings()
{
  Settings s {me_settings()};
  s.sm_params.ew_scheme = Electroweak_scheme::alpha_mz_sinthetaw;
  s.sm_params.alpha_em = 1.0 / 128.802076289;
  s.sm_params.sin2_theta_w = 0.23113;
  s.sm_params.masses[Z] = 91.1876;
  s.sm_params.decay_widths[Z] = 2.4952;
  s.scale2.kind = Pepper::Scale_setter_kind::m_Z2;
  s.helicity_settings.summing_options = Helicity_summing_option::simple;
  return s;
}

DOCTEST_TEST_CASE("gggg event")
{
  // Setup a generator for a single g g -> g g event.
  Settings s {me_settings()};
  s.process_specs = {"g g -> g g"};
  Generator gen {s};
  gen.process_group().set_fixed_momenta(phase_space_points_n4[0]);
  MC_result mc_result = gen.generate_batches();

  Event_handle evt {gen.event_data()};
  evt.debug_p(0);
  evt.pull_momenta_from_device();
  DOCTEST_CHECK(evt.h.e(0, 0) == doctest::Approx(-7000));
  DOCTEST_CHECK(evt.h.e(0, 1) == doctest::Approx(-7000));
  DOCTEST_CHECK(evt.h.e(0, 2) == doctest::Approx(6999.9999999999627));
  DOCTEST_CHECK(evt.h.e(0, 3) == doctest::Approx(6999.9999999999809));
  DOCTEST_CHECK(evt.h.px(0, 0) == doctest::Approx(0));
  DOCTEST_CHECK(evt.h.px(0, 1) == doctest::Approx(0));
  DOCTEST_CHECK(evt.h.px(0, 2) == doctest::Approx(5889.1628963490375));
  DOCTEST_CHECK(evt.h.px(0, 3) == doctest::Approx(-5889.1628963490011));
  DOCTEST_CHECK(evt.h.py(0, 0) == doctest::Approx(0));
  DOCTEST_CHECK(evt.h.py(0, 1) == doctest::Approx(0));
  DOCTEST_CHECK(evt.h.py(0, 2) == doctest::Approx(1312.2138663035253));
  DOCTEST_CHECK(evt.h.py(0, 3) == doctest::Approx(-1312.2138663035221));
  DOCTEST_CHECK(evt.h.pz(0, 0) == doctest::Approx(-7000));
  DOCTEST_CHECK(evt.h.pz(0, 1) == doctest::Approx(7000));
  DOCTEST_CHECK(evt.h.pz(0, 2) == doctest::Approx(3549.0639821432928));
  DOCTEST_CHECK(evt.h.pz(0, 3) == doctest::Approx(-3549.063982143311));

  DOCTEST_CHECK(mc_result.n_nonzero == 1);

  evt.pull_currents_from_device();

  // Polarisation vectors for gluon 0
  DOCTEST_CHECK(evt.h.c0(0, 0, Helicity::plus).real() == doctest::Approx(-0.49999999999999994));
  DOCTEST_CHECK(evt.h.c0(0, 0, Helicity::plus).imag() == doctest::Approx(0.49999999999999994));
  DOCTEST_CHECK(evt.h.c1(0, 0, Helicity::plus).real() == doctest::Approx(-0.70710678118654746));
  DOCTEST_CHECK(evt.h.c1(0, 0, Helicity::plus).imag() == doctest::Approx(0));
  DOCTEST_CHECK(evt.h.c2(0, 0, Helicity::plus).real() == doctest::Approx(0));
  DOCTEST_CHECK(evt.h.c2(0, 0, Helicity::plus).imag() == doctest::Approx(0.70710678118654746));
  DOCTEST_CHECK(evt.h.c3(0, 0, Helicity::plus).real() == doctest::Approx(-0.49999999999999994));
  DOCTEST_CHECK(evt.h.c3(0, 0, Helicity::plus).imag() == doctest::Approx(0.49999999999999994));
  DOCTEST_CHECK(evt.h.c0(0, 0, Helicity::minus).real() == doctest::Approx(-0.49999999999999994));
  DOCTEST_CHECK(evt.h.c0(0, 0, Helicity::minus).imag() == doctest::Approx(-0.49999999999999994));
  DOCTEST_CHECK(evt.h.c1(0, 0, Helicity::minus).real() == doctest::Approx(-0.70710678118654746));
  DOCTEST_CHECK(evt.h.c1(0, 0, Helicity::minus).imag() == doctest::Approx(0));
  DOCTEST_CHECK(evt.h.c2(0, 0, Helicity::minus).real() == doctest::Approx(0));
  DOCTEST_CHECK(evt.h.c2(0, 0, Helicity::minus).imag() == doctest::Approx(-0.70710678118654746));
  DOCTEST_CHECK(evt.h.c3(0, 0, Helicity::minus).real() == doctest::Approx(-0.49999999999999994));
  DOCTEST_CHECK(evt.h.c3(0, 0, Helicity::minus).imag() == doctest::Approx(-0.49999999999999994));
  // Polarisation vectors for gluon 1
  DOCTEST_CHECK(evt.h.c0(0, 1, Helicity::plus).real() == doctest::Approx(0.5));
  DOCTEST_CHECK(evt.h.c0(0, 1, Helicity::plus).imag() == doctest::Approx(0.5));
  DOCTEST_CHECK(evt.h.c1(0, 1, Helicity::plus).real() == doctest::Approx(0.70710678118654746));
  DOCTEST_CHECK(evt.h.c1(0, 1, Helicity::plus).imag() == doctest::Approx(-8.6595605623549316e-17));
  DOCTEST_CHECK(evt.h.c2(0, 1, Helicity::plus).real() == doctest::Approx(8.6595605623549316e-17));
  DOCTEST_CHECK(evt.h.c2(0, 1, Helicity::plus).imag() == doctest::Approx(0.70710678118654746));
  DOCTEST_CHECK(evt.h.c3(0, 1, Helicity::plus).real() == doctest::Approx(-0.5));
  DOCTEST_CHECK(evt.h.c3(0, 1, Helicity::plus).imag() == doctest::Approx(-0.5));
  DOCTEST_CHECK(evt.h.c0(0, 1, Helicity::minus).real() == doctest::Approx(0.5));
  DOCTEST_CHECK(evt.h.c0(0, 1, Helicity::minus).imag() == doctest::Approx(-0.5));
  DOCTEST_CHECK(evt.h.c1(0, 1, Helicity::minus).real() == doctest::Approx(0.70710678118654746));
  DOCTEST_CHECK(evt.h.c1(0, 1, Helicity::minus).imag() == doctest::Approx(-8.6595605623549316e-17));
  DOCTEST_CHECK(evt.h.c2(0, 1, Helicity::minus).real() == doctest::Approx(-8.6595605623549316e-17));
  DOCTEST_CHECK(evt.h.c2(0, 1, Helicity::minus).imag() == doctest::Approx(-0.70710678118654746));
  DOCTEST_CHECK(evt.h.c3(0, 1, Helicity::minus).real() == doctest::Approx(-0.5));
  DOCTEST_CHECK(evt.h.c3(0, 1, Helicity::minus).imag() == doctest::Approx(0.5));
  // Polarisation vectors for gluon 2
  DOCTEST_CHECK(evt.h.c0(0, 2, Helicity::plus).real() == doctest::Approx(-0.78091005029771887));
  DOCTEST_CHECK(evt.h.c0(0, 2, Helicity::plus).imag() == doctest::Approx(1.5997550805232579));
  DOCTEST_CHECK(evt.h.c1(0, 2, Helicity::plus).real() == doctest::Approx(-1.0319847861739633));
  DOCTEST_CHECK(evt.h.c1(0, 2, Helicity::plus).imag() == doctest::Approx(1.2718884075400851));
  DOCTEST_CHECK(evt.h.c2(0, 2, Helicity::plus).real() == doctest::Approx(-0.072388797950526593));
  DOCTEST_CHECK(evt.h.c2(0, 2, Helicity::plus).imag() == doctest::Approx(0.99050692381116945));
  DOCTEST_CHECK(evt.h.c3(0, 2, Helicity::plus).real() == doctest::Approx(0.19896675524504848));
  DOCTEST_CHECK(evt.h.c3(0, 2, Helicity::plus).imag() == doctest::Approx(0.67853683047219837));
  DOCTEST_CHECK(evt.h.c0(0, 2, Helicity::minus).real() == doctest::Approx(-0.78091005029771887));
  DOCTEST_CHECK(evt.h.c0(0, 2, Helicity::minus).imag() == doctest::Approx(-1.5997550805232579));
  DOCTEST_CHECK(evt.h.c1(0, 2, Helicity::minus).real() == doctest::Approx(-1.0319847861739633));
  DOCTEST_CHECK(evt.h.c1(0, 2, Helicity::minus).imag() == doctest::Approx(-1.2718884075400851));
  DOCTEST_CHECK(evt.h.c2(0, 2, Helicity::minus).real() == doctest::Approx(-0.072388797950526593));
  DOCTEST_CHECK(evt.h.c2(0, 2, Helicity::minus).imag() == doctest::Approx(-0.99050692381116945));
  DOCTEST_CHECK(evt.h.c3(0, 2, Helicity::minus).real() == doctest::Approx(0.19896675524504848));
  DOCTEST_CHECK(evt.h.c3(0, 2, Helicity::minus).imag() == doctest::Approx(-0.67853683047219837));
  // Polarisation vectors for gluon 3
  DOCTEST_CHECK(evt.h.c0(0, 3, Helicity::plus).real() == doctest::Approx(0.21871404835925767));
  DOCTEST_CHECK(evt.h.c0(0, 3, Helicity::plus).imag() == doctest::Approx(0.1762171610893431));
  DOCTEST_CHECK(evt.h.c1(0, 3, Helicity::plus).real() == doctest::Approx(0.12410016900951064));
  DOCTEST_CHECK(evt.h.c1(0, 3, Helicity::plus).imag() == doctest::Approx(-0.3744612292902067));
  DOCTEST_CHECK(evt.h.c2(0, 3, Helicity::plus).real() == doctest::Approx(0.18520820446167652));
  DOCTEST_CHECK(evt.h.c2(0, 3, Helicity::plus).imag() == doctest::Approx(0.62366992842564017));
  DOCTEST_CHECK(evt.h.c3(0, 3, Helicity::plus).real() == doctest::Approx(-0.70578531013445467));
  DOCTEST_CHECK(evt.h.c3(0, 3, Helicity::plus).imag() == doctest::Approx(0.043209906253214421));
  DOCTEST_CHECK(evt.h.c0(0, 3, Helicity::minus).real() == doctest::Approx(0.21871404835925767));
  DOCTEST_CHECK(evt.h.c0(0, 3, Helicity::minus).imag() == doctest::Approx(-0.1762171610893431));
  DOCTEST_CHECK(evt.h.c1(0, 3, Helicity::minus).real() == doctest::Approx(0.12410016900951064));
  DOCTEST_CHECK(evt.h.c1(0, 3, Helicity::minus).imag() == doctest::Approx(0.3744612292902067));
  DOCTEST_CHECK(evt.h.c2(0, 3, Helicity::minus).real() == doctest::Approx(0.18520820446167652));
  DOCTEST_CHECK(evt.h.c2(0, 3, Helicity::minus).imag() == doctest::Approx(-0.62366992842564017));
  DOCTEST_CHECK(evt.h.c3(0, 3, Helicity::minus).real() == doctest::Approx(-0.70578531013445467));
  DOCTEST_CHECK(evt.h.c3(0, 3, Helicity::minus).imag() == doctest::Approx(-0.043209906253214421));

  gen.helicity_configurations().reset(evt);
  gen.helicity_configurations().advance(evt,
                                        gen.process_group().helicity_mask());
  evt.push_helicity_configurations_to_device();
  int n_ptcl {gen.process_group().n_ptcl()};
  for (int p {0}; p < gen.process_group().permutations().n(); ++p) {
    const int finally_contracted_index {
        gen.process_group().permutations().get(p, 0)};
    gen.bg_recursion().prepare(evt, gen.helicity_configurations(),
                               gen.process_group().permutations(), p);
    evt.pull_momenta_from_device();
    // Check momentum conservation after summing internal momenta.
    DOCTEST_CHECK(evt.h.internal_e(0, n_ptcl * (n_ptcl - 1) / 2 - 1) ==
                  doctest::Approx(-evt.h.e(0, finally_contracted_index)));
  }
}

DOCTEST_TEST_CASE("Helicity configurations vanishing up to rounding are disabled")
{
  // Tree amplitudes with fewer than two bosons of one helicity vanish, which
  // does not apply with a lepton pair attached to the quark line. Cached and
  // parity-symmetric summing (pc) also disables the partner configurations;
  // parity-symmetric summing is ignored for processes with leptons.
  struct Expected {
    std::string proc;
    int n_active_simple;
    int n_active_pc;
  };
  const std::vector<Expected> expected {{"u ub -> g g g", 12, 6},
                                        {"g g -> g g g g", 50, 15},
                                        {"d db -> e+ e- g", 8, 8},
                                        {"d db -> e+ e- g g", 16, 16}};
  for (const Expected& e : expected) {
    const std::string& proc {e.proc};
    for (const bool pc : {false, true}) {
      Settings s {me_settings()};
      s.helicity_settings.summing_options =
          pc ? Helicity_summing_option::cached |
                   Helicity_summing_option::parity_symmetric
             : Helicity_summing_option::simple;
      s.phase_space.write_cached_results = false;
      s.process_specs = {proc};
      sm_properties::getInstance().configure(s);
      Generator gen {s};
      gen.find_active_helicity_configurations();
      const int n_active {pc ? e.n_active_pc : e.n_active_simple};
      DOCTEST_CHECK_MESSAGE(gen.process_group().n_active_helicities(0) ==
                                n_active,
                            proc, (pc ? " (pc)" : ""));
    }
  }
  sm_properties::getInstance().configure(me_settings());
}

constexpr int proc_column_width {31};
constexpr int column_spacing {2};
constexpr int value_column_width {19};
constexpr int table_width {proc_column_width + 2 * value_column_width +
                           2 * column_spacing - 1};

void print_header(const std::string description,
                  const std::string& reference = "Comix")
{
  std::cerr << '\n';
  std::cerr << description << ":\n";
  std::cerr << std::string(table_width, '=') << '\n';
  std::cerr << std::setw(proc_column_width + column_spacing) << std::left << "Process";
  std::cerr << std::setw(value_column_width + column_spacing) << std::left << "Result";
  std::cerr << std::setw(value_column_width) << std::left << reference;
  std::cerr << '\n';
  std::cerr << std::string(table_width, '-') << '\n';
}

void print_footer()
{
  std::cerr << std::string(table_width, '=') << '\n';
}

void check_points(
    const std::vector<std::vector<Vec4>>& phase_space_points,
    const std::map<std::string, std::vector<double>>& comparison_data,
    const Settings& _s = me_settings())
{
  // The number of phase-space points checked per process can be capped via
  // the PEPPER_TEST_MAX_POINTS environment variable (default: no cap). The
  // ctest entries set it to 1 to keep test runs fast, cf.
  // tests/unit_tests/CMakeLists.txt; run the test binary directly to check
  // all reference points. Likewise, PEPPER_TEST_MAX_PARTICLES skips processes
  // with more external particles than given. The ctest entries of CUDA builds
  // set it, because evaluating single events is very slow on a GPU.
  const int max_points {
      std::stoi(get_environment_variable("PEPPER_TEST_MAX_POINTS", "-1"))};
  const int max_particles {
      std::stoi(get_environment_variable("PEPPER_TEST_MAX_PARTICLES", "-1"))};
  if (max_particles >= 0 && !phase_space_points.empty() &&
      phase_space_points[0].size() > static_cast<size_t>(max_particles))
    return;
  sm_properties::getInstance().configure(_s);
  std::cerr << std::scientific;
  for (const auto& proc_results_pair : comparison_data) {
    Settings s {_s};
    s.process_specs = split(proc_results_pair.first, ',');
    Generator gen {s};
    DOCTEST_REQUIRE_EQ(gen.process_group().n_procs(), 1);
    DOCTEST_REQUIRE_EQ(gen.process_group()[0].n_channels(), 1);
    for (size_t i {0}; i < phase_space_points.size(); i++) {
      if (proc_results_pair.second.size() <= i)
        break;
      if (max_points >= 0 && i >= static_cast<size_t>(max_points))
        break;
      gen.process_group().set_fixed_momenta(phase_space_points[i]);
      const MC_result result = gen.generate_batches();
      const auto reference = proc_results_pair.second[i];
      const auto old_precision = std::cerr.precision(12);
      std::cerr << std::setw(proc_column_width + column_spacing) << std::left
                << proc_results_pair.first;
      if (proc_results_pair.first.size() + 1 >
          proc_column_width + column_spacing) {
        std::cerr << '\n';
        std::cerr << std::string(proc_column_width + column_spacing, ' ');
      }
      std::cerr << std::setw(value_column_width + column_spacing) << std::left
                << result.mean();
      std::cerr << std::setw(value_column_width) << std::left
                << reference;
      std::cerr << '\n';
      std::cerr.precision(old_precision);
      DOCTEST_CHECK_MESSAGE(result.mean() / reference ==
                                doctest::Approx(1.0).epsilon(1e-6),
                            proc_results_pair.first);
    }
  }
  // Reset
  sm_properties::getInstance().configure(me_settings());
}

DOCTEST_TEST_CASE("Single massless QCD-only events")
{
  // Comparison results have been generated using Comix (and occasionally
  // cross-checked using Amegic) and the PS_POINT mechanism.

  print_header("Massless 2->n QCD processes");

  const std::map<std::string, std::vector<double>> me2_results_comix_n4 {
    {"d u  -> d u", {25.21538433095478, 1.683950232971565}},
    {"d d* -> u u*", {0.6142237962480158, 0.641859476396982}},
    {"d u  -> d u", {25.21538433095478, 1.683950232971565}},
    {"d u* -> d u*", {25.21538433095478, 1.683950232971565}},
    {"d d  -> d d", {11.76675747320042, 15.1823994058852}},
    {"d d* -> d d*", {27.33023553875784, 2.366232540493232}},
    {"d d* -> g g", {2.566638395746051, 3.061797517938494}},
    {"g g  -> d d*", {0.7218670488035805, 0.861130551920203}},
    {"g d  -> g d", {58.76789594200876, 8.446025714235159}},
    {"g g  -> g g", {77.42359737943518, 95.51685246612145}},
  };
  check_points(phase_space_points_n4, me2_results_comix_n4);

  const std::map<std::string, std::vector<double>> me2_results_comix_n5 {
    {"d d* -> u u* g", {1.482336902143919e-06}},
    {"d d* -> g u u*", {3.37236387507458e-06}},
    {"d u  -> d u g", {1.069967706457995e-05}},
    {"d u* -> d u* g", {1.107036280810463e-05}},
    {"d u* -> g d u*", {0.0009124737590002958}},
    {"d d  -> d d g", {9.114764354629857e-06}},
    {"d d* -> d d* g", {1.271175550851087e-05}},
    {"g g  -> g g g", {0.001206071978388147}},
  };
  check_points(phase_space_points_n5, me2_results_comix_n5);

  const std::map<std::string, std::vector<double>> me2_results_comix_n6 {
    {"d db -> u s ub sb", {5.605353133882878e-14, 3.033016090455427e-14}},
    {"d db -> g g g g  ", {1.909258441208058e-09, 5.678141223426621e-12}},
    {"g g  -> g g d db ", {1.145591984665393e-08, 1.387720814337025e-11}},
    {"g g  -> g g g g  ", {1.637133191619040e-07, 3.940001193389541e-10}},
    {"d db -> g g u ub ", {1.714227109183813e-10, 5.162480512195427e-13}},
    {"g g  -> d u db ub", {5.517606512373071e-13, 2.376667556021803e-13}},
    {"d db -> g g d db ", {2.240776441157545e-10, 7.487113204069206e-12}},
    {"d db -> d d db db", {3.005449460557305e-11, 2.988918661465124e-13}},
  };
  check_points(phase_space_points_n6, me2_results_comix_n6);

  const std::map<std::string, std::vector<double>> me2_results_comix_n7 {
    {
      {"d db -> g d d db db ", {8.826991060489503e-16}},
      {"d db -> g u s ub sb ", {1.269698057659277e-18}},
      {"d u  -> g d u s sb  ", {1.669392547313705e-16}},
      {"d db -> g g g d db  ", {3.923400363434566e-16}},
      {"d db -> g d u db ub ", {4.843129116786127e-17}},
      {"d d  -> g d d u ub  ", {8.146777935138137e-17}},
      {"d d  -> g d d d db  ", {3.809873297737136e-17}},
    },
  };
  check_points(phase_space_points_n7, me2_results_comix_n7);

  const std::map<std::string, std::vector<double>> me2_results_comix_n8 {
    {
      {"d db -> u ub s sb c cb", {2.869820227622901e-23}},
      {"d db -> u ub s sb s sb", {7.322896585838071e-24}},
      {"d db -> u ub u ub u ub", {1.001434438501387e-24}},
    },
  };
  check_points(phase_space_points_n8, me2_results_comix_n8);

  print_footer();
}

DOCTEST_TEST_CASE("Single events evaluated in a batch of several events")
{
  // All events of the batch get the same phase-space point. In SIMD builds,
  // this covers full SIMD groups and a last group that extends beyond the
  // batch, which a batch of one event does not.
  print_header("2->3 processes in a batch of 17 events");

  Settings s {me_settings()};
  s.batch_size = 17;
  const std::map<std::string, std::vector<double>> me2_results_comix_n5 {
      {"d d* -> u u* g", {1.482336902143919e-06}},
      {"g g  -> g g g", {0.001206071978388147}},
      {"d db -> e- e+ g", {1.2422066506657e-09, 7.552658036421009e-09}},
  };
  check_points(phase_space_points_n5, me2_results_comix_n5, s);
}

DOCTEST_TEST_CASE("Single massive QCD-only events")
{
  // Masses are assumed to be m_top = 173.21 and m_bottom = 4.8., while the top
  // width is set to zero (since it appears as an external state). These tests
  // will only check out with these settings in place. Currently, those are
  // default values.

  print_header("QCD 2->n processes incl. massive quarks");

  const std::vector<std::vector<Vec4>> phase_space_points_tt_2 {
    {
      {-7000,0,0,-6997.8566930096531},
      {-7000,0,0,6997.8566930096531},
      {6999.9999999999982,-5946.7679808440444,-1979.1104767826828,-3117.5426705495238},
      {6999.9999999999982,5946.7679808440444,1979.1104767826828,3117.5426705495238},
    },
  };
  const std::map<std::string, std::vector<double>> me2_results_comix_tt_2 {
    {
      {"tb t -> g g", {2.140303363362909}},
      {"tb t -> db d", {0.5857768198514959}},
    },
  };
  check_points(phase_space_points_tt_2, me2_results_comix_tt_2);

  const std::vector<std::vector<Vec4>> phase_space_points_tt_bb {
    {
      {-7000,0,0,-6997.8566930096531},
      {-7000,0,0,6997.8566930096531},
      {6999.9999999999982,-5946.7665827465917,-1979.110011489716,-3117.5419376087934},
      {6999.9999999999927,5946.7665827465935,1979.1100114897235,3117.5419376087984},
    },
  };
  const std::map<std::string, std::vector<double>> me2_results_comix_tt_bb {
    {
      {"tb t -> bb b", {0.5857770040597408}},
    },
  };
  check_points(phase_space_points_tt_bb, me2_results_comix_tt_bb);

  const std::vector<std::vector<Vec4>> phase_space_points_tt_tt {
    {
      {-7000,0,0,-6997.8566930096531},
      {-7000,0,0,6997.8566930096531},
      {6999.9999999999982,-5944.9471595035711,-1978.5044994513175,-3116.5881204068819},
      {6999.9999999999918,5944.9471595035729,1978.504499451325,3116.5881204068869},
    },
  };
  const std::map<std::string, std::vector<double>> me2_results_comix_tt_tt {
    {
      {"tb t -> tb t", {2.671291864979422}},
    },
  };
  check_points(phase_space_points_tt_tt, me2_results_comix_tt_tt);

  const std::map<std::string, std::vector<double>> me2_results_comix_gg_ttg {
    {
      {"g g -> t tb g", {1.204975574833071e-05}},
    },
  };
  check_points(phase_space_points_gg_ttg, me2_results_comix_gg_ttg);

  const std::vector<std::vector<Vec4>> phase_space_points_gg_ttgg {
    {
      {-7000,0,0,-7000},
      {-7000,0,0,7000},
      {1435.30896517,-624.479281086,709.260451544,1066.34204679},
      {5914.12268785,3794.83815154,2466.07673684,3803.22421039},
      {6065.41037545,-2757.84546319,-2995.89251788,-4495.34419651},
      {585.157971524,-412.513407263,-179.444670501,-374.22206067},
    },
  };
  const std::map<std::string, std::vector<double>> me2_results_comix_gg_ttgg {
    {
      {"g g -> t tb g g", {9.149430257526555e-09}},
    },
  };
  check_points(phase_space_points_gg_ttgg, me2_results_comix_gg_ttgg);

  print_footer();
}

DOCTEST_TEST_CASE(
    "Single massless lepton-antilepton pair production events (photon only)")
{
  print_header(
      "2->n processes including a single lepton-antilepton pair "
      "attached via a photon only");

  Settings _s {me_settings()};
  _s.sm_params.active_particles[Z] = false;
  _s.sm_params.ew_scheme = Electroweak_scheme::none;
  _s.sm_params.alpha_em = 1.0 / 128.802;

  const std::map<std::string, std::vector<double>> me2_results_comix_n4 {
      {"d db -> e- e+", {0.00044316572029024, 0.0004631050098032084}},
      {"e e+ -> d db", {0.00398849148261224, 0.004167945088228875}},
  };
  check_points(phase_space_points_n4, me2_results_comix_n4, _s);

  const std::map<std::string, std::vector<double>> me2_results_comix_n5 {
      {"d db -> e- e+ g", {1.385633557945832e-09, 1.758974070410129e-09}},
  };
  check_points(phase_space_points_n5, me2_results_comix_n5, _s);

  const std::map<std::string, std::vector<double>> me2_results_comix_n6 {
      {"d db -> e- e+ g g", {3.160124867059688e-13, 1.343997796598399e-15}},
      {"d db -> e- e+ u ub", {4.655824180348359e-15, 7.13058981175279e-17}},
      {"d db -> e- e+ d db", {5.97226572378023e-15, 1.2303830742716e-16}},
  };
  check_points(phase_space_points_n6, me2_results_comix_n6, _s);

  const std::map<std::string, std::vector<double>> me2_results_comix_n7 {
    {
      {"d db -> e- e+ g u ub", {2.28043659946208e-21}},
      {"d db -> e- e+ g d db", {3.765975286132314e-20}},
      {"d db -> e- e+ g g g", {3.994469992907988e-19}},
    },
  };
  check_points(phase_space_points_n7, me2_results_comix_n7, _s);

  const std::map<std::string, std::vector<double>> me2_results_comix_n8 {
    {
      {"d db -> e- e+ u s ub sb", {7.102099881648358e-28}},
      {"d db -> e- e+ u u ub ub", {7.538420089127528e-28}},
      {"d db -> e- e+ d d db db", {1.271164730083819e-26}},
      {"d db -> e- e+ g g d db" , {1.936633551260159e-22}},
      {"d db -> e- e+ g g g g"  , {6.231202380064498e-24}}
    },
  };
  check_points(phase_space_points_n8, me2_results_comix_n8, _s);

  print_footer();
}

DOCTEST_TEST_CASE("Single massless lepton-antilepton pair production events")
{
  print_header("2->n processes including a single lepton-antilepton pair "
               "attached via photon/Z");

  const std::vector<std::vector<Vec4>> _phase_space_points_n4 {
      phase_space_points_n4[1]};
  const std::map<std::string, std::vector<double>> me2_results_comix_n4 {
      {"d db -> e- e+", {0.0003553793251265258}},
  };
  check_points(_phase_space_points_n4, me2_results_comix_n4);

  const std::map<std::string, std::vector<double>> me2_results_comix_n5 {
      {"d db -> e- e+ g", {1.2422066506657e-09, 7.552658036421009e-09}},
  };
  check_points(phase_space_points_n5, me2_results_comix_n5);

  const std::map<std::string, std::vector<double>> me2_results_comix_n6 {
      {"d db -> e- e+ g g", {2.811998397334688e-13}},
      {"d db -> e- e+ u ub", {4.644638099947462e-15}},
      {"d db -> e- e+ d db", {5.776378078932654e-15}},
  };
  check_points(phase_space_points_n6, me2_results_comix_n6);

  const std::map<std::string, std::vector<double>> me2_results_comix_n7 {
    {
      {"d db -> e- e+ g u ub", {8.438424827341317e-21}},
      {"d db -> e- e+ g d db", {4.170426167969088e-20}},
      {"d db -> e- e+ g g g",  {6.940369407927204e-19}},
    },
  };
  check_points(phase_space_points_n7, me2_results_comix_n7);

  const std::map<std::string, std::vector<double>> me2_results_comix_n8 {
    {
      {"d db -> e- e+ u s ub sb", {4.399791863945391e-27}},
      {"d db -> e- e+ u u ub ub", {2.319921617500323e-27}},
      {"d db -> e- e+ d d db db", {2.120049052611023e-26}},
      {"d db -> e- e+ g g d db" , {4.638793588146787e-22}},
      {"d db -> e- e+ g g g g"  , {1.66750455342723e-23}}
    },
  };
  check_points(phase_space_points_n8, me2_results_comix_n8);

  print_footer();
}

#if LHAPDF_FOUND
DOCTEST_TEST_CASE("Single massless QCD-only events (H_T scale)")
{
  print_header("2->n QCD processes (H_T scale)");

  const std::map<std::string, std::vector<double>> me2_results_comix_n4 {
      {"d db -> u ub", {0.669624114668463832}},
  };
  Settings s {me_settings()};
  s.scale2.kind = Pepper::Scale_setter_kind::H_Tp2;
  s.fixed_alpha_s = -1.0;
  check_points(phase_space_points_n4_ht_scale, me2_results_comix_n4, s);

  print_footer();
}
#endif

#if LHAPDF_FOUND
DOCTEST_TEST_CASE(
    "Single massless neutrino-antineutrino pair production events (H_T scale)")
{
  print_header(
      "2->n processes including a single neutrino-antineutrino pair (H_T scale)");

  Settings s {me_settings()};
  s.scale2.kind = Pepper::Scale_setter_kind::m_Z2;
  s.sm_params.alpha_em = 1.0 / 128.802027533910376;
  s.sm_params.masses[Z] = 91.199997;
  s.sm_params.masses[W] = 80.385;
  s.sm_params.decay_widths[Z] = 2.4952;
  s.sm_params.decay_widths[W] = 2.085;
  s.fixed_alpha_s = -1;

  const std::map<std::string, std::vector<double>> me2_results_comix_n4 {
      {"d db -> nue nueb", {3.581604093221998}},
  };
  check_points(phase_space_points_n4_ht_scale, me2_results_comix_n4, s);

  const std::map<std::string, std::vector<double>> me2_results_comix_n5 {
      {"d db -> nue nueb g", {0.0496385072844143516, 0.00569878495915823562}},
  };
  check_points(phase_space_points_n5_z_ht_scale, me2_results_comix_n5, s);

  const std::map<std::string, std::vector<double>> me2_results_comix_n8 {
      {"d db -> nue nueb d d db db", {1.91555463791407042e-14}},
  };
  check_points(phase_space_points_n8_z_ht_scale, me2_results_comix_n8, s);

  print_footer();
}
#endif

#if LHAPDF_FOUND
DOCTEST_TEST_CASE(
    "Single massless lepton-antineutrino pair production events (H_T scale)" *
    doctest::test_suite("medium"))
{
  print_header(
      "2->n processes including a single lepton-antineutrino pair (H_T scale)");

  Settings s {me_settings()};
  s.scale2 = {Pepper::Scale_setter_kind::H_Tp2, 2.0};
  s.sm_params.alpha_em = 1.0 / 128.802027533910376;
  s.sm_params.masses[Z] = 91.199997;
  s.sm_params.masses[W] = 80.385;
  s.sm_params.decay_widths[Z] = 2.4952;
  s.sm_params.decay_widths[W] = 2.085;
  s.fixed_alpha_s = -1;

  const std::map<std::string, std::vector<double>> me2_results_comix_n4 {
      {"d ub -> e- nueb", {18.38421365620512}},
      {"u db -> e+ nue", {0.1608957951721152}},
  };
  check_points(phase_space_points_n4_w_ht_scale, me2_results_comix_n4, s);

  const std::map<std::string, std::vector<double>> me2_results_comix_n5 {
      {"d ub -> e- nueb g", {1.149325699291427e-05, 1.717780036476193e-05}},
      {"u db -> e+ nue g", {4.475570468361449e-06, 9.784384942006194e-07}},
  };
  check_points(phase_space_points_n5_w_ht_scale, me2_results_comix_n5, s);

  const std::map<std::string, std::vector<double>> me2_results_comix_n6 {
      {"d ub -> e- nueb s sb", {1.297603336700104e-09, 1.207920149662294e-09}},
      {"u db -> e+ nue s sb", {1.276828332278472e-09, 1.187814055522799e-09}},
      {"d ub -> e- nueb g g ", {3.103209558993107e-09, 6.093305465004167e-09}},
      {"u db -> e+ nue  g g ", {3.070940064232264e-09, 4.718588006668044e-09}},
      {"d ub -> e- nueb d db", {1.176123174832229e-08, 2.070809623611393e-09}},
      {"u db -> e+ nue  u ub", {1.048529872331289e-08, 1.94746173052797e-09}},
      {"d ub -> e- nueb u ub", {4.009458657405599e-09, 4.347862285338987e-09}},
      {"u db -> e+ nue  d db", {3.910670481601706e-09, 5.095264999046716e-09}},
  };
  check_points(phase_space_points_n6_w_ht_scale, me2_results_comix_n6, s);

  // We use a higher center-of-mass energy for the higher-multiplicity processes,
  // to have enough energy to satisfy the standard phase-space cuts.
  s.e_cms = 1000;

  const std::map<std::string, std::vector<double>> me2_results_comix_n7 {
      {"u db -> e+ nue  g s sb ", {5.11354835352526389e-11, 1.259412697789013e-10}},
      {"d ub -> e- nueb g s sb ", {2.45201449785044e-11, 1.015775728959267e-10}},
      {"d ub -> e- nueb g g g  ", {5.432775753895411e-10, 8.048834515847526e-10}},
      {"u db -> e+ nue  g g g  ", {1.216478522681331e-09, 1.118140817529554e-09}},
      {"d ub -> e- nueb g u ub ", {5.891704513940007e-11, 4.076848271876483e-10}},
      {"d ub -> e- nueb g d db ", {6.602211929779556e-11, 2.746073684567182e-10}},
      {"u db -> e+ nue  g u ub ", {1.818346918752246e-10, 3.721144540947613e-10}},
      {"u db -> e+ nue  g d db ", {6.15910735813613e-11, 4.165180441737011e-10}},
  };
  check_points(phase_space_points_n7_w_ht_scale, me2_results_comix_n7, s);

  const std::map<std::string, std::vector<double>> me2_results_comix_n8 {
      // Repeat previous 2->5 processes, adding an additional gluon in the final state
      {"u db -> e+ nue  g g s sb ", {1.053873154298855e-13, 5.980586089337448e-13}},
      {"d ub -> e- nueb g g s sb ", {1.041590311569038e-13, 1.164256109456959e-12}},
      {"d ub -> e- nueb g g g g  ", {3.913068932563893e-13, 1.416928731235581e-12}},
      {"u db -> e+ nue  g g g g  ", {4.456618462001014e-13, 5.187582053098492e-13}},
      {"d ub -> e- nueb g g u ub ", {2.288277963353991e-13, 1.805977908011681e-12}},
      {"d ub -> e- nueb g g d db ", {1.076771637599222e-13, 3.873995479750977e-12}},
      {"u db -> e+ nue  g g u ub ", {1.089605275808174e-13, 3.694441603315068e-12}},
      {"u db -> e+ nue  g g d db ", {1.980609364075059e-13, 8.659771650591825e-13}},

      // above processes with g g -> d db
      {"d ub -> e- nueb d s db sb", {3.200472072791287e-16, 2.149997471161975e-16}},
      {"u db -> e+ nue d s db sb ", {1.224079352937564e-13, 1.455328057406445e-16}},
      {"d ub -> e- nueb d u db ub", {9.052697850939403e-14, 3.164917507524865e-16}},
      {"d ub -> e- nueb d d db db", {1.091250691361378e-15, 1.710281338111107e-16}},
      {"u db -> e+ nue d u db ub ", {6.282198631471581e-13, 2.562686919016197e-16}},
      {"u db -> e+ nue d d db db ", {1.300283237553931e-13, 1.12913424668685e-16}},

      // above processes with g g -> u ub
      {"d ub -> e- nueb u s ub sb", {2.175201068063596e-13, 2.577060635286655e-16}},
      {"u db -> e+ nue u s ub sb ", {2.80116019295254e-16, 2.545236134077802e-16}},
      {"d ub -> e- nueb u u ub ub", {1.639520695660316e-13, 1.998821947775507e-16}},
      {"u db -> e+ nue u u ub ub ", {1.064296738235899e-15, 2.247703570005246e-16}},

      // above processes with g g -> s sb
      {"d ub -> e- nueb s s sb sb", {1.18677786461225e-16, 9.668440913536747e-17}},
      {"u db -> e+ nue s s sb sb ", {1.115154188042747e-16, 7.838646716798291e-17}},
  };
  check_points(phase_space_points_n8_w_ht_scale, me2_results_comix_n8, s);

  print_footer();
}
#endif

DOCTEST_TEST_CASE("Single massless lepton-antineutrino pair production events")
{
  // This test demonstrates how to repeat a unit test as implemented
  // in the pathfinder prototype, BlockGen. This works demonstrably
  // when comparing against BlockGen's master branch
  // @ `df3d483a3dc961972835285137ac9b6fd312bc25`.

  print_header("2->n W production processes");

  Settings s {me_settings()};
  s.scale2.kind = Pepper::Scale_setter_kind::m_Z2;
  s.sm_params.alpha_em = 0.00776384113890384378;
  s.sm_params.masses[Z] = 91.1876;;
  s.sm_params.masses[W] = 80.385;
  s.sm_params.decay_widths[Z] = 2.4952;
  s.sm_params.decay_widths[W] = 2.085;
  s.fixed_alpha_s = 0.118;
  s.helicity_settings.summing_options = Helicity_summing_option::simple;

  const std::map<std::string, std::vector<double>> me2_results_comix_n8 {
      {"u db -> e+ nue  g g s sb ", {1.59709914468341e-23}},
  };
  check_points(phase_space_points_n8_blockgen, me2_results_comix_n8, s);

  print_footer();
}

// ---------------------------------------------------------------------------
// Heavy quarks in electroweak processes
// ---------------------------------------------------------------------------
// The phase-space points below have the heavy quarks on their mass shell, so
// each combination of final-state masses needs its own set of points. Points
// and references were generated together, the latter with Sherpa (Comix) in the
// `alphamZsW` scheme, evaluating |M|^2 at each fixed point.
//
// Naming: `nN` is the total number of legs, so `n7_bbg` is a 2 -> 5 process
// with a massive b pair and one gluon.

const std::vector<std::vector<Vec4>> phase_space_points_n6_bb {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {898.345978587234, -120.624074544267, -305.67572115254, -836.084734570647},
    {508.846446668882, -86.1659016267137, -229.412231496399, -445.948620049716},
    {6325.7754207437, 6274.87825883333, 754.262787462407, -269.074249149463},
    {6267.03215400019, -6068.08828266235, -219.174834813466, 1551.10760376983},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {535.935672963116, 414.675933489196, -193.150699240579, 279.219847292716},
    {3028.21796071304, 2247.76743287495, -1282.45821196351, 1572.56049799656},
    {4043.12758239543, -325.226951427638, -4002.39384559966, 471.09168523526},
    {6392.71878392841, -2337.2164149365, 5478.00275680374, -2322.87203052453},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {643.526028313015, 204.211222855021, -337.067448024974, -508.732799275132},
    {921.608733815406, 224.938637400866, -425.919182127054, -785.721399699218},
    {6711.1915866379, 2151.45412904417, 73.1342268692796, 6356.56863580016},
    {5723.67365123368, -2580.60398930006, 689.852403282749, -5062.11443682582},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {4669.50977704138, -2906.78468471636, 1191.73357672074, -3454.66285427389},
    {501.915846536239, -288.784687491478, 136.102459644702, -387.297097527598},
    {2585.51633648603, 100.734443758727, 2582.12867344256, 85.6423111697233},
    {6243.05803993636, 3094.83492844911, -3909.96470980801, 3756.31764063176},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n6_cc {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {898.346204148822, -120.624107789648, -305.675807178001, -836.084940681642},
    {508.846574141847, -86.1659204577594, -229.41228022345, -445.948736796326},
    {6325.77525984331, 6274.87983905132, 754.262977410256, -269.074316911091},
    {6267.03196186602, -6068.08981080391, -219.174890008802, 1551.10799438906},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {535.935844117592, 414.676061613372, -193.150770250982, 279.219936405535},
    {3028.21892947954, 2247.76815681992, -1282.45861319632, 1572.56100151415},
    {4043.12613216409, -325.227055510923, -4002.39512649687, 471.09183600004},
    {6392.71909423878, -2337.21716292237, 5478.00450994418, -2322.87277391972},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {643.526192832834, 204.211268138771, -337.067528535068, -508.732935865506},
    {921.608969701496, 224.938702252788, -425.91929742745, -785.7215953135},
    {6711.19165576765, 2151.45468118659, 73.1342456382177, 6356.57026712995},
    {5723.67318169802, -2580.60465157815, 689.852580324301, -5062.11573595095},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n6_tt {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {898.043706821613, -120.579522881574, -305.560439655736, -835.808528157585},
    {508.675622089662, -86.1406664005501, -229.34693304358, -445.79216951835},
    {6325.99104508169, 6272.76063089148, 754.008241017306, -268.983442742561},
    {6267.28962600703, -6066.04044160936, -219.100868317989, 1550.5841404185},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {535.70632745414, 414.504248074333, -193.055545844531, 279.10043679902},
    {3026.9198215472, 2246.79735252928, -1281.92056326805, 1571.88578853977},
    {4045.0704915986, -325.087480668473, -4000.67745369033, 470.889661649306},
    {6392.30335940006, -2336.21411993514, 5475.65356280291, -2321.87588698809},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {643.305558746131, 204.150539002185, -336.959558048375, -508.549757229942},
    {921.292627738281, 224.851730647767, -425.764670389255, -785.459260940973},
    {6711.09902113348, 2150.71421404488, 73.1090749914442, 6354.38252343357},
    {5724.30279238211, -2579.71648369483, 689.615153446186, -5060.37350526265},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n7_bbg {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {810.706837049574, -104.695868597172, -779.897758523354, -195.048293988583},
    {195.336665662603, -16.0610496037743, -174.510225405932, -86.2823091171024},
    {3305.38969449153, 2181.18189295108, -2445.84893759606, 431.097843155568},
    {3622.22766505141, -2342.69967982811, -2524.55455673398, 1122.00336508886},
    {6066.33913774489, 282.274705077979, 5924.81147825933, -1271.77060513874},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {4423.85050388649, 523.210176095916, -4203.82577991772, 1274.57961872358},
    {2007.04165797234, 203.338688281049, -1896.0056369356, 626.12476344012},
    {1007.79714530661, -979.228519743279, -37.505737227269, -235.235425658156},
    {6453.40627870363, 308.878869234049, 6212.74786437185, -1718.36730924887},
    {107.904414130937, -56.1992138677349, -75.4107102912555, 52.8983527433288},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {289.514955159255, -105.879459633353, 109.435019403331, -246.236524132403},
    {2552.01765485775, -885.657017724939, 723.143189610489, -2281.54984275606},
    {6484.07135640619, 4336.30526615643, -1725.52411553478, 4501.35316476936},
    {3155.66029773665, -2893.88681997813, -340.87126242778, -1211.36021228994},
    {1518.73573584015, -450.881968820008, 1233.81716894874, -762.206585590962},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {1476.9805267704, -1430.26546742107, 174.909154149341, -324.374716888502},
    {4366.6807953924, -4234.47939175178, 634.990086909123, -856.663900958495},
    {2082.64352622045, 689.443570226337, 1905.69186213388, -479.985354962255},
    {5455.86585592479, 4727.5159433861, -2149.73394453096, 1672.03020433471},
    {617.829295691958, 247.785345560422, -565.85715866138, -11.0062315254583},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n8_bbgg {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {180.569033351312, 41.6432679018975, -141.865274889388, -103.659335442767},
    {576.412659099251, -18.9723494857737, -449.653584775316, -360.14338425628},
    {2472.10364355902, 1932.65093335499, -1458.51754980498, -498.857840281914},
    {2163.12921062384, -1356.3137722883, -1685.07771366177, 5.46127051057594},
    {5312.12645586325, 603.589655588498, 4936.80054360283, -1866.110233462},
    {3295.65899750333, -1202.59773507131, -1201.68642047137, 2823.30952293239},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {802.193949403704, -764.669236195703, -219.612613090838, 102.792956213971},
    {392.705620607156, -365.432706608768, -143.779412253281, -2.03027316955031},
    {4745.39182016944, -1043.02290232507, 4627.17145233675, -141.798788557022},
    {155.395270946312, -68.7468667771995, -109.453123409753, 86.1241308614783},
    {6256.47607322902, 3202.5437979376, -5331.01258074606, -683.747717441055},
    {1647.83726564437, -960.672086030855, 1176.68627716319, 638.659692092179},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {482.146307663464, -390.962598424484, -207.627391995921, -191.060657173735},
    {3955.91673744963, -3070.75436090515, -1756.82414524809, -1770.11689198465},
    {1616.17617482396, -560.418699585072, 944.62098075414, -1185.58985553314},
    {3791.27261809297, 1570.28496117106, 190.4854642056, 3445.52525559572},
    {3234.83911969614, 3081.86554693391, 912.307752625411, 366.037491847304},
    {919.649042273833, -630.014849190254, -82.9626603411426, -664.795342751497},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n8_bbqq {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {180.569033351312, 41.6432679018975, -141.865274889388, -103.659335442767},
    {576.412659099251, -18.9723494857737, -449.653584775316, -360.14338425628},
    {2472.10364355902, 1932.65093335499, -1458.51754980498, -498.857840281914},
    {2163.12921062384, -1356.3137722883, -1685.07771366177, 5.46127051057594},
    {5312.12645586325, 603.589655588498, 4936.80054360283, -1866.110233462},
    {3295.65899750333, -1202.59773507131, -1201.68642047137, 2823.30952293239},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {802.193949403704, -764.669236195703, -219.612613090838, 102.792956213971},
    {392.705620607156, -365.432706608768, -143.779412253281, -2.03027316955031},
    {4745.39182016944, -1043.02290232507, 4627.17145233675, -141.798788557022},
    {155.395270946312, -68.7468667771995, -109.453123409753, 86.1241308614783},
    {6256.47607322902, 3202.5437979376, -5331.01258074606, -683.747717441055},
    {1647.83726564437, -960.672086030855, 1176.68627716319, 638.659692092179},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {482.146307663464, -390.962598424484, -207.627391995921, -191.060657173735},
    {3955.91673744963, -3070.75436090515, -1756.82414524809, -1770.11689198465},
    {1616.17617482396, -560.418699585072, 944.62098075414, -1185.58985553314},
    {3791.27261809297, 1570.28496117106, 190.4854642056, 3445.52525559572},
    {3234.83911969614, 3081.86554693391, 912.307752625411, 366.037491847304},
    {919.649042273833, -630.014849190254, -82.9626603411426, -664.795342751497},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n8_bbbb {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {180.568958650838, 41.6432656015786, -141.865214870558, -103.659288382735},
    {576.412416021032, -18.9723568288541, -449.653393183143, -360.143234031195},
    {2472.10259201856, 1932.65011127429, -1458.51692940369, -498.8576280856},
    {2163.12829051066, -1356.31319536085, -1685.07699688988, 5.46126818754645},
    {5312.12647468441, 603.589398843008, 4936.79844366413, -1866.10943968533},
    {3295.6612681145, -1202.59722352917, -1201.68590931687, 2823.30832199732},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {802.193419767701, -764.668733064002, -219.612451305392, 102.792911353504},
    {392.705362526033, -365.432460305929, -143.779333052915, -2.03029513052033},
    {4745.38867323501, -1043.02221063757, 4627.16838379755, -141.798694522222},
    {155.395167998217, -68.7468211872624, -109.453050825194, 86.1240737476942},
    {6256.47385871425, 3202.5416741496, -5331.00904544999, -683.747264009258},
    {1647.84351775879, -960.67144895484, 1176.68549683594, 638.659268560802},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {482.14572653707, -390.962144332447, -207.627134308245, -191.060399915525},
    {3955.91196194041, -3070.75063516826, -1756.82203097079, -1770.11478123105},
    {1616.17422340003, -560.418022910947, 944.619840177324, -1185.58842399993},
    {3791.26804035179, 1570.2830651401, 190.485234205093, 3445.52109531735},
    {3234.8389553271, 3081.86182575423, 912.306651065004, 366.037049877577},
    {919.661092443607, -630.014088482684, -82.9625601683866, -664.794540048433},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n9_bbggg {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {579.423349608086, -113.27736552048, -460.319204269759, -333.175459348749},
    {147.477376607373, 12.1954730060364, -109.683515446813, -97.8282857274961},
    {2024.98342300524, 1155.06029693061, -1549.90145064715, -603.469022222716},
    {2134.52367486628, -1392.61510597007, -1605.65303771046, -196.643335203125},
    {3579.23730530688, 71.5452992308778, 3138.42494752786, -1719.33411720734},
    {2755.04425684507, -1357.32700025989, -1423.52081868672, 1929.12434806728},
    {2779.31061376107, 1624.41840258291, 2010.65307923304, 1021.32587164214},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {3111.7486101574, -1084.95679281011, 2557.02023601465, -1402.67447512363},
    {335.530707879906, -88.2334002540233, 284.194056194068, -155.014391054404},
    {91.1464103720803, -53.3456588837254, -68.4567968738852, 27.4111175208981},
    {4189.12347141918, 1652.34285959229, -3488.80810910192, -1626.87193860309},
    {1072.9547353827, -771.667045687636, 743.939345333279, -48.1257233189587},
    {3301.42004889187, -1510.87394127944, -299.714157752113, 2920.0694677406},
    {1898.07601589686, 1856.73397932264, 271.825426185921, 285.205942838583},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n9_bbqqg {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {579.423349608086, -113.27736552048, -460.319204269759, -333.175459348749},
    {147.477376607373, 12.1954730060364, -109.683515446813, -97.8282857274961},
    {2024.98342300524, 1155.06029693061, -1549.90145064715, -603.469022222716},
    {2134.52367486628, -1392.61510597007, -1605.65303771046, -196.643335203125},
    {3579.23730530688, 71.5452992308778, 3138.42494752786, -1719.33411720734},
    {2755.04425684507, -1357.32700025989, -1423.52081868672, 1929.12434806728},
    {2779.31061376107, 1624.41840258291, 2010.65307923304, 1021.32587164214},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {3111.7486101574, -1084.95679281011, 2557.02023601465, -1402.67447512363},
    {335.530707879906, -88.2334002540233, 284.194056194068, -155.014391054404},
    {91.1464103720803, -53.3456588837254, -68.4567968738852, 27.4111175208981},
    {4189.12347141918, 1652.34285959229, -3488.80810910192, -1626.87193860309},
    {1072.9547353827, -771.667045687636, 743.939345333279, -48.1257233189587},
    {3301.42004889187, -1510.87394127944, -299.714157752113, 2920.0694677406},
    {1898.07601589686, 1856.73397932264, 271.825426185921, 285.205942838583},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n6_wbb {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {94.9466942316573, 59.9057175708145, -23.003108561179, -69.9788306873467},
    {5014.90919903333, 3100.15867055838, -1801.21484935535, -3506.27374264655},
    {2147.24363029528, -290.038659500672, -484.782769953688, -2071.59220007093},
    {6742.90047643973, -2870.02572862852, 2309.00072787022, 5647.84477340483},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {3085.86168310642, 2138.53505361676, 376.898194804258, -2192.52318174063},
    {2727.64802874862, 1944.18329102513, 316.519022169192, -1886.80439056091},
    {3700.82013320214, -3034.26652248108, -2118.35898285166, -42.7474237421169},
    {4485.67015494282, -1048.45182216081, 1424.94176587821, 4122.07499604366},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {6018.35690849262, 425.28025195875, -3352.22316027573, 4980.19642875717},
    {961.034107190655, 36.6453514726701, -526.811718549855, 802.940275859751},
    {6750.24089169071, -530.788343479575, 3653.29959781394, -5651.31787041678},
    {270.368092626021, 68.8627400481534, 225.735281011653, -131.818834200136},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {2461.21871568982, 1567.51925260859, 1093.93743930145, -1550.41344100786},
    {273.881512217803, 189.868528839492, 100.587034111672, -169.83307410412},
    {5506.23536551777, -4007.37102457245, 3774.04265340804, -127.213268775308},
    {5758.66440657461, 2249.98324312437, -4968.56712682117, 1847.45978388729},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n7_wbbg {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {233.987385521029, 160.021719746892, -100.746465058836, -137.816165852785},
    {4711.57992256981, 2932.96036626333, -2188.53104076287, -2967.66924375152},
    {1779.8614449214, 201.35296031075, -725.914881365079, -1612.57158821074},
    {3213.04237426914, -729.528456930095, 304.930415730896, 3114.22908029266},
    {4061.52887271863, -2564.80658939088, 2710.26197145589, 1603.82791752239},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {1098.44722922008, -60.0943281972162, -1017.50711395565, -409.456053990463},
    {3778.7925249784, -91.0359836058533, -3536.36677050918, -1328.56895227911},
    {2910.72727124597, 967.145864647026, -1230.65298325238, 2454.06421115732},
    {621.286395878103, -242.418790439315, 226.556919288838, -525.240584558631},
    {5590.74657867744, -573.596762404641, 5557.96994842838, -190.79862032911},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {105.403487840036, -22.5493918520825, 99.8624746367377, -25.0780050118184},
    {176.306621621701, -100.508763653655, 103.987163552667, -100.839888301913},
    {4000.08868067356, 3354.84726257263, -2044.24311776689, 752.83143340617},
    {6261.73930259775, -5067.94789872681, 3064.3650171665, 2033.4517512481},
    {3456.46190726695, 1836.15879165992, -1223.97153758902, -2660.36529134054},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n8_wbbgg {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {125.600128917387, 59.0053385111466, -65.0647895551662, -89.7793716362015},
    {4756.63318884831, 2661.86041142541, -2439.40263866453, -3096.67131123339},
    {1735.40893937612, 272.392301606295, -810.694531495808, -1510.03204969132},
    {2064.39667301004, -304.259348043286, -232.445158596771, 2028.57213687562},
    {2439.26325368334, -1672.92358992416, 1555.84342795003, 854.800041383826},
    {2878.69781616481, -1016.07511357541, 1991.76369036224, 1813.11055430146},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {2285.02832067608, 618.406813533053, -1765.88303728831, 1311.71053890905},
    {2687.13576126839, 745.86143567639, -2121.44070538387, 1471.0127979724},
    {617.443122547966, -264.504845265987, -121.072799973962, -544.601108260958},
    {3401.53214965099, -849.252560927097, 3278.02612597779, 322.042798204104},
    {2993.63754576411, -1908.59513496825, 1522.22864903853, -1732.61372100951},
    {2015.22310009246, 1658.08429195189, -791.858232370171, -827.551305815085},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {3346.71993699645, -2511.83574641214, -280.352942198359, 2193.76793383814},
    {542.165313242415, -386.052874652882, -43.5916286831563, 378.161572299782},
    {3885.16490506077, 1879.22827400519, -3005.26107980633, -1591.03396239571},
    {2761.86550106655, 1793.26578229648, 1410.20244193912, 1556.72853971883},
    {2297.33066763498, -13.490706326697, 1393.8516208787, -1826.12262903475},
    {1166.75367599884, -761.114728909955, 525.151587870029, -711.50145442629},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n8_wbbqq {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {125.600128917387, 59.0053385111466, -65.0647895551662, -89.7793716362015},
    {4756.63318884831, 2661.86041142541, -2439.40263866453, -3096.67131123339},
    {1735.40893937612, 272.392301606295, -810.694531495808, -1510.03204969132},
    {2064.39667301004, -304.259348043286, -232.445158596771, 2028.57213687562},
    {2439.26325368334, -1672.92358992416, 1555.84342795003, 854.800041383826},
    {2878.69781616481, -1016.07511357541, 1991.76369036224, 1813.11055430146},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {2285.02832067608, 618.406813533053, -1765.88303728831, 1311.71053890905},
    {2687.13576126839, 745.86143567639, -2121.44070538387, 1471.0127979724},
    {617.443122547966, -264.504845265987, -121.072799973962, -544.601108260958},
    {3401.53214965099, -849.252560927097, 3278.02612597779, 322.042798204104},
    {2993.63754576411, -1908.59513496825, 1522.22864903853, -1732.61372100951},
    {2015.22310009246, 1658.08429195189, -791.858232370171, -827.551305815085},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {3346.71993699645, -2511.83574641214, -280.352942198359, 2193.76793383814},
    {542.165313242415, -386.052874652882, -43.5916286831563, 378.161572299782},
    {3885.16490506077, 1879.22827400519, -3005.26107980633, -1591.03396239571},
    {2761.86550106655, 1793.26578229648, 1410.20244193912, 1556.72853971883},
    {2297.33066763498, -13.490706326697, 1393.8516208787, -1826.12262903475},
    {1166.75367599884, -761.114728909955, 525.151587870029, -711.50145442629},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_n9_wbbggg {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {23.6600935973512, 13.8986229292483, -6.95513752978703, -17.8396853012522},
    {4793.5165395349, 2790.89449087653, -2465.62512996146, -3018.1785026887},
    {1667.53775128485, 352.531895923956, -801.782206728463, -1418.9871390855},
    {1869.74674378161, -124.3380957871, -295.276625503212, 1842.0858915505},
    {2075.51174870857, -1371.97050677927, 1347.9776075974, 780.001485236485},
    {2498.33258969088, -727.473355801888, 1727.50049752294, 1651.72342611222},
    {1071.69453340183, -933.543051361474, 494.160994602583, 181.194524176251},
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {64.0587584110495, -39.7747173035136, 18.9653989069313, -46.4952689732165},
    {265.675554802809, -45.1597898820254, -21.0869448679609, -260.958683614337},
    {2191.82459845023, 65.3365866525581, 2190.35556028156, 46.3088971983394},
    {1696.63678535968, -656.527893536074, 1181.64132642767, -1025.303406667},
    {1243.15197469468, 1103.19582122453, -279.755163031377, -500.12284588621},
    {3445.0324864509, 620.092132266417, 1771.26341728818, 2889.00683397945},
    {5093.61984183066, -1047.16213942189, -4861.38359500501, -1102.43552603702},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_mscan_z_m0 {
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {402.382170772903, 366.661346442475, 1.78281297206276, -165.733792446839},
    {92.58968966412, 91.0276945930307, -16.9191052995438, 0.743858211563463},
    {318.770399604454, -281.713465238049, -41.8614842933307, 143.17718847747},
    {186.257739958523, -175.975575797456, 56.9977766208116, 21.8127457578053},
  },
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {391.885032840942, -287.975801101699, -206.07319662732, -167.862010521673},
    {99.7332997953745, -89.3763231601906, -11.2853670475104, -42.7930419232172},
    {195.120023840071, 96.8829515534881, 98.2632732553272, 137.94870978296},
    {313.261643523613, 280.469172708402, 119.095290419503, 72.7063426619302},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_mscan_z_m4p92 {
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {402.340913446876, 366.622408153293, 1.78410070516304, -165.719755786147},
    {92.5808528071406, 91.0187347107159, -16.9188089861393, 0.747088112787537},
    {318.775009682222, -281.683983300181, -41.8571033963156, 143.162204667693},
    {186.303224063761, -175.957159563829, 56.9918116772917, 21.810463005667},
  },
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {391.845756846189, -287.945041375188, -206.055478719976, -167.844839048705},
    {99.7238992050408, -89.3684948995522, -11.2808578917935, -42.7886718334541},
    {195.162096884552, 96.8730443134086, 98.2532248637008, 137.934603162914},
    {313.268247064218, 280.440491961332, 119.083111748069, 72.6989077192442},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_mscan_z_m40 {
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {399.659947846999, 364.092072850616, 1.86778174489521, -164.807608415877},
    {92.0067664260321, 90.4363555738291, -16.8995490518368, 0.957026929058003},
    {319.086189614616, -279.768067705868, -41.572406069225, 142.188465595895},
    {189.247096112353, -174.760360718577, 56.6041733761664, 21.6621158909245},
  },
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {389.292208115952, -285.945128864879, -204.903509292041, -166.728397275471},
    {99.1128449246011, -88.859422098164, -10.9876269125533, -42.5044843311723},
    {197.887592462088, 96.2288770044872, 97.5998799017263, 137.017392779403},
    {313.707354497359, 278.575673958556, 118.291256302868, 72.2154888272403},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_mscan_z_m120 {
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {378.182730810016, 343.816685602526, 2.53831164822354, -157.498639861401},
    {87.418840422421, 85.7594154149823, -16.7448773706397, 2.64299268319672},
    {322.358289555006, -264.409590684747, -39.290198351373, 134.382720288969},
    {212.040139212557, -165.166510332761, 53.496764073789, 20.4729268892354},
  },
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {368.753068153796, -269.855031997076, -195.635454020283, -157.746176210305},
    {94.2078008614674, -84.7560419774532, -8.62403929265017, -40.2137916360657},
    {219.137657713902, 91.0443198574951, 92.341456748077, 129.635258381601},
    {317.901473270834, 263.566754117034, 111.918036564857, 68.3247094647695},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_mscan_w_m0 {
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {402.19525637812, 368.07722585017, 0.0231686018045014, -162.1116267475},
    {91.8095980334464, 90.4881783536323, -15.1884432467786, -3.19422307355464},
    {319.380767370142, -282.25287798953, -41.9416388518098, 143.451337961666},
    {186.614378218292, -176.312526214272, 57.1069134967837, 21.8545118593888},
  },
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {391.686908604574, -290.134113280487, -202.366347341443, -168.19242594967},
    {98.9997978908249, -87.9095211712097, -15.3905330565719, -42.8486588134027},
    {195.477587706936, 97.0604927515106, 98.4433439383074, 138.201505334787},
    {313.835705797665, 280.983141700186, 119.313536459708, 72.8395794282865},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_mscan_w_m4p92 {
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {402.154058705719, 368.038377265272, 0.0244533682830514, -162.097622423838},
    {91.8006979465807, 90.4793103157814, -15.188149970774, -3.19102628086213},
    {319.385431314102, -282.223507797241, -41.9372745597368, 143.436410945119},
    {186.659812033598, -176.294179783813, 57.1009711622276, 21.8522377595806},
  },
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {391.647684561812, -290.103422506535, -202.348669151458, -168.175292969144},
    {98.9903408397747, -87.9017639871844, -15.3860648416886, -42.8443284018253},
    {195.519619701937, 97.0506214631024, 98.4333320105669, 138.18744990524},
    {313.842354896476, 280.954565030617, 119.301401982579, 72.8321714657294},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_mscan_w_m40 {
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {399.476977804487, 365.513894000724, 0.107940874520006, -161.187584624258},
    {91.2224702832377, 89.9029367671321, -15.1690886480418, -2.98325238775899},
    {319.700070826707, -280.314890723787, -41.6536617633983, 142.466381251202},
    {189.600481085568, -175.101940044068, 56.71480953692, 21.7044557608144},
  },
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {389.097524341574, -288.108013926927, -201.199294032246, -167.061365494088},
    {98.3755879397789, -87.3973412086416, -15.0955123216958, -42.5627367529742},
    {198.24249541383, 96.4088043782314, 97.7823707570196, 137.2735859348},
    {314.284392304817, 279.096550757337, 118.512435596923, 72.3505163122616},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_mscan_w_m120 {
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {378.031857511042, 345.287450024599, 0.77685216869342, -153.896259374511},
    {86.5989812426374, 85.2770142519472, -15.0161041778091, -1.31567771777986},
    {322.997291086572, -265.017940926185, -39.3805967427146, 134.691906351854},
    {212.371870159749, -165.546523350361, 53.6198487518302, 20.5200307404375},
  },
  {
    {-500, 0, 0, -500},
    {-500, 0, 0, 500},
    {368.586692789423, -272.055919136058, -191.953128333457, -158.100358910025},
    {93.4387302589769, -83.3336144629122, -12.7547654388036, -40.2941803683566},
    {219.47457566793, 91.2441848144727, 92.5441692435857, 129.919840059841},
    {318.50000128367, 264.145348784497, 112.163724528675, 68.4746992185406},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_isb_bd_z {
  {
    {-500.024205814079, 0, 0, -500},
    {-500, 0, 0, 500},
    {364.474156048711, -125.68449595499, 118.758214086061, -320.844673465292},
    {43.6882696940671, 22.4947702908613, -32.6859657608588, -18.2832672327155},
    {163.016083822303, -66.3117514761753, 147.243379197551, 21.729613052434},
    {428.845696248997, 169.501477140304, -233.315627522753, 317.398327645573},
  },
  {
    {-500.024205814079, 0, 0, -500},
    {-500, 0, 0, 500},
    {428.938698854055, 363.421305071222, -63.3594774459276, 218.858262381657},
    {410.297952695301, -370.83114784616, -14.2027648997217, -175.005574889081},
    {73.0620929850004, -58.4316800747221, 19.8097875632789, -38.8223403685549},
    {87.725461279723, 65.8415228496601, 57.7524547823703, -5.03034712402107},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_isb_bg_z {
  {
    {-500.024205814079, 0, 0, -500},
    {-500, 0, 0, 500},
    {364.474156048711, -125.68449595499, 118.758214086061, -320.844673465292},
    {43.6882696940671, 22.4947702908613, -32.6859657608588, -18.2832672327155},
    {163.016083822303, -66.3117514761753, 147.243379197551, 21.729613052434},
    {428.845696248997, 169.501477140304, -233.315627522753, 317.398327645573},
  },
  {
    {-500.024205814079, 0, 0, -500},
    {-500, 0, 0, 500},
    {428.938698854055, 363.421305071222, -63.3594774459276, 218.858262381657},
    {410.297952695301, -370.83114784616, -14.2027648997217, -175.005574889081},
    {73.0620929850004, -58.4316800747221, 19.8097875632789, -38.8223403685549},
    {87.725461279723, 65.8415228496601, 57.7524547823703, -5.03034712402107},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_isb_bb_z {
  {
    {-500.024205814079, 0, 0, -500},
    {-500.024205814079, 0, 0, 500},
    {364.472692098721, -125.683991129576, 118.75773708081, -320.843384757852},
    {43.6880942153921, 22.494679938176, -32.6858344741312, -18.2831937959892},
    {163.015429646948, -66.3114851278313, 147.242787778544, 21.7295257730857},
    {428.872195667096, 169.500796319231, -233.314690385222, 317.397052780756},
  },
  {
    {-500.024205814079, 0, 0, -500},
    {-500.024205814079, 0, 0, 500},
    {428.889927140566, 363.379982896716, -63.3522732689926, 218.833377491354},
    {410.251300494771, -370.788983148632, -14.2011499995453, -174.985676190781},
    {73.0538232628412, -58.4250362042415, 19.8075351265417, -38.8179261432438},
    {87.8533607299795, 65.8340364561575, 57.7458881419962, -5.02977515732901},
  },
};

const std::vector<std::vector<Vec4>> phase_space_points_isb_bd_w {
  {
    {-500.024205814079, 0, 0, -500},
    {-500, 0, 0, 500},
    {364.474156048711, -125.68449595499, 118.758214086061, -320.844673465292},
    {43.6882696940671, 22.4947702908613, -32.6859657608588, -18.2832672327155},
    {163.016083822303, -66.3117514761753, 147.243379197551, 21.729613052434},
    {428.845696248997, 169.501477140304, -233.315627522753, 317.398327645573},
  },
  {
    {-500.024205814079, 0, 0, -500},
    {-500, 0, 0, 500},
    {428.938698854055, 363.421305071222, -63.3594774459276, 218.858262381657},
    {410.297952695301, -370.83114784616, -14.2027648997217, -175.005574889081},
    {73.0620929850004, -58.4316800747221, 19.8097875632789, -38.8223403685549},
    {87.725461279723, 65.8415228496601, 57.7524547823703, -5.03034712402107},
  },
};

// Settings for the heavy-quark cross-checks: the same electroweak setup as the
// di-boson tests, with the charm, bottom and top quark masses matching the
// Sherpa references. The neutral-boson content (Z-only / photon-only / coherent
// gamma-Z) is chosen by the caller. The jet cuts are switched off: these are
// randomly generated points that need not survive them, and since only |M|^2 is
// compared, a cut can merely turn a reference point into a spurious zero.
Settings heavy_quark_settings()
{
  Settings s {zz_settings()};
  s.sm_params.masses[CHARM_QUARK] = 1.42;
  s.sm_params.masses[BOTTOM_QUARK] = 4.92;
  s.sm_params.masses[TOP_QUARK] = 172.5;
  s.cuts.pT_min = 0.0;
  s.cuts.dR_min = 0.0;
  return s;
}

DOCTEST_TEST_CASE("Heavy quarks with a neutral current (Z-only)" *
                  doctest::test_suite("heavy_quark_z"))
{
  print_header("2->n processes with a massive quark pair, Z-only");

  Settings s {heavy_quark_settings()};
  s.sm_params.active_particles[PHOTON] = false;

  check_points(phase_space_points_n6_bb,
               {
                   {"d db -> e- e+ b bb",
                    {3.840035989351008e-11, 8.47918877569248e-11,
                    4.328055726136902e-11, 1.558359775836965e-10}},
                   {"u ub -> e- e+ b bb",
                    {2.788893684306243e-11, 7.36509105052035e-11,
                    3.017357519175111e-11, 1.054043651627684e-10}},
                   {"g g  -> e- e+ b bb",
                    {1.812607151273076e-11, 2.300922469168991e-11,
                    1.443386598302155e-10, 6.897666266782148e-11}},
               },
               s);
  check_points(phase_space_points_n6_cc,
               {
                   {"d db -> e- e+ c cb",
                    {2.358712032939748e-11, 8.292123540926347e-11,
                    3.708773292442314e-11}},
                   {"g g  -> e- e+ c cb",
                    {1.404402653696535e-11, 1.823064998655485e-11,
                    1.08928280005784e-10}},
               },
               s);
  check_points(phase_space_points_n6_tt,
               {
                   {"d db -> e- e+ t tb",
                    {2.98526152179958e-11, 1.127123860197714e-10,
                    5.525026298413647e-11}},
                   {"g g  -> e- e+ t tb",
                    {2.179139115414542e-11, 4.711969575712136e-11,
                    8.507875908524288e-10}},
               },
               s);
  check_points(phase_space_points_n7_bbg,
               {
                   {"d db -> e- e+ b bb g",
                    {7.386125959195802e-17, 4.347022849873211e-14,
                    6.19661731537e-15, 3.065487977290025e-15}},
                   {"u ub -> e- e+ b bb g",
                    {6.94598748474475e-17, 2.471000704208657e-14,
                    1.535910608124034e-15, 3.040324663897521e-15}},
                   {"g g  -> e- e+ b bb g",
                    {6.014044105229651e-16, 3.46459660398446e-14,
                    5.146616978453304e-15, 2.272778782092133e-15}},
                   {"g d  -> e- e+ b bb d",
                    {2.140075914732119e-16, 4.172382478909906e-16,
                    2.38312083261083e-15, 3.751299704214697e-17}},
                   {"g u  -> e- e+ b bb u",
                    {2.101848406050502e-16, 2.40656198347171e-16,
                    1.827353228670114e-15, 5.949483676265505e-17}},
               },
               s);
  check_points(phase_space_points_n8_bbgg,
               {
                   {"g g  -> e- e+ b bb g g",
                    {6.133849603229182e-21, 1.530294098895142e-19,
                    1.152916840693872e-21}},
                   {"d db -> e- e+ b bb g g",
                    {4.955216729284857e-22, 5.138338875580047e-20,
                    5.071840700443011e-22}},
                   {"g d  -> e- e+ b bb g d",
                    {1.700048398854287e-22, 4.36939184079518e-21,
                    6.664773229830641e-22}},
               },
               s);
  check_points(phase_space_points_n8_bbqq,
               {
                   {"d db -> e- e+ b bb u ub",
                    {4.354884684538123e-23, 4.683554806918347e-22,
                    7.175577684739867e-24}},
                   {"g g  -> e- e+ b bb u ub",
                    {4.042054343079037e-23, 6.061725504633424e-22,
                    1.861001176474516e-23}},
               },
               s);
  check_points(phase_space_points_n8_bbbb,
               {
                   {"d db -> e- e+ b b bb bb",
                    {5.753165226575049e-24, 2.25805525762451e-21,
                    1.265443573122131e-23}},
                   {"g g  -> e- e+ b b bb bb",
                    {2.064387436470396e-23, 2.2704792654741e-21,
                    1.28750829412131e-22}},
               },
               s);
  check_points(phase_space_points_n9_bbggg,
               {
                   {"g g  -> e- e+ b bb g g g",
                    {3.296122576824694e-26, 1.529620901748101e-25}},
                   {"d db -> e- e+ b bb g g g",
                    {1.110261002307396e-27, 3.269902543479873e-26}},
               },
               s);
  check_points(phase_space_points_n9_bbqqg,
               {
                   {"d db -> e- e+ b bb g u ub",
                    {1.097711723936491e-28, 2.829470979503803e-27}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE("Heavy quarks with a neutral current (photon-only)" *
                  doctest::test_suite("heavy_quark_a"))
{
  print_header("2->n processes with a massive quark pair, photon-only");

  Settings s {heavy_quark_settings()};
  s.sm_params.active_particles[Z] = false;

  check_points(phase_space_points_n6_bb,
               {
                   {"d db -> e- e+ b bb",
                    {3.472067154192216e-13, 1.01079370064425e-13,
                    1.781769564203054e-13, 7.186000842659781e-14}},
                   {"u ub -> e- e+ b bb",
                    {2.908990605116126e-13, 2.772755667547256e-13,
                    5.645978882509348e-13, 3.98943594180087e-13}},
                   {"g g  -> e- e+ b bb",
                    {1.389460354303426e-13, 2.519606039566161e-14,
                    5.477702296514413e-13, 4.247303431764275e-14}},
               },
               s);
  check_points(phase_space_points_n6_cc,
               {
                   {"d db -> e- e+ c cb",
                    {6.793681068245774e-13, 1.457649464173399e-13,
                    1.913070609564743e-13}},
                   {"g g  -> e- e+ c cb",
                    {5.55783659918874e-13, 1.007842561985309e-13,
                    2.191091787615041e-12}},
               },
               s);
  check_points(phase_space_points_n6_tt,
               {
                   {"d db -> e- e+ t tb",
                    {6.797135072719936e-13, 1.45772661634262e-13,
                    1.912686533674663e-13}},
                   {"g g  -> e- e+ t tb",
                    {5.564292680113627e-13, 1.007646271221212e-13,
                    2.176586078996097e-12}},
               },
               s);
  check_points(phase_space_points_n7_bbg,
               {
                   {"d db -> e- e+ b bb g",
                    {5.423198728580986e-19, 9.674197491765714e-17,
                    2.814150668482483e-18, 2.12574994925669e-18}},
                   {"u ub -> e- e+ b bb g",
                    {9.178269370088196e-19, 2.576597764053742e-16,
                    3.568116340211936e-18, 3.991479065294069e-18}},
                   {"g g  -> e- e+ b bb g",
                    {4.628018232063481e-18, 8.420210079632986e-17,
                    2.242793358756203e-18, 1.074354590202011e-18}},
                   {"g d  -> e- e+ b bb d",
                    {1.618693883136081e-18, 7.278218286589602e-19,
                    1.0435012652684e-18, 3.41475705756218e-20}},
                   {"g u  -> e- e+ b bb u",
                    {2.002874596883453e-18, 3.149570807019866e-18,
                    4.856728917519452e-18, 6.863985831073998e-20}},
               },
               s);
  check_points(phase_space_points_n8_bbgg,
               {
                   {"g g  -> e- e+ b bb g g",
                    {4.765798299040395e-23, 9.136104076991741e-23,
                    6.372234328441624e-24}},
                   {"d db -> e- e+ b bb g g",
                    {5.550286500196224e-24, 4.058059470163768e-23,
                    5.658197943326394e-24}},
                   {"g d  -> e- e+ b bb g d",
                    {8.91350278451935e-25, 2.711624070518597e-24,
                    3.649239103090295e-24}},
               },
               s);
  check_points(phase_space_points_n8_bbqq,
               {
                   {"d db -> e- e+ b bb u ub",
                    {5.408081889021415e-26, 1.40292694512652e-24,
                    1.498286971742916e-25}},
                   {"g g  -> e- e+ b bb u ub",
                    {3.46160411108446e-25, 1.297110017375669e-24,
                    4.646663166387124e-25}},
               },
               s);
  check_points(phase_space_points_n8_bbbb,
               {
                   {"d db -> e- e+ b b bb bb",
                    {1.826973869278222e-26, 1.160351514009484e-24,
                    4.583239704786389e-26}},
                   {"g g  -> e- e+ b b bb bb",
                    {1.442242075633418e-25, 6.561395196365756e-25,
                    5.199584097041584e-25}},
               },
               s);
  check_points(phase_space_points_n9_bbggg,
               {
                   {"g g  -> e- e+ b bb g g g",
                    {2.542026160290641e-28, 1.014448078089763e-28}},
                   {"d db -> e- e+ b bb g g g",
                    {9.042346058678688e-30, 1.746107626585426e-29}},
               },
               s);
  check_points(phase_space_points_n9_bbqqg,
               {
                   {"d db -> e- e+ b bb g u ub",
                    {1.528998908974325e-30, 2.64703548109788e-30}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE("Heavy quarks with a neutral current (coherent gamma/Z)" *
                  doctest::test_suite("heavy_quark_az"))
{
  print_header("2->n processes with a massive quark pair, gamma/Z");

  Settings s {heavy_quark_settings()};

  check_points(phase_space_points_n6_bb,
               {
                   {"d db -> e- e+ b bb",
                    {3.965818468364121e-11, 8.619581768181541e-11,
                    4.303365061278187e-11, 1.571685670880643e-10}},
                   {"u ub -> e- e+ b bb",
                    {2.915432066196617e-11, 7.428409574781535e-11,
                    2.813710312935441e-11, 1.114486815085002e-10}},
                   {"g g  -> e- e+ b bb",
                    {1.806879540336309e-11, 2.346871026629226e-11,
                    1.358292064684207e-10, 6.843078592438101e-11}},
               },
               s);
  check_points(phase_space_points_n6_cc,
               {
                   {"d db -> e- e+ c cb",
                    {2.493310731290044e-11, 8.58676401590516e-11,
                    3.423346325158308e-11}},
                   {"g g  -> e- e+ c cb",
                    {1.432376397425561e-11, 1.924381069841455e-11,
                    9.361198467443338e-11}},
               },
               s);
  check_points(phase_space_points_n6_tt,
               {
                   {"d db -> e- e+ t tb",
                    {3.117337857062996e-11, 1.156592850857691e-10,
                    5.243489635366558e-11}},
                   {"g g  -> e- e+ t tb",
                    {2.207097274435669e-11, 4.815951968438354e-11,
                    8.340634834203253e-10}},
               },
               s);
  check_points(phase_space_points_n7_bbg,
               {
                   {"d db -> e- e+ b bb g",
                    {7.413548373498475e-17, 4.232799025410823e-14,
                    6.177906100645191e-15, 3.057676260054273e-15}},
                   {"u ub -> e- e+ b bb g",
                    {6.793513968040476e-17, 2.397777544759161e-14,
                    1.479104340186147e-15, 2.996748737000066e-15}},
                   {"g g  -> e- e+ b bb g",
                    {6.016697483179808e-16, 3.526265671100104e-14,
                    5.128389402730892e-15, 2.267079592212371e-15}},
                   {"g d  -> e- e+ b bb d",
                    {2.134405083954696e-16, 4.037972856122936e-16,
                    2.391933369386086e-15, 3.774955668690655e-17}},
                   {"g u  -> e- e+ b bb u",
                    {2.126706236453045e-16, 2.190407763009369e-16,
                    1.879449203034032e-15, 5.976499223147542e-17}},
               },
               s);
  check_points(phase_space_points_n8_bbgg,
               {
                   {"g g  -> e- e+ b bb g g",
                    {6.195607512772096e-21, 1.528314751216945e-19,
                    1.179331979274368e-21}},
                   {"d db -> e- e+ b bb g g",
                    {4.951261387654887e-22, 5.12945766303229e-20,
                    4.915331526175334e-22}},
                   {"g d  -> e- e+ b bb g d",
                    {1.729761022536406e-22, 4.380656526624699e-21,
                    7.354027866683361e-22}},
               },
               s);
  check_points(phase_space_points_n8_bbqq,
               {
                   {"d db -> e- e+ b bb u ub",
                    {4.365797974504692e-23, 4.735265238338494e-22,
                    6.094383644735604e-24}},
                   {"g g  -> e- e+ b bb u ub",
                    {4.237178795888596e-23, 6.06431891459878e-22,
                    1.595987613142263e-23}},
               },
               s);
  check_points(phase_space_points_n8_bbbb,
               {
                   {"d db -> e- e+ b b bb bb",
                    {5.822651845378888e-24, 2.263740609783198e-21,
                    1.181304888685915e-23}},
                   {"g g  -> e- e+ b b bb bb",
                    {2.131754101058597e-23, 2.284793525772366e-21,
                    1.218138984665716e-22}},
               },
               s);
  check_points(phase_space_points_n9_bbggg,
               {
                   {"g g  -> e- e+ b bb g g g",
                    {3.304975953764587e-26, 1.518749994203004e-25}},
                   {"d db -> e- e+ b bb g g g",
                    {1.117265751867052e-27, 3.277137056024342e-26}},
               },
               s);
  check_points(phase_space_points_n9_bbqqg,
               {
                   {"d db -> e- e+ b bb g u ub",
                    {1.11440779313387e-28, 2.835942293513815e-27}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE("Heavy quarks with a neutral current, bottom-mass scan" *
                  doctest::test_suite("heavy_quark_mass"))
{
  // The same two processes at several bottom masses, so that the agreement
  // cannot be an accident of one particular mass. Generated at a reduced
  // collision energy (1 TeV) so the mass is a leading effect: over the range
  // below `d db` falls by a factor of two while `g g` rises by ~50%, i.e. the
  // two channels move in opposite directions.
  //
  // m_b = 0 is in the scan on purpose. There Pepper takes the two-component
  // (massless) spinor path rather than the new vertex, so the scan also pins
  // down the massless limit of the massive code.
  //
  print_header("2->4 processes with a massive quark pair, bottom-mass scan");

  Settings s {heavy_quark_settings()};

  s.sm_params.masses[BOTTOM_QUARK] = 0.0;
  check_points(phase_space_points_mscan_z_m0,
               {
                   {"d db -> e- e+ b bb",
                    {3.27295274588716e-08, 5.567429231068448e-09}},
                   {"g g  -> e- e+ b bb",
                    {3.88548600343036e-09, 1.158350296853555e-09}},
               },
               s);

  s.sm_params.masses[BOTTOM_QUARK] = 4.92;
  check_points(phase_space_points_mscan_z_m4p92,
               {
                   {"d db -> e- e+ b bb",
                    {3.266579693354342e-08, 5.564966985595944e-09}},
                   {"g g  -> e- e+ b bb",
                    {3.888498671467463e-09, 1.158801029653692e-09}},
               },
               s);

  s.sm_params.masses[BOTTOM_QUARK] = 40.0;
  check_points(phase_space_points_mscan_z_m40,
               {
                   {"d db -> e- e+ b bb",
                    {2.86175533115679e-08, 5.285191431271276e-09}},
                   {"g g  -> e- e+ b bb",
                    {4.086615348039955e-09, 1.186653036430598e-09}},
               },
               s);

  s.sm_params.masses[BOTTOM_QUARK] = 120.0;
  check_points(phase_space_points_mscan_z_m120,
               {
                   {"d db -> e- e+ b bb",
                    {1.657278628478007e-08, 3.606253863221616e-09}},
                   {"g g  -> e- e+ b bb",
                    {5.716109991213252e-09, 1.360751781347365e-09}},
               },
               s);

  s.sm_params.masses[BOTTOM_QUARK] = 0.0;
  check_points(phase_space_points_mscan_w_m0,
               {
                   {"u db -> e+ ve b bb",
                    {4.82636257601487e-07, 8.031325558005904e-08}},
               },
               s);

  s.sm_params.masses[BOTTOM_QUARK] = 4.92;
  check_points(phase_space_points_mscan_w_m4p92,
               {
                   {"u db -> e+ ve b bb",
                    {4.815042724009854e-07, 8.025382633233724e-08}},
               },
               s);

  s.sm_params.masses[BOTTOM_QUARK] = 40.0;
  check_points(phase_space_points_mscan_w_m40,
               {
                   {"u db -> e+ ve b bb",
                    {4.101891667275971e-07, 7.499656930018462e-08}},
               },
               s);

  s.sm_params.masses[BOTTOM_QUARK] = 120.0;
  check_points(phase_space_points_mscan_w_m120,
               {
                   {"u db -> e+ ve b bb",
                    {1.819307436150079e-07, 4.513911089345289e-08}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE("Massive quark in the initial state" *
                  doctest::test_suite("heavy_quark_initial_b"))
{
  // The b crossed into the initial state, so the final state holds a single b.
  // The beams are on their *mass* shell here, which only Pepper's RAMBO path
  // produces (`Mass_dresser` puts the incoming legs on shell); the t-channel
  // generator always builds massless beams from light-cone components. These are
  // therefore matrix-element checks -- the phase-space side is a separate
  // question.
  //
  // The neutral-current entries exercise the new vertex with the massive quark
  // *incoming*, i.e. the crossed configuration, and `b bb` has both beams
  // massive.
  //
  print_header("2->4 processes with a massive quark in the initial state");

  Settings s {heavy_quark_settings()};

  check_points(phase_space_points_isb_bd_z,
               {
                   {"b d -> e- e+ b d",
                    {2.501693210450248e-10, 7.280194851589533e-13}},
                   {"b db -> e- e+ b db",
                    {4.949733208651034e-11, 1.838423924915551e-12}},
               },
               s);
  check_points(phase_space_points_isb_bg_z,
               {
                   {"b g -> e- e+ b g",
                    {6.30914831181226e-11, 1.011067418574497e-10}},
               },
               s);
  check_points(phase_space_points_isb_bb_z,
               {
                   {"b bb -> e- e+ b bb",
                    {7.038495965640431e-11, 7.610067367344286e-11}},
               },
               s);
  check_points(phase_space_points_isb_bd_w,
               {
                   {"b d -> e- veb b u",
                    {8.491933278271904e-10, 2.270822498944504e-13}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE("Heavy quarks alongside a W" *
                  doctest::test_suite("heavy_quark_w"))
{
  // W + b bbar (+ jets). Unlike the test case above, this does *not* go through
  // the heavy-quark--V--heavy-quark vertex: at this coupling order the W can
  // only be radiated off the light quark line, and the massive b pair comes
  // from a gluon. It is regression coverage for massive quarks appearing next
  // to a charged current. Note that the recursion does build (massive) b--W--t
  // currents along the way, which must not contribute here.
  //
  // The charged lepton is listed before the neutrino because that is Sherpa's
  // canonical ordering, so the fixed momenta map onto the same flavours on both
  // sides.
  print_header("2->n processes with a massive quark pair and a W");

  Settings s {heavy_quark_settings()};

  check_points(phase_space_points_n6_wbb,
               {
                   {"u db -> e+ ve b bb",
                    {2.178579838326096e-11, 2.132116496705582e-10,
                    7.640525245764394e-10, 1.38470471767182e-09}},
                   {"d ub -> e- veb b bb",
                    {1.68492746354145e-10, 1.425579277063855e-10,
                    2.337606214747526e-08, 8.412465489265682e-10}},
               },
               s);
  check_points(phase_space_points_n7_wbbg,
               {
                   {"u db -> e+ ve b bb g",
                    {3.83659163750666e-17, 2.798772062763236e-16,
                    3.357543912527429e-14}},
                   {"d ub -> e- veb b bb g",
                    {2.400828914990382e-16, 2.981261405477166e-16,
                    3.319507494274768e-14}},
                   {"g db -> e+ ve b bb ub",
                    {1.132041086604997e-17, 3.526308904992238e-16,
                    8.937434225084092e-16}},
                   {"g u  -> e+ ve b bb d",
                    {9.98647756054989e-17, 5.170236061536974e-16,
                    1.343960116469723e-15}},
               },
               s);
  check_points(phase_space_points_n8_wbbgg,
               {
                   {"u db -> e+ ve b bb g g",
                    {5.706518670061402e-22, 7.409827954821937e-21,
                    1.899104752561905e-21}},
                   {"d ub -> e- veb b bb g g",
                    {3.605339821422872e-21, 5.893184493663871e-21,
                    5.411926489164815e-21}},
               },
               s);
  check_points(phase_space_points_n8_wbbqq,
               {
                   {"u db -> e+ ve b bb s sb",
                    {1.41387069202026e-23, 2.810843159128563e-22,
                    1.054620618662029e-22}},
               },
               s);
  check_points(phase_space_points_n9_wbbggg,
               {
                   {"u db -> e+ ve b bb g g g",
                    {2.558227541731763e-26, 1.676384372481768e-25}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE("Di-boson (ZZ -> e+ e- mu+ mu-, Z-only) production events" *
                  doctest::test_suite("diboson_zz_eemm"))
{
  print_header("2->n di-boson (ZZ, Z-only) production processes");

  Settings s {zz_settings()};
  // Z-only: disable the photon so the neutral current is Z exclusively.
  s.sm_params.active_particles[PHOTON] = false;

  // Reference values: Sherpa (Comix, alphamZsW; COLOR_SCHEME 1 + ALPHAS(MZ)=0.118
  // for the QCD ladder). Later points sit near the Z poles, i.e. in the
  // resonant region rather than on flat massless phase space.
  check_points(phase_space_points_n6,
               {
                   {"d db -> e- mu- e+ mu+",
                    {3.091558625980895e-19, 1.444810307902404e-19, 4.217333284202327e-08, 4.851247134595563e-08}},
               },
               s);
  check_points(phase_space_points_n7,
               {
                   {"d db -> e- mu- e+ mu+ g",
                    {8.515854375282893e-25, 3.236511310790031e-25, 9.348976191505309e-13, 1.590129653392535e-13}},
               },
               s);
  check_points(phase_space_points_n8,
               {
                   {"d db -> e- mu- e+ mu+ g g",
                    {1.171798321687788e-29, 1.545630925999895e-18, 3.260663183081562e-17}},
                   {"d db -> e- mu- e+ mu+ u ub",
                    {3.543397624692849e-30, 4.543667172839067e-19, 7.030722265688052e-19}},
                   {"d db -> e- mu- e+ mu+ d db",
                    {5.677968951650742e-30, 1.863280614810185e-18, 1.052409274130602e-18}},
               },
               s);
  check_points(phase_space_points_n9,
               {
                   {"d db -> e- mu- e+ mu+ g g g",
                    {6.441292493194227e-33, 3.392631774973757e-23, 5.742209453050796e-24}},
                   {"d db -> e- mu- e+ mu+ g u ub",
                    {3.778408477108335e-34, 1.494516089607914e-24, 9.474418537183423e-25}},
               },
               s);
  check_points(phase_space_points_n10,
               {
                   {"d db -> e- mu- e+ mu+ g g g g",
                    {1.843652839426265e-38, 4.031998960304879e-29}},
                   {"d db -> e- mu- e+ mu+ g g u ub",
                    {1.946796658683576e-39, 7.442351194417978e-30}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE(
    "Di-boson (gamma gamma -> e+ e- mu+ mu-, photon-only) production events" *
    doctest::test_suite("diboson_aa_eemm"))
{
  print_header("2->n di-boson (photon-only) production processes");

  Settings s {zz_settings()};
  // Photon-only: disable the Z so both neutral currents are photons.
  s.sm_params.active_particles[Z] = false;

  // Reference values: Sherpa (Comix, alphamZsW; COLOR_SCHEME 1 + ALPHAS(MZ)=0.118
  // for the QCD ladder). Later points sit near the Z poles, i.e. in the
  // resonant region rather than on flat massless phase space.
  check_points(phase_space_points_n6,
               {
                   {"d db -> e- mu- e+ mu+",
                    {3.058060962267756e-20, 1.902367526429614e-20, 4.882730454585690e-14, 7.988801105434058e-14}},
               },
               s);
  check_points(phase_space_points_n7,
               {
                   {"d db -> e- mu- e+ mu+ g",
                    {1.195187017926330e-25, 2.822162327318969e-26, 1.768898642266515e-19, 2.204029268437510e-19}},
               },
               s);
  check_points(phase_space_points_n8,
               {
                   {"d db -> e- mu- e+ mu+ g g",
                    {2.132932227535895e-30, 5.978003006125724e-25, 8.124526453506780e-24}},
                   {"d db -> e- mu- e+ mu+ u ub",
                    {4.320878212093028e-30, 1.187313685007248e-24, 2.956935264697519e-25}},
                   {"d db -> e- mu- e+ mu+ d db",
                    {1.185090557960814e-30, 3.236801386638430e-25, 2.526377384730194e-25}},
               },
               s);
  check_points(phase_space_points_n9,
               {
                   {"d db -> e- mu- e+ mu+ g g g",
                    {3.232867808414190e-33, 1.994261558432558e-29, 2.567350934090230e-29}},
                   {"d db -> e- mu- e+ mu+ g u ub",
                    {1.667694012374644e-34, 6.404168187152420e-31, 1.513319289586505e-29}},
               },
               s);
  check_points(phase_space_points_n10,
               {
                   {"d db -> e- mu- e+ mu+ g g g g",
                    {3.136332315910879e-39, 8.432368450608286e-35}},
                   {"d db -> e- mu- e+ mu+ g g u ub",
                    {2.964008531631327e-40, 2.569408620545449e-35}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE(
    "Di-boson (ZZ -> e+ e- mu+ mu-, full gamma/Z) production events" *
    doctest::test_suite("diboson_az_eemm"))
{
  print_header("2->n di-boson (full gamma/Z) production processes");

  Settings s {zz_settings()};
  // Full neutral current: gamma and Z both active (default) -> the coherently
  // summed gamma/Z with per-current auxiliary photon storage.

  // Reference values: Sherpa (Comix, alphamZsW; COLOR_SCHEME 1 + ALPHAS(MZ)=0.118
  // for the QCD ladder). Later points sit near the Z poles, i.e. in the
  // resonant region rather than on flat massless phase space.
  check_points(phase_space_points_n6,
               {
                   {"d db -> e- mu- e+ mu+",
                    {1.343167533836391e-18, 1.229835979989345e-19, 4.420605043067584e-08, 5.339598610601120e-08}},
               },
               s);
  check_points(phase_space_points_n7,
               {
                   {"d db -> e- mu- e+ mu+ g",
                    {3.268786660132826e-24, 1.034778353443248e-24, 9.282640178055775e-13, 1.627650028992829e-13}},
               },
               s);
  check_points(phase_space_points_n8,
               {
                   {"d db -> e- mu- e+ mu+ g g",
                    {3.934792393807593e-29, 1.530862248933316e-18, 3.280866352846759e-17}},
                   {"d db -> e- mu- e+ mu+ u ub",
                    {1.852850502996181e-29, 4.606602117411472e-19, 7.087312306290711e-19}},
                   {"d db -> e- mu- e+ mu+ d db",
                    {1.792095814374729e-29, 1.833112065853221e-18, 1.058026237605332e-18}},
               },
               s);
  check_points(phase_space_points_n9,
               {
                   {"d db -> e- mu- e+ mu+ g g g",
                    {7.009414759148068e-33, 3.421349160365493e-23, 6.259250932332345e-24}},
                   {"d db -> e- mu- e+ mu+ g u ub",
                    {3.829666425965041e-34, 1.498582874616944e-24, 1.078135028749984e-24}},
               },
               s);
  check_points(phase_space_points_n10,
               {
                   {"d db -> e- mu- e+ mu+ g g g g",
                    {2.173257181828166e-38, 3.890064948003642e-29}},
                   {"d db -> e- mu- e+ mu+ g g u ub",
                    {2.520216034917799e-39, 7.033072774391168e-30}},
               },
               s);

  print_footer();
}

// Same-flavour four-lepton final state (ZZ -> e+ e- e+ e-). Unlike the
// distinct-flavour e+ e- mu+ mu- case, the two e- (and two e+) are identical, so
// the amplitude must include the exchange (crossed) pairing with its relative
// fermion sign (see Permutations::append_full_permutations_for_melia_permuation_
// multi_pair). These points therefore exercise that antisymmetrisation.
//
// Reference values: Sherpa (Comix, alphamZsW; COLOR_SCHEME 1 + ALPHAS(MZ)=0.118
// for the QCD ladder). Pepper reproduces them to ~1e-11.
DOCTEST_TEST_CASE("Di-boson (ZZ -> e+ e- e+ e-, Z-only) production events" *
                  doctest::test_suite("diboson_zz_eeee"))
{
  print_header("2->n same-flavour four-lepton (ZZ, Z-only) processes");

  Settings s {zz_settings()};
  s.sm_params.active_particles[PHOTON] = false;

  check_points(phase_space_points_n6,
               {{"d db -> e- e- e+ e+",
                 {2.347157691185e-19, 6.579306651906e-20, 1.054334120946e-08,
                  1.212812428615e-08}}},
               s);
  check_points(phase_space_points_n7,
               {{"d db -> e- e- e+ e+ g",
                 {8.979083292575e-25, 7.447714881513e-26, 2.337244778525e-13,
                  3.975323533540e-14}}},
               s);
  check_points(phase_space_points_n8,
               {
                   {"d db -> e- e- e+ e+ g g",
                    {1.237525282029e-29, 3.864077939675e-19, 8.151657341007e-18}},
                   {"d db -> e- e- e+ e+ u ub",
                    {1.547097363519e-30, 1.135917096229e-19, 1.757680427613e-19}},
                   {"d db -> e- e- e+ e+ d db",
                    {2.638048119288e-30, 4.658204084441e-19, 2.631023218548e-19}},
               },
               s);
  check_points(phase_space_points_n9,
               {
                   {"d db -> e- e- e+ e+ g g g",
                    {2.161022462015e-33, 8.481578665321e-24, 1.435614053251e-24}},
                   {"d db -> e- e- e+ e+ g u ub",
                    {1.262895115207e-34, 3.736291855852e-25, 2.368667584391e-25}},
               },
               s);
  check_points(phase_space_points_n10,
               {
                   {"d db -> e- e- e+ e+ g g g g",
                    {8.164035731311e-39, 1.008000787017e-29}},
                   {"d db -> e- e- e+ e+ g g u ub",
                    {8.664454030814e-40, 1.860585210077e-30}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE(
    "Di-boson (gamma gamma -> e+ e- e+ e-, photon-only) production events" *
    doctest::test_suite("diboson_aa_eeee"))
{
  print_header("2->n same-flavour four-lepton (photon-only) processes");

  Settings s {zz_settings()};
  s.sm_params.active_particles[Z] = false;

  check_points(phase_space_points_n6,
               {{"d db -> e- e- e+ e+",
                 {2.314661481649e-19, 8.156927586045e-21, 1.220768786764e-14,
                  1.996951639305e-14}}},
               s);
  check_points(phase_space_points_n7,
               {{"d db -> e- e- e+ e+ g",
                 {1.113846469664e-24, 6.166144579431e-27, 4.419224833876e-20,
                  5.495926961612e-20}}},
               s);
  check_points(phase_space_points_n8,
               {
                   {"d db -> e- e- e+ e+ g g",
                    {1.544522345584e-29, 1.495395656929e-25, 2.031170765083e-24}},
                   {"d db -> e- e- e+ e+ u ub",
                    {3.196453167586e-30, 2.971160382947e-25, 7.392199357891e-26}},
                   {"d db -> e- e- e+ e+ d db",
                    {6.099178644937e-30, 8.090622995648e-26, 6.315887794759e-26}},
               },
               s);
  check_points(phase_space_points_n9,
               {
                   {"d db -> e- e- e+ e+ g g g",
                    {3.550416284929e-33, 4.998041331915e-30, 6.497685891620e-30}},
                   {"d db -> e- e- e+ e+ g u ub",
                    {2.140845133578e-34, 1.605309510669e-31, 3.782572880862e-30}},
               },
               s);
  check_points(phase_space_points_n10,
               {
                   {"d db -> e- e- e+ e+ g g g g",
                    {9.615821172174e-39, 2.108533534330e-35}},
                   {"d db -> e- e- e+ e+ g g u ub",
                    {1.060120409214e-39, 6.431015511041e-36}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE(
    "Di-boson (ZZ -> e+ e- e+ e-, full gamma/Z) production events" *
    doctest::test_suite("diboson_az_eeee"))
{
  print_header("2->n same-flavour four-lepton (full gamma/Z) processes");

  Settings s {zz_settings()};
  // Full neutral current: gamma and Z both active (default).

  check_points(phase_space_points_n6,
               {{"d db -> e- e- e+ e+",
                 {1.357446367980e-18, 7.745292849746e-20, 1.105152736903e-08,
                  1.334900538325e-08}}},
               s);
  check_points(phase_space_points_n7,
               {{"d db -> e- e- e+ e+ g",
                 {6.838762028454e-24, 9.807549017007e-26, 2.320659942198e-13,
                  4.069139528950e-14}}},
               s);
  check_points(phase_space_points_n8,
               {
                   {"d db -> e- e- e+ e+ g g",
                    {7.708372957775e-29, 3.827156705640e-19, 8.202164822573e-18}},
                   {"d db -> e- e- e+ e+ u ub",
                    {3.178984658883e-30, 1.151649752361e-19, 1.771827814958e-19}},
                   {"d db -> e- e- e+ e+ d db",
                    {2.321116134304e-29, 4.582787633207e-19, 2.645065567648e-19}},
               },
               s);
  check_points(phase_space_points_n9,
               {
                   {"d db -> e- e- e+ e+ g g g",
                    {4.320770497811e-33, 8.553389759924e-24, 1.564953003262e-24}},
                   {"d db -> e- e- e+ e+ g u ub",
                    {2.478763723301e-34, 3.746463878704e-25, 2.695482276554e-25}},
               },
               s);
  check_points(phase_space_points_n10,
               {
                   {"d db -> e- e- e+ e+ g g g g",
                    {4.277804173696e-38, 9.725150130132e-30}},
                   {"d db -> e- e- e+ e+ g g u ub",
                    {4.640549980895e-39, 1.758270921146e-30}},
               },
               s);

  print_footer();
}

DOCTEST_TEST_CASE(
    "Single lepton pair (photon-only) production events")
{
  print_header("2->n single lepton pair (photon-only) processes");

  // Single charged-lepton pair with the Z disabled, so the pair is attached via
  // the photon only. Uses the same alphamZsW scheme as the di-boson tests (so
  // the couplings match the Sherpa references); this differs from the default
  // single-pair test above, which uses the combined gamma/Z current.
  Settings s {zz_settings()};
  s.sm_params.active_particles[Z] = false;

  // Reference values computed with Sherpa (Comix, alphamZsW, Z disabled ->
  // photon-only).
  const std::vector<std::vector<Vec4>> _phase_space_points_n4 {
      phase_space_points_n4[1]};
  const std::map<std::string, std::vector<double>> me2_results_n4 {
      {"d db -> e- e+", {4.631044612125544e-04}},
  };
  check_points(_phase_space_points_n4, me2_results_n4, s);

  const std::map<std::string, std::vector<double>> me2_results_n5 {
      {"d db -> e- e+ g", {1.385631916534570e-09, 1.758971986742445e-09}},
  };
  check_points(phase_space_points_n5, me2_results_n5, s);

  const std::map<std::string, std::vector<double>> me2_results_n6 {
      {"d db -> e- e+ g g", {3.160121123602431e-13}},
      {"d db -> e- e+ u ub", {4.655818665092368e-15}},
  };
  check_points(phase_space_points_n6, me2_results_n6, s);

  const std::map<std::string, std::vector<double>> me2_results_n7 {
      {"d db -> e- e+ g g g",
       {3.994465261086e-19, 5.025709349280e-22, 1.410495316243e-20,
        9.415963163624e-20}},
      {"d db -> e- e+ g u ub",
       {2.280433898073e-21, 1.967171248420e-22, 2.183378140286e-21,
        1.699580487982e-20}},
  };
  check_points(phase_space_points_n7, me2_results_n7, s);

  const std::map<std::string, std::vector<double>> me2_results_n8 {
      {"d db -> e- e+ g g g g",
       {6.231194998624e-24, 1.592754413383e-24, 3.732116426255e-26}},
      {"d db -> e- e+ g g u ub",
       {4.272670164774e-24, 1.764380433966e-24, 2.715769021999e-27}},
  };
  check_points(phase_space_points_n8, me2_results_n8, s);

  print_footer();
}

DOCTEST_TEST_CASE(
    "Gluon-initiated four-lepton production has no tree diagrams (must vanish)")
{
  // Physics cross-check: for a gluon-initiated final state with only leptons
  // (and gluons), there is no quark line for the neutral bosons to attach to, so
  // there are ZERO tree diagrams and |M|^2 must be exactly zero. This exercises
  // the "no contribution" corner of the di-boson machinery: whatever the phase
  // space point and neutral-current mode, the result must be 0 (not a tiny
  // spurious number). Contrast with the d db-initiated processes above, which
  // are non-zero.
  Settings s {zz_settings()};
  const std::vector<std::pair<std::string, std::vector<Vec4>>> cases {
      {"g g -> e- mu- e+ mu+", phase_space_points_n6[0]},
      {"g g -> e- mu- e+ mu+ g g", phase_space_points_n8[0]},
  };
  for (const auto& proc_momenta : cases) {
    const auto& proc = proc_momenta.first;
    const auto& momenta = proc_momenta.second;
    for (const bool photon_on : {true, false}) {
      s.sm_params.active_particles[Z] = true;
      s.sm_params.active_particles[PHOTON] = photon_on;
      sm_properties::getInstance().configure(s);
      Settings sc {s};
      sc.process_specs = split(proc, ',');
      Generator gen {sc};
      gen.process_group().set_fixed_momenta(momenta);
      const MC_result result = gen.generate_batches();
      DOCTEST_CHECK_MESSAGE(result.mean() == 0.0, proc);
    }
  }
  sm_properties::getInstance().configure(me_settings());
}

DOCTEST_TEST_CASE("Every partonic channel of V + b bbar + 1 jet" *
                  doctest::test_suite("heavy_quark_channels"))
{
  // Every partonic channel of `Z(-> e+ e-) + b bbar + 1 jet` and
  // `W(-> l nu) + b bbar + 1 jet` in the four-flavour scheme, at one point
  // each. Channels that are meant to share a matrix element must come out
  // identical, which is visible directly in the reference values below -- so
  // this catches both a wrong channel list and a wrong grouping of channels
  // onto a common matrix element.
  //
  // Note that only the b is massive here, matching a four-flavour-scheme setup
  // -- unlike `heavy_quark_settings()`, which also gives the charm a mass.
  print_header("Every partonic channel of V + b bbar + 1 jet");

  Settings s {heavy_quark_settings()};
  s.sm_params.masses[CHARM_QUARK] = 0.0;

  const std::vector<std::vector<Vec4>> phase_space_point_zbb1j {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {1009.81319269469, -895.419972590296, -337.27575781649, 322.786028222937},
    {1878.81308093896, -1714.16103581724, -522.101105370517, 564.801710482697},
    {2701.27984100097, -1427.4476464251, -275.388871475409, 2276.71754049139},
    {5597.11156635068, 4177.45329981307, 3405.42342992574, -1509.83736560275},
    {2812.98231901471, -140.424644980427, -2270.65769526332, -1654.46791359427},
  },
  };
  check_points(phase_space_point_zbb1j,
      {
        {"d db -> e- e+ b bb g", {2.062570762615968e-17}},
        {"s sb -> e- e+ b bb g", {2.062570762615968e-17}},
        {"g d -> e- e+ b bb d", {9.262901129642987e-17}},
        {"g s -> e- e+ b bb s", {9.262901129642987e-17}},
        {"g db -> e- e+ b bb db", {9.310040973754944e-17}},
        {"g sb -> e- e+ b bb sb", {9.310040973754944e-17}},
        {"u ub -> e- e+ b bb g", {1.748549577959621e-16}},
        {"c cb -> e- e+ b bb g", {1.748549577959621e-16}},
        {"g u -> e- e+ b bb u", {9.118858958744361e-17}},
        {"g c -> e- e+ b bb c", {9.118858958744361e-17}},
        {"g ub -> e- e+ b bb ub", {7.369885359209868e-17}},
        {"g cb -> e- e+ b bb cb", {7.369885359209868e-17}},
        {"g g -> e- e+ b bb g", {4.637305726962529e-16}},
      }, s);

  const std::vector<std::vector<Vec4>> phase_space_point_wbb1j {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {1009.67779292068, -897.512047358345, -332.743319100935, 321.252632607898},
    {1878.6973237108, -1712.12794703444, -526.652969116683, 566.355168796342},
    {2701.3408995095, -1427.47991191352, -275.395096261632, 2276.7690025563},
    {5597.23808125253, 4177.54772539246, 3405.50040483302, -1509.87149339732},
    {2813.04590260649, -140.427819086159, -2270.70902035377, -1654.50531056321},
  },
  };
  check_points(phase_space_point_wbb1j,
      {
        {"d ub -> e- veb b bb g", {2.79327459543231e-16}},
        {"s cb -> e- veb b bb g", {2.79327459543231e-16}},
        {"g d -> e- veb b bb u", {4.061491980638423e-17}},
        {"g s -> e- veb b bb c", {4.061491980638423e-17}},
        {"u db -> e+ ve b bb g", {3.429559707537722e-16}},
        {"c sb -> e+ ve b bb g", {3.429559707537722e-16}},
        {"g db -> e+ ve b bb ub", {3.360053810461575e-17}},
        {"g sb -> e+ ve b bb cb", {3.360053810461575e-17}},
        {"g u -> e+ ve b bb d", {9.594042160726893e-17}},
        {"g c -> e+ ve b bb s", {9.594042160726893e-17}},
        {"g ub -> e- veb b bb db", {7.653692010975721e-17}},
        {"g cb -> e- veb b bb sb", {7.653692010975721e-17}},
      }, s);
  print_footer();
}

DOCTEST_TEST_CASE("Single-point me2 applies cuts from the first call on")
{
  // The cuts depend on the particle flavors, which used to be unset for the
  // very first single-point call on a fresh generator, such that the cuts
  // were not applied at all for it.
  Settings s {me_settings()};
  s.process_specs = {"g g -> g g g"};
  // the softest jet of this point has a pT of about 1010 GeV
  s.cuts.pT_min = 1200.0;
  std::vector<Pepper::Vec4> point;
  for (size_t i {0}; i < phase_space_points_n5[0].size(); ++i) {
    // the reference points use all-outgoing momenta
    const Pepper::Vec4 p {static_cast<Pepper::Vec4>(phase_space_points_n5[0][i])};
    point.push_back((i < 2) ? -p : p);
  }
  Generator gen {s};
  gen.find_active_helicity_configurations();
  Library_interface lib {gen};
  DOCTEST_CHECK(lib.me2(point) == 0.0);
  DOCTEST_CHECK(lib.me2(point) == 0.0);
}
