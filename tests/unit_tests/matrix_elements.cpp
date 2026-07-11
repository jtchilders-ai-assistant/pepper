// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "pepper/config.h"

#include "src/cuts.h"
#include "src/event_data.h"
#include "src/flavour_process.h"
#include "src/generator.h"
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
  s.scale2_kind = Pepper::Scale_setter_kind::m_Z2;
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
  // all reference points.
  const int max_points {
      std::stoi(get_environment_variable("PEPPER_TEST_MAX_POINTS", "-1"))};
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

  const std::vector<std::vector<Vec4>> phase_space_points_gg_ttg {
    {
      {-7000,0,0,-7000},
      {-7000,0,0,7000},
      {6300.09060088,-1192.20057852,-3879.21969554,4815.75043057},
      {3710.52222152,2447.42088803,2458.31931035,-1305.66864766},
      {3989.38717759,-1255.22030951,1420.90038519,-3510.0817829},
    },
  };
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
  s.scale2_kind = Pepper::Scale_setter_kind::H_Tp2;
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
  s.scale2_kind = Pepper::Scale_setter_kind::m_Z2;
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
  s.scale2_kind = Pepper::Scale_setter_kind::H_Tp2_over_2;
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
  s.scale2_kind = Pepper::Scale_setter_kind::m_Z2;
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

DOCTEST_TEST_CASE("Di-boson (ZZ -> e+ e- mu+ mu-, Z-only) production events" *
                  doctest::test_suite("diboson_zz_eemm"))
{
  print_header("2->n di-boson (ZZ, Z-only) production processes");

  Settings s {zz_settings()};
  // Z-only: disable the photon so the neutral current is Z exclusively.
  s.sm_params.active_particles[PHOTON] = false;

  // Reference values: Sherpa (Comix, alphamZsW; COLOR_SCHEME 1 + ALPHAS(MZ)=0.118
  // for the QCD ladder). Later points sit near the Z poles
  // (examples/sherpa-zz-xcheck, xcheck.zz_point). Refs by gen_refs.py.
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
  // for the QCD ladder). Later points sit near the Z poles
  // (examples/sherpa-zz-xcheck, xcheck.zz_point). Refs by gen_refs.py.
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
  // for the QCD ladder). Later points sit near the Z poles
  // (examples/sherpa-zz-xcheck, xcheck.zz_point). Refs by gen_refs.py.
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
// for the QCD ladder), generated with examples/sherpa-zz-xcheck/gen_refs.py (the
// eeee rows were added to its process list). Pepper reproduces them to ~1e-11.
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
