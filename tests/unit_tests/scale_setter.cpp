// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "pepper/policies.h"

#include "src/event_handle.h"
#include "src/generator.h"
#include "src/scale_setter.h"
#include "src/sm.h"
#include "src/vec4.h"

#include "phase_space_points.h"

#include <stdexcept>
#include <string>
#include <vector>

using Pepper::Helicity_treatment;
using Pepper::Scale_setter_kind;
using Pepper::Scale_setter_spec;

namespace {

// Minimal settings to set up a generator whose event data we can rescale.
Settings scale_test_settings()
{
  Settings s {settings};
  s.helicity_settings.treatment = Helicity_treatment::summed;
  s.batch_size = 1;
  s.mc_targets.n_min_batches = 1;
  s.me2_only = true;
  s.event_output_disabled = true;
  s.phase_space.generator = "Rambo";
  s.phase_space.use_cached_results_if_possible = false;
  s.sm_params.masses[TOP_QUARK] = 173.21;
  s.fixed_alpha_s = 0.118;
  return s;
}

// Evaluate a scale setter on the current host momenta and read mu2 back.
double scale_of(Event_handle& evt, Scale_setter_kind kind, double divisor = 1.0)
{
  evt.h.w(0) = 1.0;  // ensure the event is treated as non-zero
  evt.push_weights_to_device();
  evt.push_momenta_to_device();
  create_scale_setter(Scale_setter_spec {kind, divisor})->fill_scales(evt);
  evt.pull_scales_from_device();
  return evt.h.mu2(0);
}

}  // namespace

// A hand-built point whose scales are integers: four massless legs in the CM
// frame, the leptons back-to-back and the gluons back-to-back.
//   p_T:  e- 30, nueb 30, g 50, g 50, and m_T of the lepton pair = 100
//   H_T'    = 100 + (50 + 50)   = 200
//   H_TM'   = 100 + (50 + 50)   = 200   (the gluons are massless)
//   H_T had = 50 + 50           = 100
//   H_T inc = 30 + 30 + 50 + 50 = 160
//   H_T,M   = 30 + 30 + 50 + 50 = 160
DOCTEST_TEST_CASE("scale setters reproduce hand-computed scales")
{
  const std::vector<Vec4> momenta {
      {-100.0, 0.0, 0.0, -100.0},  // incoming, all-outgoing convention
      {-100.0, 0.0, 0.0, 100.0},
      {50.0, 30.0, 0.0, 40.0},     // e-
      {50.0, -30.0, 0.0, -40.0},   // nueb
      {50.0, 0.0, 50.0, 0.0},      // g
      {50.0, 0.0, -50.0, 0.0},     // g
  };

  Settings s {scale_test_settings()};
  s.process_specs = {"d ub -> e- nueb g g"};
  Generator gen {s};
  gen.process_group().set_fixed_momenta(momenta);
  gen.generate_batches();

  Event_handle evt {gen.event_data()};
  evt.pull_momenta_from_device();

  DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::H_Tp2)
                == doctest::Approx(200.0 * 200.0));
  DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::H_TMp2)
                == doctest::Approx(200.0 * 200.0));
  DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::hadronic_H_T2)
                == doctest::Approx(100.0 * 100.0));
  DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::inclusive_H_T2)
                == doctest::Approx(160.0 * 160.0));
  DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::H_TM2)
                == doctest::Approx(160.0 * 160.0));

  DOCTEST_SUBCASE("the divisor divides mu^2, not the scale")
  {
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::H_TM2, 4.0)
                  == doctest::Approx(160.0 * 160.0 / 4.0));
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::hadronic_H_T2, 2.0)
                  == doctest::Approx(100.0 * 100.0 / 2.0));
  }
}

// Reference scales from Sherpa, which defines them in
// PHASIC++/Scales/Scale_Setter_Base.C and exposes them as SCALES: VAR{...}
// tags registered in PHASIC++/Scales/Tag_Setter.C:
//
//   H_Tp^2          <-> VAR{H_Tp2}   Scale_Setter_Base::HTprime()
//   H_TMp^2         <-> VAR{H_TMp2}  Scale_Setter_Base::HTMprime()
//   hadronic_H_T^2  <-> VAR{hH_T2}   Scale_Setter_Base::hHT()
//   inclusive_H_T^2 <-> VAR{H_T2}    Scale_Setter_Base::HT()
//   H_TM^2          <-> VAR{H_TM2}   Scale_Setter_Base::HTM()
DOCTEST_TEST_CASE("H_T scale setters agree with Sherpa")
{
  struct Reference {
    std::string spec;
    const std::vector<Vec4>& momenta;
    double htp2;
    double htmp2;
    double hadronic_ht2;
    double inclusive_ht2;
    double htm2;
  };

  // Sherpa refuses the primed scales without a lepton pair, but for such a
  // process Pepper's H_T' reduces to the inclusive H_T and its H_TM' to H_TM,
  // so those two columns repeat the unprimed references there.
  const std::vector<Reference> references {
      {"d ub -> e- nueb g", phase_space_points_n5_w_ht_scale[0],
       6.408434777290000e+03, 6.408434777290000e+03,
       9.160065433599999e+02, 6.067490814809999e+03, 6.067490814809999e+03},
      // Enough legs that a scale summing only the first few would show up.
      {"d ub -> e- nueb u u ub ub", phase_space_points_n8_w_ht_scale[0],
       3.897205241759999e+05, 3.897205241759999e+05,
       2.684224290250000e+05, 3.769530212250000e+05, 3.769530212250000e+05},
      // The only massive final state, and so the only row where m_perp and
      // p_perp differ; without it the M variants would be indistinguishable.
      {"g g -> t tb g", phase_space_points_gg_ttg[0],
       8.879481361000000e+07, 8.894602445440002e+07,
       8.879481361000000e+07, 8.879481361000000e+07, 8.894602445440002e+07},
  };

  for (const auto& reference : references) {
    DOCTEST_CAPTURE(reference.spec);

    Settings s {scale_test_settings()};
    s.process_specs = {reference.spec};
    Generator gen {s};
    gen.process_group().set_fixed_momenta(reference.momenta);
    gen.generate_batches();

    Event_handle evt {gen.event_data()};
    evt.pull_momenta_from_device();

    // Sherpa reports the scale to six significant figures.
    const auto close_to = [](double x) {
      return doctest::Approx(x).epsilon(1e-5);
    };

    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::H_Tp2)
                  == close_to(reference.htp2));
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::H_TMp2)
                  == close_to(reference.htmp2));
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::hadronic_H_T2)
                  == close_to(reference.hadronic_ht2));
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::inclusive_H_T2)
                  == close_to(reference.inclusive_ht2));
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::H_TM2)
                  == close_to(reference.htm2));
  }
}

// Sherpa's TTBar_Core_Scale (PHASIC++/Scales/TTBar_Core_Scale.C) on a
// hand-built 2 -> 2 point with m_t = 120: in the CM frame, with sqrt(s) = 400,
// |p_t| = 160. In Sherpa's (and Pepper's) all-outgoing convention, this gives
//   s = 2 p0.p1 = 160000,  t = 2 p0.p2 = -28800,  u = 2 p0.p3 = -131200.
DOCTEST_TEST_CASE("Sherpa_ttbar scale setter")
{
  const std::vector<Vec4> momenta {
      {-200.0, 0.0, 0.0, -200.0},
      {-200.0, 0.0, 0.0, 200.0},
      {200.0, 96.0, 0.0, 128.0},
      {200.0, -96.0, 0.0, -128.0},
  };
  const double abs_t {28800.0};
  const double abs_u {131200.0};

  // The scale setter reads the global top mass, so set it for the duration of
  // the test and restore it afterwards.
  struct Top_mass_guard {
    double old_mass {sm_properties::getInstance().hmass(TOP_QUARK)};
    explicit Top_mass_guard(double m)
    {
      sm_properties::getInstance().set_mass(TOP_QUARK, m);
    }
    ~Top_mass_guard()
    {
      sm_properties::getInstance().set_mass(TOP_QUARK, old_mass);
    }
    Top_mass_guard(const Top_mass_guard&) = delete;
    Top_mass_guard& operator=(const Top_mass_guard&) = delete;
    Top_mass_guard(Top_mass_guard&&) = delete;
    Top_mass_guard& operator=(Top_mass_guard&&) = delete;
  };
  const Top_mass_guard top_mass_guard {120.0};

  const auto make_settings = [](const std::string& spec) {
    Settings s {scale_test_settings()};
    s.sm_params.masses[TOP_QUARK] = 120.0;
    s.process_specs = {spec};
    s.scale2 = Scale_setter_spec {Scale_setter_kind::Sherpa_ttbar, 1.0};
    return s;
  };

  const auto set_r_scale = [](Event_handle& evt, double r) {
    evt.pull_random_numbers_from_device();
    evt.h.r_scale(0) = r;
    evt.push_random_numbers_to_device();
  };

  // Only the canonically ordered processes have cached colour factors, so we
  // generate those and then relabel the flavours to cover the other orderings;
  // the scale setter only looks at the momenta and the flavours.
  const auto generate = [&](const std::string& spec,
                            const std::vector<Vec4>& p) {
    Settings s {make_settings(spec)};
    Generator gen {s};
    gen.process_group().set_fixed_momenta(p);
    gen.generate_batches();
    Event_handle evt {gen.event_data()};
    evt.pull_momenta_from_device();
    return evt;
  };
  const auto relabel = [](Event_handle& evt, std::vector<Ptcl_num> flavs) {
    for (int p {0}; p < 4; ++p)
      evt.h.ptcl(p) = flavs[p];
    evt.push_particles_to_device();
  };
  // Swap the flavours and momenta of the two outgoing particles, which
  // describes the same physical event in the other ordering. (scale_of
  // pushes the momenta to the device.)
  const auto swap_final_state = [](Event_handle& evt) {
    const Ptcl_num f2 {evt.h.ptcl(2)};
    evt.h.ptcl(2) = evt.h.ptcl(3);
    evt.h.ptcl(3) = f2;
    evt.push_particles_to_device();
    const Vec4 p2 {evt.h.p(0, 2)};
    evt.h.set_p(0, 2, evt.h.p(0, 3));
    evt.h.set_p(0, 3, p2);
  };

  DOCTEST_SUBCASE("gg -> ttbar picks t or u by their matrix-element weights")
  {
    Event_handle evt {generate("g g -> t tb", momenta)};

    // M_t = 0.93343 and M_u = 0.10337. Like Sherpa, choose |t| if
    // r (M_t + M_u) <= M_t, i.e. r <= 0.90030.
    set_r_scale(evt, 0.899);
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar)
                  == doctest::Approx(abs_t));
    set_r_scale(evt, 0.901);
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar)
                  == doctest::Approx(abs_u));
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar, 2.0)
                  == doctest::Approx(abs_u / 2.0));

    // The same event as g g -> tb t gives the same scales. (Sherpa would
    // only choose |t| for r <= 0.09970 here, but it never sees this ordering
    // since it sorts the quark before the antiquark.)
    swap_final_state(evt);
    set_r_scale(evt, 0.899);
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar)
                  == doctest::Approx(abs_t));
    set_r_scale(evt, 0.901);
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar)
                  == doctest::Approx(abs_u));
  }

  DOCTEST_SUBCASE("qqbar -> ttbar picks t or u by the colour flow")
  {
    Event_handle evt {generate("u ub -> t tb", momenta)};
    // The flavours are all-outgoing, so the incoming u is the ub of leg 0.
    // |t| connects the incoming quark with the outgoing one.
    struct Case {
      std::vector<Ptcl_num> flavs;
      double expected;
    };
    const Ptcl_num u {UP_QUARK};
    const Ptcl_num t {TOP_QUARK};
    const std::vector<Case> cases {
        {{-u, u, t, -t}, abs_t},  // u ub -> t tb
        {{u, -u, t, -t}, abs_u},  // ub u -> t tb
        {{-u, u, -t, t}, abs_u},  // u ub -> tb t
        {{u, -u, -t, t}, abs_t},  // ub u -> tb t
    };
    for (const auto& [flavs, expected] : cases) {
      DOCTEST_CAPTURE(flavs[0]);
      DOCTEST_CAPTURE(flavs[2]);
      relabel(evt, flavs);
      DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar)
                    == doctest::Approx(expected));
      // The same event with the other final-state ordering
      swap_final_state(evt);
      DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar)
                    == doctest::Approx(expected));
      swap_final_state(evt);
    }

    // Equal flavours fall through to the QCD-like default.
    relabel(evt, {-t, t, t, -t});
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar)
                  == doctest::Approx(
                      scale_of(evt, Scale_setter_kind::Sherpa_default_hh)));
  }

  DOCTEST_SUBCASE("other 2 -> 2 processes use the QCD-like default")
  {
    Event_handle evt {generate("g g -> g g", phase_space_points_n4[0])};
    const double expected {scale_of(evt, Scale_setter_kind::Sherpa_default_hh)};
    DOCTEST_CHECK(expected > 0.0);
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar)
                  == doctest::Approx(expected));
  }

  DOCTEST_SUBCASE("higher multiplicities use s-hat")
  {
    const auto& point = phase_space_points_gg_ttg[0];
    Event_handle evt {generate("g g -> t tb g", point)};
    DOCTEST_CHECK(scale_of(evt, Scale_setter_kind::Sherpa_ttbar)
                  == doctest::Approx((point[0] + point[1]).abs2()));
  }
}

DOCTEST_TEST_CASE("scale setter specs round-trip through their string form")
{
  const std::vector<std::string> specs {
      "m_Z^2",   "m_W^2",    "m_t^2",          "H_Tp^2",
      "H_TMp^2", "H_TM^2",   "hadronic_H_T^2", "inclusive_H_T^2",
      "m_Z^2/2", "H_TM^2/4", "hadronic_H_T^2/2", "Sherpa_default_hh",
      "Sherpa_ttbar",
  };
  for (const auto& spec : specs) {
    DOCTEST_CAPTURE(spec);
    DOCTEST_CHECK_EQ(to_string(Pepper::to_scale_setter_spec(spec)), spec);
  }

  DOCTEST_SUBCASE("a bare H_T^2 keeps its old, hadronic meaning")
  {
    const auto bare {Pepper::to_scale_setter_spec("H_T^2")};
    DOCTEST_CHECK(bare.kind == Scale_setter_kind::hadronic_H_T2);
    DOCTEST_CHECK_EQ(bare.divisor, 1.0);

    const auto divided {Pepper::to_scale_setter_spec("H_T^2/2")};
    DOCTEST_CHECK(divided.kind == Scale_setter_kind::hadronic_H_T2);
    DOCTEST_CHECK_EQ(divided.divisor, 2.0);
  }

  DOCTEST_SUBCASE("a bad divisor is rejected")
  {
    DOCTEST_CHECK_THROWS_AS(Pepper::to_scale_setter_spec("H_TM^2/0"),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(Pepper::to_scale_setter_spec("H_TM^2/-2"),
                            std::invalid_argument);
    DOCTEST_CHECK_THROWS_AS(Pepper::to_scale_setter_spec("H_TM^2/two"),
                            std::invalid_argument);
  }
}
