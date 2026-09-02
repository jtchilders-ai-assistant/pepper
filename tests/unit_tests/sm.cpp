// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2026 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/sm.h"

DOCTEST_TEST_CASE("Particle names are parsed case-insensitively")
{
  DOCTEST_CHECK_EQ(particle_from_string("a"), PHOTON);
  DOCTEST_CHECK_EQ(particle_from_string("A"), PHOTON);
  DOCTEST_CHECK_EQ(particle_from_string("z"), Z);
  DOCTEST_CHECK_EQ(particle_from_string("Z"), Z);
  DOCTEST_CHECK_EQ(particle_from_string("g"), GLUON);
  DOCTEST_CHECK_EQ(particle_from_string("G"), GLUON);
  DOCTEST_CHECK_EQ(particle_from_string("db"), -DOWN_QUARK);
  DOCTEST_CHECK_EQ(particle_from_string("Db"), -DOWN_QUARK);
  DOCTEST_CHECK_EQ(particle_from_string("e+"), -ELECTRON);
  DOCTEST_CHECK_EQ(particle_from_string("E+"), -ELECTRON);
  DOCTEST_CHECK_EQ(particle_from_string("vmu"), MUON_NEUTRINO);
  DOCTEST_CHECK_EQ(particle_from_string("VMu"), MUON_NEUTRINO);
}

DOCTEST_TEST_CASE("Particle names round-trip through their string form")
{
  for (const Ptcl_num p :
       {GLUON, PHOTON, Z, DOWN_QUARK, -DOWN_QUARK, TOP_QUARK, ELECTRON,
        -ELECTRON, MUON, TAUON, ELECTRON_NEUTRINO, MUON_NEUTRINO,
        TAU_NEUTRINO}) {
    DOCTEST_CHECK_EQ(particle_from_string(string_from_particle(p)), p);
  }
}

DOCTEST_TEST_CASE("Standard model electron and positron charges")
{
  const auto& smprops = sm_properties::getInstance();
  DOCTEST_CHECK(smprops.hcharge(ELECTRON) == -1);
  DOCTEST_CHECK(smprops.hcharge(-ELECTRON) == 1);
  DOCTEST_CHECK(smprops.hcharge(antiparticle(ELECTRON)) == 1);
}

DOCTEST_TEST_CASE("Standard model same-generation leptons")
{
  // same flavour (Z, photon), for either charge assignment
  DOCTEST_CHECK(are_same_generation_leptons(ELECTRON, -ELECTRON));
  DOCTEST_CHECK(are_same_generation_leptons(MUON, -MUON));
  DOCTEST_CHECK(are_same_generation_leptons(ELECTRON_NEUTRINO,
                                            -ELECTRON_NEUTRINO));

  // charged lepton together with its neutrino partner (W)
  DOCTEST_CHECK(are_same_generation_leptons(ELECTRON, -ELECTRON_NEUTRINO));
  DOCTEST_CHECK(are_same_generation_leptons(ELECTRON_NEUTRINO, -ELECTRON));
  DOCTEST_CHECK(are_same_generation_leptons(MUON, -MUON_NEUTRINO));
  DOCTEST_CHECK(are_same_generation_leptons(TAUON, -TAU_NEUTRINO));

  // different generations do not pair up
  DOCTEST_CHECK(!are_same_generation_leptons(ELECTRON, -MUON));
  DOCTEST_CHECK(!are_same_generation_leptons(ELECTRON, -MUON_NEUTRINO));
  DOCTEST_CHECK(!are_same_generation_leptons(MUON, -TAU_NEUTRINO));

  // non-leptons never pair up
  DOCTEST_CHECK(!are_same_generation_leptons(ELECTRON, GLUON));
  DOCTEST_CHECK(!are_same_generation_leptons(UP_QUARK, -DOWN_QUARK));
  DOCTEST_CHECK(!are_same_generation_leptons(PHOTON, Z));
}

DOCTEST_TEST_CASE("Standard model top-quark mass modification")
{
  auto& smprops = sm_properties::getInstance();
  const double m {smprops.hmass(TOP_QUARK)};
  smprops.set_mass(TOP_QUARK, 190.0);
  DOCTEST_CHECK(smprops.hmass(TOP_QUARK) == 190.0);
  smprops.set_mass(TOP_QUARK, m);
}

DOCTEST_TEST_CASE("Standard model electroweak scheme")
{
  auto _s {settings};
  auto& smprops = sm_properties::getInstance();

  _s.sm_params.ew_scheme = Electroweak_scheme::none;
  _s.sm_params.alpha_em = 0.3;
  _s.sm_params.sin2_theta_w = 0.4;
  smprops.configure(_s);
  DOCTEST_CHECK(smprops.halpha_em() == 0.3);
  DOCTEST_CHECK(smprops.hsin2_theta_w() == 0.4);
  DOCTEST_CHECK(smprops.hcos2_theta_w() == 1 - 0.4);

  _s.sm_params.ew_scheme = Electroweak_scheme::gmu;
  _s.sm_params.gmu_cms_alpha_qed_convention =
      Gmu_cms_alpha_qed_convention::sherpa2;
  _s.sm_params.masses[Z] = 100;
  _s.sm_params.decay_widths[Z] = 5;
  _s.sm_params.GF = 1.0e-5;
  smprops.configure(_s);
  DOCTEST_CHECK(smprops.halpha_em() == doctest::Approx(1.0 / 97.1499462283));
  DOCTEST_CHECK(smprops.hsin2_theta_w().real() == doctest::Approx(0.354696942469));
  DOCTEST_CHECK(smprops.hsin2_theta_w().imag() == doctest::Approx(-0.0155061313766));
  DOCTEST_CHECK(smprops.hcos2_theta_w().real() == doctest::Approx(0.645303057531));
  DOCTEST_CHECK(smprops.hcos2_theta_w().imag() == doctest::Approx(0.0155061313766));

  _s.sm_params.ew_scheme = Electroweak_scheme::alpha_mz_sinthetaw;
  _s.sm_params.masses[Z] = 100;
  _s.sm_params.decay_widths[Z] = 5;
  _s.sm_params.alpha_em = 1.0 / 100.0;
  _s.sm_params.sin2_theta_w = 0.4;
  smprops.configure(_s);
  DOCTEST_CHECK(smprops.halpha_em() == doctest::Approx(1.0 / 100.0));
  DOCTEST_CHECK(smprops.hsin2_theta_w() == 0.4);
  DOCTEST_CHECK(smprops.hcos2_theta_w() == 1 - 0.4);
  DOCTEST_CHECK(smprops.hmass(W) == doctest::Approx(77.4596669241));
  DOCTEST_CHECK(smprops.hwidth(W) == doctest::Approx(3.87298334621));

  // Reset
  smprops.configure(settings);
}
