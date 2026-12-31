// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "pepper/config.h"

#include "src/generator.h"

#include "HepMC3/GenEvent.h"
#include "HepMC3/GenParticle.h"
#include "HepMC3/GenPdfInfo.h"
#include "HepMC3/GenVertex.h"
#include "HepMC3/LHEF.h"
#include "HepMC3/ReaderAscii.h"

#include <string>
#include <vector>

// LHAPDF-Kokkos builds do not support the dummy PDF used here.
#if !KOKKOS_LHAPDF_FOUND
namespace {

// One incoming parton, with its color flow
struct Parton {
  int id;
  double pz;
  int colour;
  int anticolour;
};

void generate_events(const std::string& process_spec,
                     const std::string& filename, bool independent_events)
{
  Settings s {settings};
  s.independent_events_enabled = independent_events;
  // The batches need to be large enough to contain both zero and non-zero
  // events, such that the latter are moved when the former are removed.
  s.batch_size = 100;
  s.mc_targets.n_min_batches = 5;
  s.process_specs = {process_spec};
  s.unweighting_disabled = true;
  s.zero_weight_event_output_enabled = false;
  s.scale2 = {Pepper::Scale_setter_kind::hadronic_H_T2};
  // The dummy PDF gives x*f(x) = x, which we can check below.
  s.pdf_disabled = false;
  s.pdfset = "dummy";
  s.fixed_alpha_s = 0.118;
  s.leading_colour_flow_output_enabled = true;
  s.event_output_path = filename;
  // The LHEF header needs the cross section from the warmup, which can be short.
  s.phase_space.use_cached_results_if_possible = false;
  s.phase_space.optimisation = {1, 1000, 1.0};
  s.phase_space.integration = {1, 1000, 1.0};
  Generator gen {s};
  gen.find_active_helicity_configurations();
  gen.optimise_event_generation();
  gen.generate_batches();
}

// Check the beams and the PDF information in the HepMC3 output, and return the
// incoming partons of all events, in the order of the beams.
std::vector<Parton> check_beams_and_pdf_info(const std::string& process_spec,
                                             const std::string& filename,
                                             bool independent_events)
{
  generate_events(process_spec, filename, independent_events);
  std::vector<Parton> all_partons;

  HepMC3::ReaderAscii reader {filename};
  int n_events {0};
  int n_mirrored {0};
  while (true) {
    HepMC3::GenEvent evt;
    reader.read_event(evt);
    if (reader.failed())
      break;
    ++n_events;

    const auto info = evt.pdf_info();
    DOCTEST_REQUIRE(info);

    // the scale is given in GeV, i.e. it must not be squared
    double h_t {0.0};
    for (const auto& ptcl : evt.particles()) {
      if (ptcl->status() == 1)
        h_t += ptcl->momentum().pt();
    }
    DOCTEST_CHECK(info->scale == doctest::Approx(h_t));

    // the partons entering the hard scattering, in the order of the beams; the
    // first beam moves in the positive z direction
    const auto beams = evt.beams();
    DOCTEST_REQUIRE(beams.size() == 2);
    DOCTEST_CHECK(beams[0]->momentum().pz() > 0.0);
    DOCTEST_CHECK(beams[1]->momentum().pz() < 0.0);
    for (int p {0}; p < 2; ++p) {
      const auto partons = beams[p]->end_vertex()->particles_out();
      DOCTEST_REQUIRE(partons.size() == 1);
      DOCTEST_CHECK(partons[0]->momentum().pz() * beams[p]->momentum().pz() >
                    0.0);
      const double x {partons[0]->momentum().e() / beams[p]->momentum().e()};
      DOCTEST_CHECK(info->parton_id[p] == partons[0]->pid());
      DOCTEST_CHECK(info->x[p] == doctest::Approx(x));
      DOCTEST_CHECK(info->xf[p] == doctest::Approx(x));
      const auto colour =
          partons[0]->attribute<HepMC3::IntAttribute>("flow1");
      const auto anticolour =
          partons[0]->attribute<HepMC3::IntAttribute>("flow2");
      DOCTEST_REQUIRE(colour);
      DOCTEST_REQUIRE(anticolour);
      all_partons.push_back({partons[0]->pid(), partons[0]->momentum().pz(),
                             colour->value(), anticolour->value()});
    }
    if (info->parton_id[0] < info->parton_id[1])
      ++n_mirrored;
  }
  DOCTEST_CHECK(n_events > 10);
  DOCTEST_CHECK(n_events < 500);

  // Pepper mirrors half of the events if the incoming partons differ
  if (process_spec[0] == 'd') {
    DOCTEST_CHECK(n_mirrored > 0);
    DOCTEST_CHECK(n_mirrored < n_events);
  }
  return all_partons;
}

// Check that the first two particles in the LHEF output are the given incoming
// partons, in the same order.
void check_lhef_partons(const std::string& process_spec,
                        const std::string& filename,
                        const std::vector<Parton>& partons,
                        bool independent_events)
{
  generate_events(process_spec, filename, independent_events);
  LHEF::Reader reader {filename};
  size_t n {0};
  while (reader.readEvent()) {
    const auto& evt = reader.hepeup;
    DOCTEST_REQUIRE(n + 2 <= partons.size());
    for (int p {0}; p < 2; ++p, ++n) {
      DOCTEST_CHECK(evt.ISTUP[p] == -1);
      DOCTEST_CHECK(evt.IDUP[p] == partons[n].id);
      DOCTEST_CHECK(evt.PUP[p][2] == doctest::Approx(partons[n].pz));
      DOCTEST_CHECK(evt.ICOLUP[p].first == partons[n].colour);
      DOCTEST_CHECK(evt.ICOLUP[p].second == partons[n].anticolour);
    }
  }
  DOCTEST_CHECK(n == partons.size());
}

} // namespace

DOCTEST_TEST_CASE("HepMC3 and LHEF output attach the incoming partons to the "
                  "right beams")
{
  for (const bool independent_events : {false, true}) {
    DOCTEST_CAPTURE(independent_events);
    // identical and different incoming partons
    for (const std::string spec : {"g g -> g g g", "d db -> g g g"}) {
      DOCTEST_CAPTURE(spec);
      const auto partons =
          check_beams_and_pdf_info(spec, "beams.hepmc3", independent_events);
      check_lhef_partons(spec, "beams.lhef", partons, independent_events);
    }
  }
}
#endif
