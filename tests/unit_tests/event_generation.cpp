// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2025 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "src/fill_leading_colour_information.h"
#include "tests.h"

#include "pepper/config.h"

#include "src/generator.h"
#include "src/print.h"
#include "src/process.h"

Settings event_generation_settings()
{
  // Adapt common test settings for event generation tests
  Settings s {settings};
  s.batch_size = 1;
  s.mc_targets.n_min_batches = 1;
  s.process_specs = {"g g -> g g"};
  s.unweighting_disabled = true;
  return s;
}

void run_event_generation_and_colour_balance_test(Settings& s)
{
  Generator gen {s};
  gen.find_active_helicity_configurations();
  gen.generate_batches();

  const Process& proc {gen.process_group()};
  std::vector<int> colours(proc.n_ptcl(), 0);
  std::vector<int> anticolours(proc.n_ptcl(), 0);
  fill_leading_colour_information(gen.event_data(), 0, proc, colours,
                                  anticolours);
  std::map<int, int> n_colours;
  // check that each colour appears once (we are in the large N_C limit)
  for (auto c : colours)
    ++n_colours[c];
  for (auto& [k, v] : n_colours)
    DOCTEST_CHECK(v == 1);
  // check that each colour is paired with its anticolour
  for (auto c : anticolours)
    --n_colours[c];
  for (auto& [k, v] : n_colours)
    DOCTEST_CHECK(v == 0);
}

DOCTEST_TEST_CASE("gggg event generation (debug output and leading colours)")
{
  Settings s {event_generation_settings()};
  s.event_output_path = "gggg_event_generation.debug";
  // we want a non-zero event, otherwise colours are not set for the test
  s.zero_weight_event_output_enabled = false;
  run_event_generation_and_colour_balance_test(s);
}

DOCTEST_TEST_CASE("ggdd event generation (debug output and leading colours)")
{
  Settings s {event_generation_settings()};
  s.event_output_path = "ggdd_event_generation.debug";
  s.process_specs = {"g g -> d d*"};
  // we want a non-zero event, otherwise colours are not set for the test
  s.zero_weight_event_output_enabled = false;
  run_event_generation_and_colour_balance_test(s);
}

DOCTEST_TEST_CASE("Event generation does not reuse the warmup's random numbers")
{
  Settings s {event_generation_settings()};
  s.batch_size = 4;
  Generator gen {s};
  Event_handle& evt {gen.event_data()};
  // the last one, since those for the phase space are remapped in place
  const auto random_number = [&evt] {
    const auto r {Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace {},
                                                      evt.device.r)};
    return r(0, r.extent(1) - 1);
  };

  gen.reset_rng(Rng_stage::warmup);
  gen.fill_random_numbers(evt);
  const double warmup {random_number()};

  gen.generate_batches();
  const double generation {random_number()};
  DOCTEST_CHECK(generation != warmup);

  // but the events do not depend on the random numbers drawn before
  gen.fill_random_numbers(evt);
  gen.generate_batches();
  DOCTEST_CHECK(random_number() == generation);
}

#if HDF5_FOUND
DOCTEST_TEST_CASE("gggg event generation (HDF5 output)")
{
  Settings s {event_generation_settings()};
  s.event_output_path = "gggg_event_generation.hdf5";
  // getting a zero-weight event is fine, but at least print it to the HDF5 file
  s.zero_weight_event_output_enabled = true;
  Generator gen {s};
  gen.find_active_helicity_configurations();
  gen.generate_batches();
}
#endif
