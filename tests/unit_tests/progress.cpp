// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "tests.h"

#include "src/print.h"
#include "src/progress.h"

#include <thread>

DOCTEST_TEST_CASE("live update interval")
{
  using namespace Progress;
  using namespace std::chrono_literals;
  const Time_unit spacing {10s};
  // fast batches lead to an update roughly every ten seconds
  DOCTEST_CHECK_EQ(live_update_interval(Time_unit {5ms}, spacing), 2000);
  DOCTEST_CHECK_EQ(live_update_interval(Time_unit {1s}, spacing), 10);
  // slow batches always trigger an update
  DOCTEST_CHECK_EQ(live_update_interval(Time_unit {10s}, spacing), 1);
  DOCTEST_CHECK_EQ(live_update_interval(Time_unit {1min}, spacing), 1);
  // guard against an unmeasurably fast first batch
  DOCTEST_CHECK_GT(live_update_interval(Time_unit {0}, spacing), 0);
}

DOCTEST_TEST_CASE("live updates during optimisation steps")
{
  using namespace Progress;

  MC_result res;
  res.sum = 100.0;
  res.sum2 = 400.0;
  res.n_trials = 100;
  res.n_nonzero = 50;

  Optimisation_observer obs {15, 1.0};
  // update for every batch, regardless of how fast batches are
  obs.set_live_update_spacing(Time_unit {0});

  // exercise the live-update path with terminal escape codes (each line
  // erases the previous one) and without (lines are simply accumulated)
  Msg::enable_colours();
  obs.start_step();
  for (int batch {1}; batch <= 12; ++batch)
    obs.print_live_info(res, 1, 4L * batch, 100, false);
  obs.print_info(res, 1);
  Msg::disable_colours();
  obs.start_step();
  obs.print_live_info(res, 2, 4, 100, true);
  obs.print_info(res, 2);
}

DOCTEST_TEST_CASE("gggg event")
{
  using namespace Progress;

  auto wait = []() {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  };

  MC_result res;
  Event_generation_observer evt_gen_obs {100, 1.0};

  wait();
  evt_gen_obs.print_info(res, 1);
  evt_gen_obs.print_info(res, 2);
  const double elapsed_2 {evt_gen_obs.elapsed_s()};
  DOCTEST_CHECK_GT(elapsed_2, 0.0);
  wait();
  Msg::enable_colours();
  evt_gen_obs.print_info(res, 10);
  evt_gen_obs.print_info(res, 20);
  evt_gen_obs.print_info(res, 21);
  const double elapsed_20 {evt_gen_obs.elapsed_s()};
  DOCTEST_CHECK_GT(elapsed_20, elapsed_2);
  wait();
  Msg::disable_colours();
  evt_gen_obs.print_info(res, 21, 20);
  evt_gen_obs.reset();
  evt_gen_obs.print_info(res, 21, 20);
  DOCTEST_CHECK_LT(evt_gen_obs.elapsed_s(), elapsed_20);
}
