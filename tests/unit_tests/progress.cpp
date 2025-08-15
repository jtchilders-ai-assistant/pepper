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
