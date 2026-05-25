// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pepper/config.h"

#include "citations.h"
#include "generator.h"
#include "kokkos.h"
#include "mpi.h"
#include "paths.h"
#include "print.h"
#include "run_statistics.h"
#include "settings.h"
#include "settings_reader.h"
#include "signal.h"
#include "sm.h"
#include "system.h"
#include "timing.h"
#include <cstdlib>
#include <fstream>

int run_pepper(int argc, char* argv[]);
void run_generator(Settings&, Settings_reader&);

int main(int argc, char* argv[])
{
  // Set up our own SIGINT handler (because we prefer
  // to write out intermediary optimization results,
  // and to properly close event output files).
  struct sigaction sa {};
  sa.sa_handler = signal_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_RESTART;
  sigaction(SIGINT, &sa, nullptr);

  // Run unchecked if we should not attempt to catch all exceptions.
  if (!should_catch_all_exceptions())
    return run_pepper(argc, argv);

  // Otherwise, we catch all exceptions that come with a description
  // (guaranteed by deriving from std::exception), print it,
  // and exit gracefully.
  try {
    return run_pepper(argc, argv);
  }
  catch (const Interrupted& e) {
    INFO(e.what());
    // There is a Unix convention where the exit code for a signal termination
    // is 128 + signal_number, and SIGINT is signal 2, so 128 + 2 = 130.
    return 130;
  }
  catch (const std::exception& e) {
    ERROR(e.what());
    return 1;
  }
}

int run_pepper(int argc, char* argv[])
{
  Mpi::initialise_and_register_finalise();
  Timing::initialise();
  Timer timer;

  Settings s;
  Settings_reader settings_reader;
  settings_reader.read(s, argc, argv);
  Msg::configure(s);
  Pepper_kokkos::initialise_and_register_finalise(s, argc, argv);
  s.resolve_device_specific_settings();

  if (Mpi::is_main_rank()) {
    Msg::print_banner();
    STATUS("Determine paths ...");
    if (settings_reader.did_read_from_stdin())
      INFO("Runcard: <standard input>");
    else if (!settings_reader.ini_path().empty())
      INFO("Runcard: ", settings_reader.ini_path());
    INFO("Data: ", s.data_path);
    if (s.phase_space.use_cached_results_if_possible)
      INFO("Cache: ", s.phase_space.cache_path);
    else
      INFO("Cache: <disabled>");
    VERBOSE("Done");
    VERBOSE("");
  }

  if (Mpi::is_main_rank() && Msg::verbosity >= Msg::Verbosity::info) {
    STATUS("Prepare parallel execution ...");
    Mpi::print_configuration(std::cerr);
    Pepper_kokkos::print_configuration(std::cerr);
    if (Kokkos::device_id() != -1)
      INFO("Kokkos device: #", Kokkos::device_id());
    VERBOSE("Done");
    VERBOSE("");
  }

  run_generator(s, settings_reader);

  Timing::finalise(timer.elapsed());

  VERBOSE("");
  STATUS("Finalise run ...");
  if (Mpi::is_main_rank()) {
    Citations::register_citation("Pepper v" PROJECT_VERSION,
                                 PEPPER_INSPIRE_TEXKEY);
    std::ofstream citations_file {"pepper_citations.tex"};
    Citations::print_citations(citations_file);
    if (s.diagnostics & Diagnostic::timing) {
      std::ofstream timers_file {Paths::process_diagnostics + "/timers.csv"};
      Timing::print_durations(timers_file);
    }
    if (s.diagnostics != Diagnostic::none) {
      std::ofstream occurrences_file {Paths::process_diagnostics +
                                      "/occurrences.csv"};
      Run_statistics::print_occurrences(occurrences_file);
    }
  }

  INFO("Please cite the references listed in \"pepper_citations.tex\".");
  VERBOSE("Done");
  VERBOSE("");

  return EXIT_SUCCESS;
}

void run_generator(Settings& s, Settings_reader& settings_reader)
{
  STATUS("Initialise processes and event generation ...");
  if (s.process_specs.size() == 1) {
    INFO("Process: \"", s.process_specs[0], "\" at √s = ", s.e_cms, " GeV");
  }
  else {
    INFO("Processes: ", s.process_specs);
    INFO("Centre-of-mass energy: √s = ", s.e_cms, " GeV");
  }
  if (Mpi::n_ranks() > 1)
    INFO("Seed offsets: ", s.seed_offset, "...",
         s.seed_offset + Mpi::n_ranks());
  else
    INFO("Seed offset: ", s.seed_offset);
  Timer timer;

  validate_and_sync_particle_properties_with_pdf_info(s);

  // Configure Standard Model properties based on input settings
  sm_properties::getInstance().configure(s);

  Generator gen {s};

  using namespace Timing; // for the Task enum

  timer.register_elapsed({Task::Initialisation});
  VERBOSE("Done");

  timer.reset();
  gen.find_active_helicity_configurations();

  // Persist the resolved runcard as soon as process setup is complete.
  // This lets users inspect the resolved settings
  // even when the run is interrupted (e.g. by init_only
  // or if the user decides to interrupt a longer run).
  if (Mpi::is_main_rank())
    settings_reader.write_resolved_settings();

  if (s.init_only) {
    INFO("`main.init_only` is set, skipping optimisation and event generation.");
    return;
  }

  gen.optimise_event_generation();
  timer.register_elapsed({Task::Optimisation});
  timer.reset();
  if (!s.unweighting_disabled)
    gen.setup_and_optimise_event_unweighting();
  timer.register_elapsed({Task::Unweighting_setup});

  timer.reset();
  const MC_result result {gen.generate_batches()};
#if PEPPER_TIMING_ENABLED
  if (result.n_trials > 0) {
    const double event_gen_time {timer.elapsed()};
    register_duration({Task::Event_generation}, event_gen_time);
  }
#endif
}
