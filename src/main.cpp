
#include "generator.h"
#include "mpi.h"
#include "paths.h"
#include "print.h"
#include "run_statistics.h"
#include "settings.h"
#include "sm.h"
#include "timing.h"
#include "Kokkos_Core.hpp"
#include <cstdlib>
#include <fstream>

void run_generator(Settings& s)
{
  STATUS("Initialise processes and event generation ...");
  if (s.process_file != "")
    INFO("Process file: ", s.process_file);
  else
    INFO("Process: ", s.process_specs);
  Timer timer;

  // TODO: Can we wrap this somehow into SM_parameters?
  push_particle_properties_to_device();

  SM_parameters sm;
  Generator gen {s, sm};

  timer.register_elapsed("Initialisation");
  VERBOSE("Done");

  timer.reset();
  gen.optimise();
  timer.register_elapsed("Optimisation");
  timer.reset();
  if (!s.unweighting_disabled)
    gen.setup_and_optimise_event_unweighting();
  timer.register_elapsed("Unweighting setup");

  timer.reset();
  gen.generate_batches(s.n_batches);
  const double event_gen_time {timer.elapsed()};
  INFO("n_batches: ",s.n_batches);
  INFO("batch_size: ",s.batch_size);
  INFO("n_batches*batch_size: ",s.n_batches*s.batch_size);
  INFO("event_gen_time: ",event_gen_time);
  const auto event_gen_time_per_event {event_gen_time / (s.n_batches * s.batch_size)};
  Timing::register_duration("Event generation", event_gen_time);
  Timing::register_duration("Event generation (per event)", event_gen_time_per_event);
}

int main(int argc, char* argv[])
{
  Kokkos::ScopeGuard kokkos(argc, argv);
  Mpi::initialise();

  Settings s;
  s.read(argc, argv);
  Msg::configure(s);

  if (Mpi::is_main_rank())
    Msg::print_banner();

  STATUS("Prepare parallel execution ...");
  if (Mpi::n_ranks() > 1)
    INFO(Mpi::n_ranks(), " MPI ranks join the swarm");
  VERBOSE("Done");

  run_generator(s);

  if (Mpi::is_main_rank() && Msg::verbosity >= Msg::Verbosity::info)
    Run_statistics::print_occurrences(std::cerr);
  if (Mpi::is_main_rank() && s.diagnostic_output_enabled) {
    s.write_resolved_settings();
    std::ofstream file {Paths::diagnostics + "/timers.csv"};
    Timing::print_durations(file);
  }

  Mpi::finalise();

  return EXIT_SUCCESS;
}
