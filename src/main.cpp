#include "cuda_utilities.h"
#include "generator.h"
#include "mpi.h"
#include "paths.h"
#include "print.h"
#include "run_statistics.h"
#include "settings.h"
#include "sm.h"
#include "timing.h"
#include <cstdlib>
#include <fstream>

using namespace Timing;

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

  timer.register_elapsed({Task::Initialisation});
  VERBOSE("Done");

  timer.reset();
  gen.optimise();
  timer.register_elapsed({Task::Optimisation});
  timer.reset();
  if (!s.unweighting_disabled)
    gen.setup_and_optimise_event_unweighting();
  timer.register_elapsed({Task::Unweighting_setup});

  timer.reset();
  gen.generate_batches(s.n_batches);
#if PEPPER_TIMING_ENABLED
  const double event_gen_time {timer.elapsed()};
  const auto event_gen_time_per_event {event_gen_time / (s.n_batches * s.batch_size)};
  register_duration({Task::Event_generation}, event_gen_time);
  INFO("Time per event: ", event_gen_time_per_event, "s (",
       3600.0 / event_gen_time_per_event, " events per hour)");
#endif
}

int main(int argc, char* argv[])
{
  Mpi::initialise();
  Timing::initialise();
  Timer timer;

  Settings s;
  s.read(argc, argv);
  Msg::configure(s);
  cuda_set_device(s.device_id);

  if (Mpi::is_main_rank())
    Msg::print_banner();

#if MPI_FOUND || CUDA_FOUND
  STATUS("Prepare parallel execution ...");
#if MPI_FOUND
  if (Mpi::n_ranks() > 1)
    INFO(Mpi::n_ranks(), " MPI ranks join the swarm");
#endif
#if CUDA_FOUND
  INFO("CUDA device #", s.device_id, " joins the swarm");
#endif
  VERBOSE("Done");
#endif

  run_generator(s);

  Timing::finalise(timer.elapsed());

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
