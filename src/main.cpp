#include "cuda_utilities.h"
#include "generator.h"
#include "print.h"
#include "settings.h"
#include "sm.h"
#include "timing.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

int main(int argc, char* argv[])
{
  print_banner();

  Timer timer;

  Settings s;
  s.read(argc, argv);
  Msg::configure(s);
  cuda_set_device(s.device_id);

  // TODO: Can we wrap this somehow into SM_parameters?
  push_particle_properties_to_device();

  SM_parameters sm;
  Process proc {s, sm};
  std::string proc_uid {proc.uid()};
  Generator gen {s, sm, std::move(proc)};

  timer.register_elapsed("Initialisation");

  timer.reset();
  gen.optimise();
  if (!s.unweighting_disabled)
    gen.setup_unweighting();
  timer.register_elapsed("Optimisation");

  timer.reset();
  const MC_result result {gen.generate_batches(s.n_batches)};
  const double event_gen_time {timer.elapsed()};
  const auto event_gen_time_per_event {event_gen_time / (s.n_batches * s.batch_size)};
  Timing::register_duration("Event generation", event_gen_time);
  Timing::register_duration("Event generation (per event)", event_gen_time_per_event);

  INFO("Number of nonzero events after cuts: ", result.n_nonzero_after_cuts);
  INFO("Number of nonzero events: ", result.n_nonzero);
  INFO("Phase-space efficiency: ",
       result.n_nonzero_after_cuts / double(s.n_batches * s.batch_size));
  if (!s.unweighting_disabled) {
    INFO("Unweighting efficiency: ",
         result.n_nonzero / double(result.n_nonzero_after_cuts));
  }
  INFO("Total cross section: ", result.mean, " +- ", result.sigma, " pb");

  // TODO: Refactor this (also see Generator::setup_unweighting)
  if (s.diagnostic_output_enabled) {
    // cd to diagnostics path
    fs::path diagnostics_path {"bg2_diagnostics"};
    if (!fs::exists(diagnostics_path)) {
      fs::create_directory(diagnostics_path);
    }
    fs::current_path(diagnostics_path);
    fs::path process_path {proc_uid};
    if (!fs::exists(process_path)) {
      fs::create_directory(process_path);
    }
    fs::current_path(process_path);
    std::ofstream file {"timers"};
    Timing::print_durations(file);
    fs::current_path(fs::path {"../.."});
  }

  return EXIT_SUCCESS;
}
