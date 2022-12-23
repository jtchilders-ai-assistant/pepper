#include "cuda_utilities.h"
#include "generator.h"
#include "print.h"
#include "settings.h"
#include "sm.h"
#include <chrono>
#include <cstdlib>

int main(int argc, char* argv[])
{
  print_banner();

  auto t0 = std::chrono::high_resolution_clock::now();

  Settings s;
  s.read(argc, argv);
  Msg::configure(s);
  cuda_set_device(s.device_id);

  // TODO: Can we wrap this somehow into SM_parameters?
  push_particle_properties_to_device();

  SM_parameters sm;
  Process proc {s, sm};
  Generator gen {s, sm, std::move(proc)};

  auto t1 = std::chrono::high_resolution_clock::now();
  auto dt =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  INFO("Initialisation duration: ", dt * 1e-6, " s");

  t0 = std::chrono::high_resolution_clock::now();
  gen.optimise();
  if (!s.unweighting_disabled)
    gen.setup_unweighting();
  t1 = std::chrono::high_resolution_clock::now();
  dt = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  INFO("Optimisation duration: ", dt * 1e-6, " s");

  t0 = std::chrono::high_resolution_clock::now();
  const MC_result result {gen.generate_batches(s.n_batches)};
  t1 = std::chrono::high_resolution_clock::now();
  dt = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  const auto t_per_event {dt * 1e-6 / (s.n_batches * s.batch_size)};
  INFO("Event generation duration: ", dt * 1e-6, " s (", t_per_event, " s/evt)");

  INFO("Number of nonzero events after cuts: ", result.n_nonzero_after_cuts);
  INFO("Number of nonzero events: ", result.n_nonzero);
  INFO("Phase-space efficiency: ",
       result.n_nonzero_after_cuts / double(s.n_batches * s.batch_size));
  if (!s.unweighting_disabled) {
    INFO("Unweighting efficiency: ",
         result.n_nonzero / double(result.n_nonzero_after_cuts));
  }
  INFO("Total cross section: ", result.mean, " +- ", result.sigma, " pb");

  return EXIT_SUCCESS;
}
