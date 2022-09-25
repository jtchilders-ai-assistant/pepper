#include <cstdlib>

#include "cuda_utilities.h"
#include "generator.h"
#include "print.h"
#include "settings.h"
#include "sm.h"

int main(int argc, char* argv[])
{
  Settings s;
  s.read(argc, argv);
  Msg::configure(s);
  cuda_set_device(s.device_id);

  // TODO: Can we wrap this somehow into SM_parameters?
  push_particle_properties_to_device();

  SM_parameters sm;
  Process proc {s, sm};
  Generator gen {s, sm, std::move(proc)};

  gen.optimise();
  const MC_result result {gen.generate_batches(s.n_batches)};

  INFO("Number of nonzero events: ", result.n_nonzero);
  INFO("Efficiency: ", result.n_nonzero / double(s.n_batches * s.batch_size));
  INFO("Total cross section: ", result.mean, " +- ", result.sigma, " pb");

  return EXIT_SUCCESS;
}
