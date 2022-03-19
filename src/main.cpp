#include <cstdlib>

#include "event_data.h"
#include "process.h"
#include "settings.h"
#include "src/colour_factors.h"

int main(int argc, char* argv[])
{
  Settings s;
  s.read(argc, argv);
  Process proc {s.process};
  Colour_factors cf {proc, s};
  const int n_currents = (proc.n_ptcl() * (proc.n_ptcl() - 1)) / 2;
  Event_data evt {proc.n_ptcl(), n_currents, s.n_batches};
  return EXIT_SUCCESS;
}
