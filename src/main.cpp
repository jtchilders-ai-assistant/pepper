#include <cstdlib>

#include "generator.h"
#include "settings.h"
#include "print.h"

int main(int argc, char* argv[])
{
  Settings s;
  s.read(argc, argv);
  Msg::configure(s);
  Generator gen {s};
  gen.optimise();
  const MC_result result {gen.generate_batches(s.n_batches)};

  println("efficiency = ",
          result.n_nonzero / double(s.n_batches * s.batch_size));
  println("xs = ", result.mean, " +- ", result.sigma, " pb");

  return EXIT_SUCCESS;
}
