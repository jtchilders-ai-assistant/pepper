#include <cstdlib>

#include "generator.h"
#include "settings.h"

int main(int argc, char* argv[])
{
  Settings s;
  s.read(argc, argv);
  Generator gen {s};
  gen.generate_batches(s.n_batches);
  return EXIT_SUCCESS;
}
