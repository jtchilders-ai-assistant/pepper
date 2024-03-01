#include <pepper/pepper.h>
#include <cstdlib>
#include <iostream>

int main(int argc, char* argv[])
{
  using namespace Pepper;
  Initialization_settings pepper_init_settings {argc, argv};
  pepper_init_settings.set_process("g g -> g g");
  initialize(pepper_init_settings);
  std::atexit(finalize);

  return EXIT_SUCCESS;
}
