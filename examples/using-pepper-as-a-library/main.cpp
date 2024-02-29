#include <pepper/pepper.h>
#include <cstdlib>
#include <iostream>

int main(int argc, char* argv[])
{
  Pepper::Initialization_settings pepper_init_settings {argc, argv};
  Pepper::initialize(pepper_init_settings);
  std::atexit(Pepper::finalize);
  std::cout << Pepper::version() << '\n';

  return EXIT_SUCCESS;
}
