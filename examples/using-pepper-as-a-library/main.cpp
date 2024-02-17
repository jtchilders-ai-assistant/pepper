#include <pepper/config.h>
#include <cstdlib>
#include <iostream>

int main(int argc, char* argv[])
{
  (void)argc;
  (void)argv;
  std::cout << "Using Pepper v" << PROJECT_VERSION
            << ", please cite " << PEPPER_INSPIRE_TEXKEY << '\n';

  return EXIT_SUCCESS;
}
