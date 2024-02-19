#include <pepper/pepper.h>
#include <cstdlib>
#include <iostream>

int main(int argc, char* argv[])
{
  (void)argc;
  (void)argv;
  std::cout << Pepper::version() << '\n';

  return EXIT_SUCCESS;
}
