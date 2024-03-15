#include <pepper/pepper.h>
#include <iostream>

#include "reference_results.h"
#include "utilities.h"

using namespace Pepper;

int main(int argc, char* argv[])
{
  Initialization_settings pepper_init_settings {argc, argv};
  pepper_init_settings.set_process("g g -> g g");
  initialize(pepper_init_settings);
  std::atexit(finalize);

  bool incorrect_result_found {false};

  for (size_t i {0}; i < phase_space_points.size(); i++) {

    const double result {me2(phase_space_points[i])};
    std::cout << "point " << i << ": |ME2| = " << result << '\n';
    if (!almost_equal(result, me2_results_comix[i], 1e-6)) {
      incorrect_result_found = true;
      std::cerr << "ERROR: Incorrect result.\n";
    }

  }

  if (incorrect_result_found)
    return EXIT_FAILURE;

  return EXIT_SUCCESS;
}
