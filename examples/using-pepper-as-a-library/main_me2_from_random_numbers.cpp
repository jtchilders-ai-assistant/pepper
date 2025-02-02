#include <pepper/pepper.h>

#include <iostream>

#include "pepper/process.h"
#include "utilities.h"

int main(int argc, char* argv[])
{
  // initialize Pepper and register its finalization
  Pepper::initialize(argc, argv);
  std::atexit(Pepper::finalize);

  Pepper::Process proc {"g g -> g g"};

  // Define input data (random numbers) and the corresponding reference results
  // for the phase-space weight, the squared helicity- and colour-summed matrix
  // element, and the resulting cross section. This data has been generated
  // using the me2_from_random_numbers_reference.ini runcard.
  //
  // NOTE: The random numbers are here used by the default phase-space
  // generator, i.e. the internal Basic Chili implementation, which maps the
  // random numbers to a phase-space point, and calculates the corresponding
  // weight (i.e. the Jacobian for the transformation); since the API as used
  // here does not do any optimization, there is no VEGAS remapping involved.
  //
  const std::vector<double> random_numbers {0.786820954868, 0.250480340688,
                                            0.710671228979, 0.946667800961};
  const double reference_weight {0.00101386833847};
  const double reference_me2 = {7133866.59027};
  const double reference_xs {reference_weight * reference_me2};

  // define how the random numbers should be used by Pepper; here, the random
  // numbers are to be used for the phase space only
  std::vector<Pepper::Random_number_sets> sets {
      Pepper::Random_number_sets::phase_space};

  // now calculate the cross section
  const double result {proc.me2(sets, random_numbers)};
  std::cout << "|ME|^2 = " << result << '\n';

  // compare against reference result
  if (!almost_equal(result, reference_xs, 1e-6)) {
    std::cerr << "ERROR: Incorrect result.\n";
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
