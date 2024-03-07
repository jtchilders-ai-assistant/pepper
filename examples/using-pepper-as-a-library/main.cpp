#include <pepper/pepper.h>
#include <pepper/vec4.h>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace Pepper;

const std::vector<std::vector<Vec4>> phase_space_points_n4 {
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {6999.99999999996271,  5889.16289634903751,  1312.21386630352526,  3549.06398214329283},
    {6999.9999999999809,  -5889.16289634900113, -1312.21386630352208, -3549.06398214331102}
  },
  {
    {-7000, 0, 0, -7000},
    {-7000, 0, 0, 7000},
    {7000, -1113.78420770327079, -5691.41954312666257, -3920.10565199290022},
    {7000,  1113.78420770327079,  5691.41954312665803,  3920.10565199290068}
  },
};

int main(int argc, char* argv[])
{
  Initialization_settings pepper_init_settings {argc, argv};
  pepper_init_settings.set_process("g g -> g g");
  initialize(pepper_init_settings);
  std::atexit(finalize);

  for (const auto& momenta : phase_space_points_n4)
    std::cout << "|ME2| = " << me2(momenta) << '\n';

  return EXIT_SUCCESS;
}
