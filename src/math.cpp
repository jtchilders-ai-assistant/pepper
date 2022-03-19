#include "math.h"
#include <cassert>

int factorial(int n) noexcept
{
  assert(n >= 0);
  int ret {1};
  for (int i {1}; i < n + 1; ++i)
    ret *= i;
  return ret;
}

// Depth-first search to find all ways to arrange n_stars Stars and n_bars Bars
// (both being indistinguishable).
void generate_stars_bars_arrangements(int n_stars, int n_bars,
                                      Stars_and_bars_vec& arrs,
                                      Stars_and_bars start)
{
  if (int(start.size()) == n_stars + n_bars) {
    // all positions are occupied
    const int n_selected_stars =
        std::count(start.cbegin(), start.cend(), Star_or_bar::Star);
    if (n_selected_stars == n_stars) {
      // we have the right number of stars, store this result
      arrs.push_back(start);
      return;
    }
  }
  else {
    start.push_back(Star_or_bar::Star); // search on with a star
    generate_stars_bars_arrangements(n_stars, n_bars, arrs, start);
    start.back() = Star_or_bar::Bar; // search on with a bar
    generate_stars_bars_arrangements(n_stars, n_bars, arrs, start);
  }
}
