#ifndef MATH_H
#define MATH_H

#include <vector>

int factorial(int n) noexcept;

// Generate all ways to put n indistinguishable balls into k
// distinguishable bins, or equivalently, orderings of n stars and k-1 bars,
// cf. https://en.wikipedia.org/wiki/Stars_and_bars_(combinatorics) and
// "Theorem two" therein
// Note that the number of arrangements is binom(n+k-1, k-1)
enum class Star_or_bar { Bar = 0, Star = 1 };
using Stars_and_bars = std::vector<Star_or_bar>;
using Stars_and_bars_vec = std::vector<Stars_and_bars>;
void generate_stars_bars_arrangements(int n_stars, int n_bars,
                                      Stars_and_bars_vec&,
                                      Stars_and_bars start = {});

// Cf. https://stackoverflow.com/questions/44718971/calculate-binomial-coffeficient-very-reliably
constexpr inline size_t binom(size_t n, size_t k) noexcept
{
  return
    (        k> n  )? 0 :          // out of range
    (k==0 || k==n  )? 1 :          // edge
    (k==1 || k==n-1)? n :          // first
    (     k+k < n  )?              // recursive:
    (binom(n-1,k-1) * n)/k :       //  path to k=1   is faster
    (binom(n-1,k) * n)/(n-k);      //  path to k=n-1 is faster
}

#endif
