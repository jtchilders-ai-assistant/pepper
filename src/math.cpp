#include "math.h"
#include "config.h"
#include "mpi.h"
#include <array>

double MC_result::stddev() const
{
  const double _mean {mean()};
  if (n_trials < 2) {
    return _mean;
  }
  else {
    return std::sqrt((sum2 / n_trials - _mean * _mean) / (n_trials - 1));
  }
}

void MC_result::mpi_sum()
{
#if MPI_FOUND
  std::array<double, 2> sums {sum, sum2};
  Mpi::sum_d(sums);
  sum = sums[0];
  sum2 = sums[1];

  std::array<int, 3> n_events {n_trials, n_nonzero_after_cuts, n_nonzero};
  Mpi::sum_i(n_events);
  n_trials = n_events[0];
  n_nonzero_after_cuts = n_events[1];
  n_nonzero = n_events[2];
#endif
}

std::vector<int> revert_perm(const std::vector<int>& perm)
{
  const size_t n {perm.size()};
  std::vector<int> rperm(n);
  for (size_t i {0}; i < n; ++i) {
    rperm[perm[i]] = i;
  }
  return rperm;
}

std::vector<int> concat_perms(const std::vector<int>& a,
                              const std::vector<int>& b,
                              const std::vector<int>& c)
{
  size_t size {a.size()};
  std::vector<int> combined(c.size(), -1);
  for (size_t i {0}, j {0}; i < size; ++i) {
    if (a[i] == -1 || b[a[i]] == -1) {
      j++;
      continue;
    }
    combined[c[b[a[i]]]] = j;
    j++;
  }
  return combined;
}
