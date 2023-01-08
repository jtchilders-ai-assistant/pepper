#ifndef BG2_MPI_H
#define BG2_MPI_H

#include "config.h"
#include <cstddef>
#include <array>
#include <cstddef>
#include <vector>

#if MPI_FOUND
#include <mpi.h>
#endif

// The below functions gracefully handle the case where MPI is not available,
// e.g. by doing nothing, or always tell the user that the current rank is
// the main rank, and so on.

namespace Mpi {
void initialise();
void finalise();

// there is one "main" rank, all other ranks are called "workers"
constexpr int main_rank {0};
int rank();
int n_ranks();
inline bool is_main_rank() { return rank() == main_rank; };
inline bool is_worker_rank() { return !is_main_rank(); };
inline bool has_workers() { return n_ranks() > 1; }

void cast_d(double&);
void max_d(double&);

// calculating sums
void all_sum_d(double&);
void sum_d(double&);
template <size_t N> void sum_d(std::array<double, N>& a)
{
#if MPI_FOUND
  std::array<double, N> result;
  MPI_Reduce(&a, &result, N, MPI_DOUBLE, MPI_SUM, Mpi::main_rank,
             MPI_COMM_WORLD);
  a = result;
#else
  (void)a;
#endif
}
template <size_t N> void sum_i(std::array<int, N>& a)
{
#if MPI_FOUND
  std::array<int, N> result;
  MPI_Reduce(&a, &result, N, MPI_INT, MPI_SUM, Mpi::main_rank, MPI_COMM_WORLD);
  a = result;
#else
  (void)a;
#endif
}

// gathering values
void all_gather_i(std::vector<int>&);

} // namespace Mpi

#endif
