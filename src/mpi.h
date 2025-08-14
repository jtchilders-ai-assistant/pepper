/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers <taylor@jtchilders.com>
 * SPDX-FileCopyrightText: © 2025 Carla Lopez <calopez@student.ethz.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_MPI_H
#define PEPPER_MPI_H

#include "pepper/config.h"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <iosfwd>
#include <vector>

#if MPI_FOUND
#include <mpi.h>
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <cereal/archives/binary.hpp>
PEPPER_SUPPRESS_WARNINGS_POP
#include "empirical/ContiguousStream.hpp"
#endif

// The below functions gracefully handle the case where MPI is not available,
// e.g. by doing nothing, or always tell the user that the current rank is
// the main rank, and so on.

namespace Mpi {
void initialise_and_register_finalise();
bool is_initialised();
void print_configuration(std::ostream&);

// there is one "main" rank, all other ranks are called "workers"
constexpr int main_rank {0};
int rank();
int n_ranks();
inline bool is_main_rank() { return rank() == main_rank; };
inline bool is_worker_rank() { return !is_main_rank(); };
inline bool has_workers() { return n_ranks() > 1; }

inline void barrier()
{
#if MPI_FOUND
  MPI_Barrier(MPI_COMM_WORLD);
#endif
}

inline void abort()
{
#if MPI_FOUND
  MPI_Abort(MPI_COMM_WORLD, 1);
#else
  std::abort();
#endif
}


void cast_d(double&);
void cast_i(int&);
void cast_b(bool&);
void cast_d(std::vector<double>&);
void cast_i(std::vector<int>&);
template <size_t N> void cast_i(std::array<int, N>& a)
{
#if MPI_FOUND
  MPI_Bcast(&a, N, MPI_INT, Mpi::main_rank, MPI_COMM_WORLD);
#else
  (void)a;
#endif
}
void max_d(double&);
bool equal_i(int);

// calculating sums
void all_sum_d(double&);
void sum_d(double&);
void sum_d(std::vector<double>&);
void all_sum_sizes(size_t&);
template <size_t N> void all_sum_d(std::array<double, N>& a)
{
#if MPI_FOUND
  MPI_Allreduce(MPI_IN_PLACE, a.data(), N, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#else
  (void)a;
#endif
}
template <size_t N> void sum_d(std::array<double, N>& a)
{
#if MPI_FOUND
  if (is_main_rank())
    MPI_Reduce(MPI_IN_PLACE, a.data(), N, MPI_DOUBLE, MPI_SUM, Mpi::main_rank,
               MPI_COMM_WORLD);
  else
    MPI_Reduce(a.data(), a.data(), N, MPI_DOUBLE, MPI_SUM, Mpi::main_rank,
               MPI_COMM_WORLD);
#else
  (void)a;
#endif
}
template <size_t N> void all_sum_i(std::array<long, N>& a)
{
#if MPI_FOUND
  MPI_Allreduce(MPI_IN_PLACE, a.data(), N, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
#else
  (void)a;
#endif
}
template <size_t N> void sum_i(std::array<long, N>& a)
{
#if MPI_FOUND
  if (is_main_rank())
    MPI_Reduce(MPI_IN_PLACE, a.data(), N, MPI_LONG, MPI_SUM, Mpi::main_rank,
               MPI_COMM_WORLD);
  else
    MPI_Reduce(a.data(), a.data(), N, MPI_LONG, MPI_SUM, Mpi::main_rank,
               MPI_COMM_WORLD);
#else
  (void)a;
#endif
}

// gathering values
void all_gather_i(std::vector<int>&);

// Utilities to faciliate an orderly exit, here is an example:
//
//   // do some operation on the main rank than can trigger an exit
//   if (Mpi::is_main_rank()) {
//     if (error) exit_with_success();
//   }
//   // If the main rank reaches the exit_barrier, nothing happens.
//   // But if it calls exit_with_success or exit_with_error,
//   // then all ranks call exit (with the same status code).
//   exit_barrier();
void exit_with_success(); // must only be reachable by the main rank
void exit_with_error(); // must only be reachable by the main rank
void exit_barrier(); // must be reachable by all ranks

#if MPI_FOUND
// Helper function to serialize an object to a byte buffer
template <typename T> void serialize(const T& obj, emp::ContiguousStream& oss)
{
  cereal::BinaryOutputArchive archive(oss);
  archive(obj);
}

// Helper function to deserialize an object from a byte buffer
template <typename T>
void deserialize_in_place(T& obj, const std::vector<char>& buffer)
{
  std::string str(buffer.begin(), buffer.end());
  std::istringstream iss(str);
  cereal::BinaryInputArchive archive(iss);
  archive(obj);
}
#endif

template <typename T>
void cast_serializable(T& o)
{
#if MPI_FOUND
  if (Mpi::is_main_rank()) {
    // Serialize the object to a buffer
    emp::ContiguousStream oss;
    serialize(o, oss);
    int buffer_size {static_cast<int>(oss.GetSize())};

    // First broadcast the buffer size
    MPI_Bcast(&buffer_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Then broadcast the buffer itself
    MPI_Bcast((void*)oss.GetData(), buffer_size, MPI_CHAR, 0, MPI_COMM_WORLD);
  }
  else {
    // First receive the buffer size
    int buffer_size {0};
    MPI_Bcast(&buffer_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Allocate buffer and receive data
    std::vector<char> buffer(buffer_size);
    MPI_Bcast(buffer.data(), buffer_size, MPI_CHAR, 0, MPI_COMM_WORLD);

    // Deserialize back into a UserData object
    deserialize_in_place(o, buffer);
  }
#else
  (void)o;
#endif
}

} // namespace Mpi

#endif
