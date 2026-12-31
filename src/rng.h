/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_RNG_H
#define PEPPER_RNG_H

#include "pepper/config.h"

#include "Kokkos_Core.hpp"

#include "settings.h"
#include "timing.h"

#include <cstdint>
#include <random>

#if !FORCE_HOST_RNG
#include "Kokkos_Random.hpp"
#endif

class Event_handle;

// Transform a given random number to an integer between min and max,
// inclusively.
KOKKOS_FUNCTION int ri(double r, int min, int max);

// Given a multi-dimensional view and its first index,
// fill random numbers at all inner indices.
template <typename View_type, typename Generator_type>
KOKKOS_INLINE_FUNCTION void fill_inner_elements(View_type view, int i0,
                                                size_t inner_size,
                                                Generator_type& rand_gen)
{
  for (size_t idx = 0; idx < inner_size; ++idx) {
    size_t temp_idx = idx;

    if constexpr (View_type::rank == 1) {
      view(i0) = rand_gen.drand();
    }
    else if constexpr (View_type::rank == 2) {
      size_t i1 = temp_idx;
      view(i0, i1) = rand_gen.drand();
    }
    else if constexpr (View_type::rank == 3) {
      size_t i2 = temp_idx % view.extent(2);
      temp_idx /= view.extent(2);
      size_t i1 = temp_idx;
      view(i0, i1, i2) = rand_gen.drand();
    }
    // Implement higher ranks here if needed.
  }
}

/// The stages of a run, each of which has its own random numbers.
enum class Rng_stage { warmup, generation };

struct Rng {
public:
  Rng(const Settings&);
  ~Rng();

  // fill random number storage on the host or device
  void fill(Event_handle&);

  // generate random number in [0.0, 1.0) on the host
  double d();

  // The stream reserved for the event writers' distribution of a batch's
  // trials over its events. It is kept apart from the streams above, so that
  // how a run is written out cannot influence the events it generates, and it
  // is owned here rather than by a writer, so that it carries on across the
  // short-lived writers that fill_lheh5_buffer() installs per buffer.
  std::mt19937& trials_generator() { return trials_gen; }

  /// Go to the beginning of the random numbers of the given stage. The event
  /// generation must not use those of the warmup: its first events would then
  /// be the points to which the sampling has been adapted, and their mean
  /// weight would be biased.
  void reset(Rng_stage);

  void reset_diagnostics() const { fill_d_duration = 0.0; }

  // helper function for fill()
  template <typename T> void fill_d(T v)
  {
    Timer timer;
    const size_t n {v.extent(0)};
    const size_t inner_size {v.size() / n};
#if !FORCE_HOST_RNG
    const auto& rp = random_pool;
    if (ensure_deterministic_generation) {
      // size() is the number of states reset() sized the pool to; each state
      // then always fills the same rows, whatever order the threads run in
      Kokkos::Experimental::UniqueToken<> token;
      const int n_states = token.size();
      Kokkos::parallel_for(
          __func__, n_states, KOKKOS_LAMBDA(const int& id) {
            // acquire the state of the random number generator engine
            auto generator = rp.get_state(id);
            for (size_t i = id; i < n; i += n_states)
              fill_inner_elements(v, i, inner_size, generator);
            // do not forget to release the state of the engine
            rp.free_state(generator);
          });
    }
    else {
      // the same, but each row takes whichever state is free, so on GPUs the
      // numbers depend on thread order: slightly faster, not reproducible
      Kokkos::parallel_for(
          __func__, n, KOKKOS_LAMBDA(const int& i) {
            // acquire the state of the random number generator engine
            auto generator = rp.get_state();
            fill_inner_elements(v, i, inner_size, generator);
            // do not forget to release the state of the engine
            rp.free_state(generator);
          });
    }
    Kokkos::fence("Rng::fill_d");
#else
    for (size_t i {0}; i < n; ++i) {
      if constexpr (T::rank == 1) {
        v(i) = d();
      }
      else if constexpr (T::rank == 2) {
        for (size_t j {0}; j < v.extent(1); ++j)
          v(i, j) = d();
      }
      // Add more ranks as needed.
    }
#endif
    fill_d_duration += timer.elapsed();
  };


private:

#if !FORCE_HOST_RNG
  // Kokkos Random needs
  Kokkos::Random_XorShift64_Pool<> random_pool;
  // Set to true to make sure that random numbers are generated
  // deterministically on CUDA devices, also see the discussion on
  // https://kokkos.org/kokkos-core-wiki/API/algorithms/Random-Number.html#generator
  // We follow the approach using unique tokens as discussed in
  // https://indico.math.cnrs.fr/event/12037/attachments/5040/8137/KokkosTutorial_04_HierarchicalParallelism.pdf
  bool ensure_deterministic_generation {true};
#endif

  // C++ random needs
  std::mt19937_64 gen;
  std::mt19937 trials_gen;
  std::uniform_real_distribution<double> dis {0.0, 1.0};

  int seed_offset {0};
  mutable double fill_d_duration {0.0};
};

#endif
