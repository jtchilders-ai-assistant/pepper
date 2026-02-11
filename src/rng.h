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

#include <random>

#if !FORCE_HOST_RNG
#include "Kokkos_Random.hpp"
#endif

class Event_handle;

// Transform a given random number to an integer between min and max,
// inclusively.
KOKKOS_FUNCTION int ri(double r, int min, int max);

struct Rng {
public:
  Rng(const Settings&);
  ~Rng();

  // fill random number storage on the host or device
  void fill(Event_handle&);

  // generate random number in [0.0, 1.0) on the host
  double d();

  void reset();

  void reset_diagnostics() const { fill_d_duration = 0.0; }

  // helper function for fill()
  template <typename T> void fill_d(T& v)
  {
    Timer timer;
    const size_t n = v.extent(0);
#if !FORCE_HOST_RNG
    const auto& rp = random_pool;
    if (ensure_deterministic_generation) {
      Kokkos::Experimental::UniqueToken<> token;
      Kokkos::parallel_for(
          __func__, n, KOKKOS_LAMBDA(const int& i) {
            // acquire the unique token ID
            int id = token.acquire();
            // acquire the state of the random number generator engine
            auto generator = rp.get_state(id);
            if constexpr (T::rank == 1) {
              v(i) = generator.drand();
            }
            else if constexpr (T::rank == 2) {
              for (size_t j {0}; j < v.extent(1); ++j)
                v(i, j) = generator.drand();
            }
            // Add more ranks as needed.
            // do not forget to release the state of the engine
            rp.free_state(generator);
            // also release the token ID
            token.release(id);
          });
    }
    else {
      // the same, but without the unique token which ensures determinism on
      // CUDA devices (and everywhere else, but apparently only CUDA devices
      // generate random numbers non-deterministically without this mechanism)
      Kokkos::parallel_for(
          __func__, n, KOKKOS_LAMBDA(const int& i) {
            // acquire the state of the random number generator engine
            auto generator = rp.get_state();
            if constexpr (T::rank == 1) {
              v(i) = generator.drand();
            }
            else if constexpr (T::rank == 2) {
              for (size_t j {0}; j < v.extent(1); ++j)
                v(i, j) = generator.drand();
            }
            // Add more ranks as needed.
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
  bool ensure_deterministic_generation {false};
#endif

  // C++ random needs
  std::mt19937_64 gen;
  std::uniform_real_distribution<double> dis {0.0, 1.0};

  int seed_offset {0};
  mutable double fill_d_duration {0.0};
};

#endif
