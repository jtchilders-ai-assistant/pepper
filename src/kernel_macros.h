/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 * SPDX-FileCopyrightText: © 2026 Cedric Verstege <cedric.verstege@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_KERNEL_MACROS_H
#define PEPPER_KERNEL_MACROS_H

#include "pepper/config.h"

#include "compiler_warning_macros.h"

// We intend to use two macros in client code.
// First, we want to define compute kernels that can run on the host or the
// device, e.g. using templates:
//
//    template <typename event_type, typename ...Args>
//    KOKKOS_INLINE_FUNCTION void
//    some_kernel(const event_type& evt, int i, Args... args)
//    {
//      // Do something with evt
//    }
//
//  Second, we want to use this kernel like this:
//
//    RUN_KERNEL(some_kernel, evt, arg1, ...);
//
//  The above is for running a kernel looping/paralellising over events.
//  There is also the possibility to do that over helicity blocks instead:
//
//    template <typename event_type, typename ...Args>
//    KOKKOS_INLINE_FUNCTION void
//    some_kernel(const event_type& evt, int block, Args... args)
//    {
//      // Do something with block
//    }
//
//  Then one can use that kernel like this:
//
//    RUN_HELICITY_BLOCK_KERNEL(some_kernel, evt, arg1, ...);

// Convert the kernel name to a string.
#define STR(s) #s

// Now, we define a dispatch-over-events macros, which will usually just
// iterate over all events in a for loop, if there is no device available.
// But when CUDA is enabled, we instead take the kernel and parallelise its
// execution on the device.
// NOTE: Using ## between a comma and __VA_ARGS__ in the following macros is a
// non-standard compiler extension, which removes the comma if __VA_ARGS__ is
// empty and thus allows us to pass zero extra arguments to this macro.
// cf. https://en.cppreference.com/w/cpp/preprocessor/replace
PEPPER_CLANG_SUPPRESS_WARNING_WITH_PUSH("-Wgnu-zero-variadic-macro-arguments")
PEPPER_GCC_SUPPRESS_WARNING_WITH_PUSH("-Wpedantic")
PEPPER_MSVC_SUPPRESS_WARNING_WITH_PUSH(4206)
#define RUN_KERNEL(KERNEL, EVT, ...)                                           \
  {                                                                            \
    const int batch_size {EVT.h.batch_size};                                   \
    const auto& _evt = EVT.device;                                             \
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy(0, batch_size);  \
    Kokkos::parallel_for(                                                      \
        STR(KERNEL), policy,                                                   \
        KOKKOS_LAMBDA(const int& i) { KERNEL(_evt, i, ##__VA_ARGS__); });      \
  }

// In PEPPER_SIMD_ENABLED builds, dispatch over SIMD groups of W events instead,
// passing the index of the first event of each group. The kernel must be
// generic over the event data, and the caller must include simd_event_data.h.
// Copied untracked to save overhead. Memory safe because EVT owns the views.
#ifdef PEPPER_SIMD_ENABLED
#define RUN_KERNEL_SIMD(KERNEL, EVT, ...)                                      \
  {                                                                            \
    const int n_groups {Pepper_simd::n_groups(EVT.h.batch_size)};              \
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy(0, n_groups);    \
    Kokkos::Impl::SharedAllocationRecord<void, void>::tracking_disable();      \
    const Pepper_simd::Simd_event_data<std::decay_t<decltype(EVT.device)>>     \
        _evt {EVT.device};                                                     \
    const auto _kernel = KOKKOS_LAMBDA(const int& g)                           \
    {                                                                          \
      KERNEL(_evt, g * int(Pepper_simd::W), ##__VA_ARGS__);                    \
    };                                                                         \
    Kokkos::Impl::SharedAllocationRecord<void, void>::tracking_enable();       \
    Kokkos::parallel_for(STR(KERNEL), policy, _kernel);                        \
  }
#else
#define RUN_KERNEL_SIMD RUN_KERNEL
#endif

// Now, do the same, but to dispatch over helicity blocks.
#define RUN_HELICITY_BLOCK_KERNEL(KERNEL, EVT, ...)                            \
  {                                                                            \
    const int n_helicity_blocks {EVT.h.n_helicity_blocks};                     \
    const auto& _evt = EVT.device;                                             \
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy(                 \
        0, n_helicity_blocks);                                                 \
    Kokkos::parallel_for(                                                      \
        STR(KERNEL), policy, KOKKOS_LAMBDA(const int& block) {                 \
          KERNEL(_evt, block, ##__VA_ARGS__);                                  \
        });                                                                    \
  }

PEPPER_SUPPRESS_WARNINGS_POP

#endif
