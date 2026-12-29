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

#ifndef PEPPER_KERNEL_MACROS_H
#define PEPPER_KERNEL_MACROS_H

#include "pepper/config.h"

#include "compiler_warning_macros.h"

#include "sycl_engine/sycl_context.h"
#if !PEPPER_HAS_NATIVE_SYCL
#include <Kokkos_Core.hpp>
#endif

#define GLUE(a, b) a##b
#define PREPEND_D(KERNEL) GLUE(d_, KERNEL)
#define KERNEL_EVT_DATA_T Event_handle
#define STR(s) #s

PEPPER_CLANG_SUPPRESS_WARNING_WITH_PUSH("-Wgnu-zero-variadic-macro-arguments")
PEPPER_GCC_SUPPRESS_WARNING_WITH_PUSH("-Wpedantic")
PEPPER_MSVC_SUPPRESS_WARNING_WITH_PUSH(4206)
#if PEPPER_HAS_NATIVE_SYCL
#define RUN_KERNEL(KERNEL, EVT, ...)                                           \
  {                                                                            \
    const int batch_size {EVT.h.batch_size};                                   \
    const auto& _evt = EVT.device;                                             \
    pepper::sycl_engine::queue().parallel_for(                                 \
        sycl::range<1>(static_cast<std::size_t>(batch_size)),                  \
        [=](sycl::id<1> _idx) {                                                \
          const int i = static_cast<int>(_idx[0]);                             \
          KERNEL(_evt, i, ##__VA_ARGS__);                                      \
        });                                                                    \
  }

#define RUN_HELICITY_BLOCK_KERNEL(KERNEL, EVT, ...)                            \
  {                                                                            \
    const int n_helicity_blocks {EVT.h.n_helicity_blocks};                     \
    const auto& _evt = EVT.device;                                             \
    pepper::sycl_engine::queue().parallel_for(                                 \
        sycl::range<1>(static_cast<std::size_t>(n_helicity_blocks)),           \
        [=](sycl::id<1> _bid) {                                                \
          const int block = static_cast<int>(_bid[0]);                         \
          KERNEL(_evt, block, ##__VA_ARGS__);                                  \
        });                                                                    \
  }
#else
#define RUN_KERNEL(KERNEL, EVT, ...)                                           \
  {                                                                            \
    const int batch_size {EVT.h.batch_size};                                   \
    const auto& _evt = EVT.device;                                             \
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy(0, batch_size);  \
    Kokkos::parallel_for(                                                      \
        STR(KERNEL), policy,                                                   \
        [=](const int& i) { KERNEL(_evt, i, ##__VA_ARGS__); });      \
  }

#define RUN_HELICITY_BLOCK_KERNEL(KERNEL, EVT, ...)                            \
  {                                                                            \
    const int n_helicity_blocks {EVT.h.n_helicity_blocks};                     \
    const auto& _evt = EVT.device;                                             \
    Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace> policy(                 \
        0, n_helicity_blocks);                                                 \
    Kokkos::parallel_for(                                                      \
        STR(KERNEL), policy, [=](const int& block) {                 \
          KERNEL(_evt, block, ##__VA_ARGS__);                                  \
        });                                                                    \
  }
#endif

#define DEFINE_CUDA_KERNEL_NARGS_0(KERNEL)
#define DEFINE_CUDA_KERNEL_NARGS_1(KERNEL, ARG1_T, ARG1)
#define DEFINE_CUDA_KERNEL_NARGS_2(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2)
#define DEFINE_CUDA_KERNEL_NARGS_3(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3)
#define DEFINE_CUDA_KERNEL_NARGS_4(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4)
#define DEFINE_CUDA_KERNEL_NARGS_5(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4, ARG5_T, ARG5)
#define DEFINE_CUDA_KERNEL_NARGS_6(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4, ARG5_T, ARG5, ARG6_T,   \
                                   ARG_6)
#define DEFINE_CUDA_KERNEL_NARGS_7(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4, ARG5_T, ARG5, ARG6_T,   \
                                   ARG_6, ARG7_T, ARG_7)
#define DEFINE_CUDA_KERNEL_NARGS_8(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4, ARG5_T, ARG5, ARG6_T,   \
                                   ARG_6, ARG7_T, ARG_7, ARG8_T, ARG_8)

PEPPER_SUPPRESS_WARNINGS_POP

#endif
