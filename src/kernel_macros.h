#ifndef PEPPER_KERNEL_MACROS_H
#define PEPPER_KERNEL_MACROS_H

#include "config.h"

// All of the below is set up to eventually use two macros in client code.
// First, we want to define compute kernels that can run on the host or the
// device like this:
//
//    inline void CUDA_CALLABLE
//    some_kernel(KERNEL_EVT_DATA_T& evt, int i, Arg1_Type arg1, ..., ArgN_Type argN)
//    {
//      // Do something with evt
//    }
//    DEFINE_KERNEL_NARGS_N(some_kernel, Arg1_Type arg1, ..., ArgN_Type argN)
//
//  Second, we want to use this kernel like this:
//
//    RUN_KERNEL(some_kernel, evt, arg1, ...);
//
//  The above is for running a kernel looping/paralellising over events.
//  There is also the possibility to do that over helicity blocks instead:
//
//    inline void CUDA_CALLABLE
//    some_kernel(KERNEL_EVT_DATA_T& evt, int block, Arg1_Type arg1, ..., ArgN_Type argN)
//    {
//      // Do something with block
//    }
//    DEFINE_KERNEL_NARGS_N(some_kernel, Arg1_Type arg1, ..., ArgN_Type argN)
//
//  Then one can use that kernel like this:
//
//    RUN_HELICITY_BLOCK_KERNEL(some_kernel, evt, arg1, ...);

// First, we need a mechanism to take in a kernel name and generate a derived
// CUDA kernel function name from it, e.g. my_great_kernel ->
// d_my_great_kernel.
#define GLUE(a, b) a##b
#define PREPEND_D(KERNEL) GLUE(d_, KERNEL)

// Kernels are used either in host or device code, so we need the right type
// name accordingly.
#if PEPPER_CUDA_FOUND
#define KERNEL_EVT_DATA_T D_device_event_data
#else
#define KERNEL_EVT_DATA_T Event_data
#endif

// Now, we define a dispatch-over-events macros, which will usually just
// iterate over all events in a for loop, if there is no device available.
// But when CUDA is enabled, we instead take the kernel and parallelise its
// execution on the device.
// NOTE: Using ## between a comma and __VA_ARGS__ in the following macros is a
// non-standard compiler extension, which removes the comma if __VA_ARGS__ is
// empty and thus allows us to pass zero extra arguments to this macro.
// cf. https://en.cppreference.com/w/cpp/preprocessor/replace
#if PEPPER_CUDA_FOUND
#define RUN_KERNEL(KERNEL, EVT, ...)                                           \
  {                                                                            \
    if (EVT.batch_size() >= 256) {                                             \
      PREPEND_D(KERNEL)<<<EVT.batch_size() / 256, 256>>>(*EVT.d->d, 0,         \
                                                         ##__VA_ARGS__);       \
    }                                                                          \
    if (EVT.batch_size() % 256 != 0) {                                         \
      const int offset {256 * (EVT.batch_size() / 256)};                       \
      PREPEND_D(KERNEL)<<<1, EVT.batch_size() % 256>>>(*EVT.d->d, offset,      \
                                                       ##__VA_ARGS__);         \
    }                                                                          \
  }
#else
#define RUN_KERNEL(KERNEL, EVT, ...)                                           \
  {                                                                            \
    const int batch_size {EVT.batch_size()};                                   \
    for (int i {0}; i < batch_size; ++i) {                                     \
      KERNEL(EVT, i, ##__VA_ARGS__);                                           \
    }                                                                          \
  }
#define RUN_TEST_KERNEL(KERNEL, EVT, ...)                                      \
  {                                                                            \
    const int batch_size {EVT.batch_size()};                                   \
    Kokkos::RangePolicy policy(Kokkos::DefaultExecutionSpace(),0,batch_size);  \
    Kokkos::parallel_for("test_kernel",policy, KOKKOS_LAMBDA(const int& i){    \
      KERNEL(EVT, i, ##__VA_ARGS__);                                           \
    });                                                                        \
  }
#define RUN_TEST2_KERNEL(KERNEL, EVT, ...)                                      \
  {                                                                            \
    const int batch_size {EVT.batch_size()};                                   \
    const auto& _evt = EVT.h;                                                  \
    Kokkos::RangePolicy policy(Kokkos::DefaultExecutionSpace(),0,batch_size);  \
    Kokkos::parallel_for("test_kernel",policy, KOKKOS_LAMBDA(const int& i){    \
      KERNEL(_evt, i, ##__VA_ARGS__);                                           \
    });                                                                        \
  }
#endif

// Now, do the same, but to dispatch over helicity blocks.
#if PEPPER_CUDA_FOUND
#define RUN_HELICITY_BLOCK_KERNEL(KERNEL, EVT)                                 \
  {                                                                            \
    if (EVT.n_helicity_blocks() >= 256) {                                      \
      PREPEND_D(KERNEL)<<<EVT.n_helicity_blocks() / 256, 256>>>(*EVT.d->d, 0); \
    }                                                                          \
    if (EVT.n_helicity_blocks() % 256 != 0) {                                  \
      const int offset {256 * (EVT.n_helicity_blocks() / 256)};                \
      PREPEND_D(KERNEL)<<<1, EVT.n_helicity_blocks() % 256>>>(*EVT.d->d,       \
                                                              offset);         \
    }                                                                          \
  }
#else
#define RUN_HELICITY_BLOCK_KERNEL(KERNEL, EVT)                                 \
  {                                                                            \
    const int n_helicity_blocks {EVT.n_helicity_blocks()};                     \
    for (int block {0}; block < n_helicity_blocks; ++block) {                  \
      KERNEL(EVT, block);                                                      \
    }                                                                          \
  }
#endif

// Finally, we want to auto-generate a CUDA wrapper for a given kernel.
#if PEPPER_CUDA_FOUND
#define DEFINE_CUDA_KERNEL_NARGS_0(KERNEL)                                     \
  __global__ void PREPEND_D(KERNEL)(D_device_event_data & evt, int offset)     \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i);                                                            \
  }
#define DEFINE_CUDA_KERNEL_NARGS_1(KERNEL, ARG1_T, ARG1)                       \
  __global__ void PREPEND_D(KERNEL)(D_device_event_data & evt, int offset,     \
                                    ARG1_T ARG1)                               \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i, ARG1);                                                      \
  }
#define DEFINE_CUDA_KERNEL_NARGS_2(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2)         \
  __global__ void PREPEND_D(KERNEL)(D_device_event_data & evt, int offset,     \
                                    ARG1_T ARG1, ARG2_T ARG2)                  \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i, ARG1, ARG2);                                                \
  }
#define DEFINE_CUDA_KERNEL_NARGS_3(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3)                                       \
  __global__ void PREPEND_D(KERNEL)(D_device_event_data & evt, int offset,     \
                                    ARG1_T ARG1, ARG2_T ARG2, ARG3_T ARG3)     \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i, ARG1, ARG2, ARG3);                                          \
  }
#define DEFINE_CUDA_KERNEL_NARGS_4(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4)                         \
  __global__ void PREPEND_D(KERNEL)(D_device_event_data & evt, int offset,     \
                                    ARG1_T ARG1, ARG2_T ARG2, ARG3_T ARG3,     \
                                    ARG4_T ARG4)                               \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i, ARG1, ARG2, ARG3, ARG4);                                    \
  }
#define DEFINE_CUDA_KERNEL_NARGS_5(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4, ARG5_T, ARG5)           \
  __global__ void PREPEND_D(KERNEL)(D_device_event_data & evt, int offset,     \
                                    ARG1_T ARG1, ARG2_T ARG2, ARG3_T ARG3,     \
                                    ARG4_T ARG4, ARG5_T ARG5)                  \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i, ARG1, ARG2, ARG3, ARG4, ARG5);                              \
  }
#define DEFINE_CUDA_KERNEL_NARGS_6(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4, ARG5_T, ARG5, ARG6_T,   \
                                   ARG_6)                                      \
  __global__ void PREPEND_D(KERNEL)(D_device_event_data & evt, int offset,     \
                                    ARG1_T ARG1, ARG2_T ARG2, ARG3_T ARG3,     \
                                    ARG4_T ARG4, ARG5_T ARG5, ARG6_T ARG6)     \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i, ARG1, ARG2, ARG3, ARG4, ARG5, ARG6);                        \
  }
#define DEFINE_CUDA_KERNEL_NARGS_7(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4, ARG5_T, ARG5, ARG6_T,   \
                                   ARG6, ARG7_T, ARG7)                         \
  __global__ void PREPEND_D(KERNEL)(                                           \
      D_device_event_data & evt, int offset, ARG1_T ARG1, ARG2_T ARG2,         \
      ARG3_T ARG3, ARG4_T ARG4, ARG5_T ARG5, ARG6_T ARG6, ARG7_T ARG7)         \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i, ARG1, ARG2, ARG3, ARG4, ARG5, ARG6, ARG7);                  \
  }
#define DEFINE_CUDA_KERNEL_NARGS_8(KERNEL, ARG1_T, ARG1, ARG2_T, ARG2, ARG3_T, \
                                   ARG3, ARG4_T, ARG4, ARG5_T, ARG5, ARG6_T,   \
                                   ARG_6, ARG7_T, ARG_7, ARG8_T, ARG_8)        \
  __global__ void PREPEND_D(KERNEL)(D_device_event_data & evt, int offset,     \
                                    ARG1_T ARG1, ARG2_T ARG2, ARG3_T ARG3,     \
                                    ARG4_T ARG4, ARG5_T ARG5, ARG6_T ARG6,     \
                                    ARG7_T ARG7, ARG8_T ARG8)                  \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i, ARG1, ARG2, ARG3, ARG4, ARG5, ARG6, ARG7, ARG8);            \
  }
#else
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
#endif

#endif
