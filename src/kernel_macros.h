#ifndef KERNEL_MACROS_H
#define KERNEL_MACROS_H

#include "config.h"

// All of the below is set up to eventually use two macros in client code.
// First, we want to define compute kernels that can run on the host or the
// device like this:
//
//    inline void CUDA_CALLABLE
//    some_kernel(KERNEL_EVT_DATA_T& evt, int i, Arg1_Type arg1, ...)
//    {
//      // Do something with evt
//    }
//    DEFINE_KERNEL(some_kernel, Arg1_Type arg1, ...)
//
//  Second, we want to use this kernel like this:
//
//    RUN_KERNEL(some_kernel, evt, arg1, ...);

// To begin, define macros used to extract every second word. This is used below
// to pass argument types and names below, and use the type+name in the
// interface of the generated function, and only the name in its body.
// For now, this supports only a limited number of arguments, but the pattern
// can be easily repeated to support more arguments.
// We have taken these macros from:
// https://stackoverflow.com/questions/45756920/c-c-preprocessor-extract-every-second-variadic-parameter#45758785

#define EVERY_SECOND0(...)

#define EVERY_SECOND1_(second, ...) , second
#define EVERY_SECOND1(first, ...) EVERY_SECOND1_(__VA_ARGS__)

#define EVERY_SECOND2_(second, ...) , second EVERY_SECOND1(__VA_ARGS__)
#define EVERY_SECOND2(first, ...) EVERY_SECOND2_(__VA_ARGS__)

#define EVERY_SECOND3_(second, ...) , second EVERY_SECOND2(__VA_ARGS__)
#define EVERY_SECOND3(first, ...) EVERY_SECOND3_(__VA_ARGS__)

#define EVERY_SECOND4_(second, ...) , second EVERY_SECOND3(__VA_ARGS__)
#define EVERY_SECOND4(first, ...) EVERY_SECOND4_(__VA_ARGS__)

#define EVERY_SECOND5_(second, ...) , second EVERY_SECOND4(__VA_ARGS__)
#define EVERY_SECOND5(first, ...) EVERY_SECOND5_(__VA_ARGS__)

#define COUNT_EVERY_SECOND(_1,__1,_2,__2,_3,__3,_4,__4,_5,__5,num,...) EVERY_SECOND ## num
#define EVERY_SECOND(...) COUNT_EVERY_SECOND(__VA_ARGS__,5,5,4,4,3,3,2,2,1,0)(__VA_ARGS__)

#define COUNT_EVERY_SECOND_(_1,__1,_2,__2,_3,__3,_4,__4,_5,__5,num,...) num

// Next, we need a mechanism to take in a kernel name and generate a derived
// CUDA kernel function name from it, e.g. my_great_kernel ->
// d_my_great_kernel.
#define GLUE(a, b) a##b
#define PREPEND_D(KERNEL) GLUE(d_, KERNEL)

// Kernels are used either in host or device code, so we need the right type
// name accordingly.
#if CUDA_FOUND
#define KERNEL_EVT_DATA_T D_device_event_data
#else
#define KERNEL_EVT_DATA_T Event_data
#endif

// Now, we define a dispatch-over-events macros, which will usually just
// iterate over all events in a for loop, if there is no device available.
// But when CUDA is enabled, we instead take the kernel and parallelise its
// execution on the device.
#if CUDA_FOUND
#define RUN_KERNEL(KERNEL, EVT, ...)                                           \
  PREPEND_D(KERNEL)<<<256, EVT.batch_size() / 256>>>(*EVT.d->d, 0,             \
                                                     __VA_ARGS__);             \
  const int offset {256 * (EVT.batch_size() / 256)};                           \
  PREPEND_D(KERNEL)<<<1, EVT.batch_size() % 256>>>(*EVT.d->d, offset,          \
                                                   __VA_ARGS__);
#else
#define RUN_KERNEL(KERNEL, EVT, ...)                                           \
  const int batch_size {EVT.batch_size()};                                     \
  for (int i {0}; i < batch_size; ++i) {                                       \
    KERNEL(EVT, i, __VA_ARGS__);                                               \
  }
#endif

// Finally, we want to auto-generate a CUDA wrapper for a given kernel.  Here,
// our EVERY_SECOND macros come handy to define both the interface of the
// device kernel and its body at the same time.
#if CUDA_FOUND
#define DEFINE_CUDA_KERNEL(KERNEL, ...)                                        \
  __global__ void PREPEND_D(KERNEL)(D_device_event_data & evt, int offset,     \
                                    __VA_ARGS__)                               \
  {                                                                            \
    const size_t t {threadIdx.x + blockDim.x * blockIdx.x};                    \
    const size_t i {t + offset};                                               \
    KERNEL(evt, i,                                                             \
           COUNT_EVERY_SECOND_(__VA_ARGS__, 5, ERROR, 4, 4, 3, 3, 2, 2, 1, 0)  \
               EVERY_SECOND(__VA_ARGS__));                                     \
  }
#else
#define DEFINE_CUDA_KERNEL(KERNEL, ...)
#endif

#endif
