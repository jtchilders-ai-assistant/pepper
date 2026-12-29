#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#if defined(KOKKOS_ENABLE_SYCL) || defined(SYCL_LANGUAGE_VERSION) || defined(PEPPER_SYCL_ONLY)
#include <sycl/sycl.hpp>
#define PEPPER_HAS_NATIVE_SYCL 1
#else
#define PEPPER_HAS_NATIVE_SYCL 0
#endif

#ifdef PEPPER_SYCL_ONLY
// Standalone build: no Kokkos headers needed
#else
#include <Kokkos_Core.hpp>
#endif

namespace pepper::sycl_engine {

constexpr int SIMD_WIDTH = 16;

struct Device_capabilities {
   std::string name;
   std::size_t local_mem_bytes {0};
   std::size_t max_work_group_size {0};
   std::uint32_t max_compute_units {0};
   bool supports_fp64 {false};
   bool supports_sg16 {false};
   bool supports_sg32 {false};
};

#if PEPPER_HAS_NATIVE_SYCL
sycl::queue& queue();
void fence();
Device_capabilities query_device();
bool is_standalone_queue();
inline constexpr int SYCL_BUFFER_VERSION = 2;
inline constexpr bool SYCL_STANDALONE_SUPPORTED = true;
#endif

} // namespace pepper::sycl_engine
