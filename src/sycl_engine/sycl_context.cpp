#include "sycl_context.h"

#include <algorithm>
#include <cstdio>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

sycl::queue& queue()
{
#ifdef PEPPER_SYCL_ONLY
   static sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
   return q;
#else
   static Kokkos::SYCL space {};
   sycl::queue& q = space.sycl_queue();
   static const bool in_order = [&q]() {
      const bool ok = q.is_in_order();
      if (!ok) {
         std::fprintf(stderr,
                     "[pepper] WARNING: the shared Kokkos SYCL queue is NOT "
                     "in-order; pepper::sycl_engine native kernels rely on "
                     "submission order and may race. Rebuild Kokkos without "
                     "KOKKOS_ENABLE_IMPL_SYCL_OUT_OF_ORDER_QUEUES.\n");
      }
      return ok;
   }();
   (void)in_order;
   return q;
#endif
}

void fence()
{
   if (!queue().is_in_order()) {
      queue().wait_and_throw();
   }
}

Device_capabilities query_device()
{
   const auto dev = queue().get_device();
   Device_capabilities cap;
   cap.name = dev.get_info<sycl::info::device::name>();
   cap.local_mem_bytes = dev.get_info<sycl::info::device::local_mem_size>();
   cap.max_work_group_size = dev.get_info<sycl::info::device::max_work_group_size>();
   cap.max_compute_units = dev.get_info<sycl::info::device::max_compute_units>();
   cap.supports_fp64 = dev.has(sycl::aspect::fp64);
   const auto sg_sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
   cap.supports_sg16 = std::find(sg_sizes.begin(), sg_sizes.end(), 16) != sg_sizes.end();
   cap.supports_sg32 = std::find(sg_sizes.begin(), sg_sizes.end(), 32) != sg_sizes.end();
   return cap;
}

bool is_standalone_queue()
{
#ifdef PEPPER_SYCL_ONLY
   return true;
#else
   return false;
#endif
}

#endif

} // namespace pepper::sycl_engine
