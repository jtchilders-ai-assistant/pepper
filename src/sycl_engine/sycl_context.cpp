#include "sycl_context.h"

#include <algorithm>
#include <cstdio>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

sycl::queue& queue()
{
   static Kokkos::SYCL space {};
   sycl::queue& q = space.sycl_queue();
   // The entire native SYCL path (src/sycl_engine/*.h) launches kernels that
   // depend on issue order on this shared queue (e.g. back-to-back
   // pdf_combine_xfxs channel accumulations, unfenced launch->launch chains).
   // Kokkos builds the SYCL queue in-order by default
   // (KOKKOS_IMPL_SYCL_USE_IN_ORDER_QUEUES), but nothing in Pepper enforces it:
   // a Kokkos built with KOKKOS_ENABLE_IMPL_SYCL_OUT_OF_ORDER_QUEUES would
   // silently race those kernels. Check once, loudly, instead of corrupting
   // physics silently.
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
}

void fence()
{
   // The shared queue is created by Kokkos::SYCL (in-order on PVC). On an
   // in-order queue, kernel ordering is guaranteed without a host sync, so
   // skip wait_and_throw(); otherwise fall back to a full host wait.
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
   return false;
}

#endif

} // namespace pepper::sycl_engine
