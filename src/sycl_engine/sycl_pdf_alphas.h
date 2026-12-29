#pragma once
#include "sycl_aosoa.h"
#include "sycl_context.h"
// Native SYCL fused kernels for the PDF / flavour-channel-selection stage.
// These replace, per batch, the sequence
//   combine_xfxs + combine_abs_xfxs_cached  (per channel, 2 launches each)
//   apply_pdf_to_me2_and_prepare_flavour_channel_selection
//   flavour_channel_selection_cached_kernel  (per channel, 1 launch each)
//   + the two deep_copy zero fills of xfx_products / abs_xfx_products
// with N_channels + 1 launches, with identical floating-point operation order
// per event (bitwise-identical results for the same inputs).

#if PEPPER_HAS_NATIVE_SYCL

namespace pepper::sycl_engine {

// Per channel: xfx_prods[i] (+)= xfx1[i]*xfx2[i]
//              abs_xfx_prods[i] (+)= |xfx1[i]*xfx2[i]|
//              abs_xfx_cache[i]  =  |xfx1[i]*xfx2[i]|
// If first_channel is true the views are assigned (=) instead of accumulated (+=),
// which replaces the explicit zero-fill deep_copies done before the channel loop.
inline void pdf_combine_xfxs(double* xfx_prods, double* abs_xfx_prods,
                             double* abs_xfx_cache, const double* xfx1,
                             const double* xfx2, int batch_size,
                             bool first_channel)
{
  sycl::queue& q = queue();
  q.parallel_for(sycl::range<1>(static_cast<size_t>(batch_size)),
                 [=](sycl::id<1> i) {
                   const int k = i[0];
                   const double a = xfx1[k] * xfx2[k];
                   const double aa = sycl::fabs(a);
                   abs_xfx_cache[k] = aa;
                   if (first_channel) {
                     xfx_prods[k] = a;
                     abs_xfx_prods[k] = aa;
                   } else {
                     xfx_prods[k] += a;
                     abs_xfx_prods[k] += aa;
                   }
                 });
}

// Compile-time capacity for the register-resident per-channel |xfx1*xfx2|
// cache used by the fused PDF tail below.  The ppeejjj production channels
// need three entries; larger channel multiplicities use the generic path.
struct PdfChannelMap {
  static constexpr int max_channels = 8;
  int n_channels;
  int slot1[max_channels];
  int slot2[max_channels];
};

// Fused channel accumulation + apply + flavour-channel selection.
//
// The old native sequence launched one pdf_combine_xfxs kernel per channel
// (writing xfx_prods, abs_xfx_prods and a per-channel abs cache) followed by
// pdf_apply_and_select_flavour (re-reading that cache).  This kernel performs
// the same channel loop in one work-item, keeps the per-channel |xfx1*xfx2|
// values in private registers, and consumes them immediately for the flavour
// scan.  It therefore removes n_channels kernel launches and the HBM
// write+read round trip of abs_xfx_per_channel per event.
//
// Arithmetic is deliberately kept in the original order: channel 0 assigns
// the accumulators, channels 1..N-1 add in increasing channel order, and the
// flavour scan subtracts the cached absolute products in the same order.
// For events with w == 0, only the product outputs are written; me2 and
// flav_channels are left untouched exactly as in the old apply kernel.
inline void pdf_fused_tail(
    double* xfx_prods, double* abs_xfx_prods,
    const double* xfx_cache1, const double* xfx_cache2,
    PdfChannelMap channels, double* me2, const double* x1, const double* x2,
    const double* w, const double* r_flav_proc, int* flav_channels,
    int batch_size)
{
  sycl::queue& q = queue();
  q.parallel_for(sycl::range<1>(static_cast<size_t>(batch_size)),
                 [=](sycl::id<1> i) {
                   const int k = i[0];
                   const int n_channels = channels.n_channels;
                   double abs_cache[PdfChannelMap::max_channels];

                   double xfx_sum = xfx_cache1[static_cast<size_t>(
                                        channels.slot1[0]) *
                                        batch_size +
                                    k] *
                                   xfx_cache2[static_cast<size_t>(
                                        channels.slot2[0]) *
                                        batch_size +
                                    k];
                   double abs_sum = sycl::fabs(xfx_sum);
                   abs_cache[0] = abs_sum;
                   for (int j = 1; j < n_channels; ++j) {
                     const double a =
                         xfx_cache1[static_cast<size_t>(channels.slot1[j]) *
                                        batch_size +
                                    k] *
                         xfx_cache2[static_cast<size_t>(channels.slot2[j]) *
                                        batch_size +
                                    k];
                     const double aa = sycl::fabs(a);
                     abs_cache[j] = aa;
                     xfx_sum += a;
                     abs_sum += aa;
                   }
                   xfx_prods[k] = xfx_sum;
                   abs_xfx_prods[k] = abs_sum;

                   if (w[k] == 0.0)
                     return;
                   me2[k] *= xfx_sum / (x1[k] * x1[k] * x2[k] * x2[k]);
                   double acc = abs_sum * r_flav_proc[k];
                   int selected = -1;
                   for (int j = 0; j < n_channels; ++j) {
                     acc -= abs_cache[j];
                     if (acc < 0.0) {
                       selected = j;
                       break;
                     }
                   }
                   flav_channels[k] = selected;
                 });
}

// Fused apply + flavour-channel selection.
// For events with w != 0.0:
//   me2[i]          *= xfx_prods[i] / (x1[i]^2 * x2[i]^2)   (same op order as before)
//   acc              = abs_xfx_prods[i] * r_flav_proc[i]
//   flav_channels[i] = -1, then smallest channel j with
//                      acc - sum_{k<=j} cache[k*stride + i] < 0, else stays -1
// Events with w == 0.0 are left untouched (matches previous behaviour).
// abs_xfx_prods is not scaled in place (it is dead after this point), which
// saves a read+write round trip per event per channel selection pass.
inline void pdf_apply_and_select_flavour(
    double* me2, const double* abs_xfx_prods, const double* xfx_prods,
    const double* x1, const double* x2, const double* w,
    const double* r_flav_proc,  // base pointer already offset to the r_flav_proc row
    const double* abs_xfx_cache,  // base pointer, channel stride = batch_size
    int n_channels, int* flav_channels, int batch_size)
{
  sycl::queue& q = queue();
  q.parallel_for(sycl::range<1>(static_cast<size_t>(batch_size)),
                 [=](sycl::id<1> i) {
                   const int k = i[0];
                   if (w[k] == 0.0)
                     return;
                   me2[k] *= xfx_prods[k] / (x1[k] * x1[k] * x2[k] * x2[k]);
                   double acc = abs_xfx_prods[k] * r_flav_proc[k];
                   int selected = -1;
                   for (int j = 0; j < n_channels; ++j) {
                     acc -= abs_xfx_cache[static_cast<size_t>(j) * batch_size + k];
                     if (acc < 0.0) {
                       selected = j;
                       break;
                     }
                   }
                   flav_channels[k] = selected;
                 });
}

// Count entries < 0 in a batch of xfx products (diagnostic path for
// should_count_number_of_negative_pdf_products). Single work-group reduction
// over a persistent shared buffer; deterministic, no per-call allocations.
// Callers add the returned count into a running total (matches the host
// fallback path's n_negative++ per event and fixes the old Kokkos
// parallel_reduce call, which overwrote the scalar with only the last
// batch's count).
inline int count_negative_xfx(const double* xfx_products, std::size_t n)
{
  if (n == 0)
    return 0;
  sycl::queue& q = queue();
  constexpr std::size_t kGroup = 256;
  static int* partials = nullptr;
  if (partials == nullptr)
    partials = sycl::malloc_shared<int>(kGroup, q);
  int* partials_local = partials;  // device lambda cannot reference a static local
  q.parallel_for(sycl::nd_range<1>(sycl::range<1>(kGroup),
                                   sycl::range<1>(kGroup)),
                 [=](sycl::nd_item<1> it) {
                   const std::size_t tid = it.get_local_id(0);
                   int c = 0;
                   for (std::size_t i = tid; i < n; i += kGroup)
                     if (xfx_products[i] < 0.0)
                       ++c;
                   partials_local[tid] = c;
                 });
  // Host reads `partials` below; fence() is a no-op on the in-order queue, so
  // synchronize explicitly (same pattern as count_nonzero).
  q.wait_and_throw();
  int total = 0;
  for (std::size_t t = 0; t < kGroup; ++t)
    total += partials[t];
  return total;
}

// Native SYCL version of compute_coupling_factor_kernel:
//   g_s  = sqrt(4*pi*alpha_s[i]);  fac = pow(g_s, 2*(n_ptcl - 2*n_lep) - 4)
//          * pow(g_em, 4*n_lep);   me2[i] *= fac   (events with w==0 skipped)
// Same operation order as the Kokkos kernel.
inline void apply_coupling_factor(double* me2, const double* alpha_s,
                                  const double* w, int n_ptcl,
                                  double g_em, int n_lepton_pairs,
                                  int batch_size)
{
  sycl::queue& q = queue();
  q.parallel_for(sycl::range<1>(static_cast<size_t>(batch_size)),
                 [=](sycl::id<1> idx) {
    const int i = static_cast<int>(idx[0]);
    if (w[i] == 0.0)
      return;
    const double g_s = sycl::sqrt(4.0 * 3.14159265358979323846264338327950288 *
                                  alpha_s[i]);
    const double fac1 =
        sycl::pow(g_s, static_cast<double>(2 * (n_ptcl - 2 * n_lepton_pairs) - 4));
    const double fac =
        fac1 * sycl::pow(g_em, static_cast<double>(4 * n_lepton_pairs));
    me2[i] *= fac;
  });
}

} // namespace pepper::sycl_engine

#endif // PEPPER_HAS_NATIVE_SYCL
