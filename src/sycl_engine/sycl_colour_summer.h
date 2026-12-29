#pragma once
#include "sycl_aosoa.h"
#include "sycl_context.h"
// Native vectorized SYCL colour summer (register-blocked update_me2 over
// events, layout-agnostic strided access into the device me_real/me_imag
// views, no intermediate host/device copies).
namespace pepper::sycl_engine {
#if PEPPER_HAS_NATIVE_SYCL

// SLM-resident colour-factor path. The diagonal (i2 == i1) is peeled out of
// the inner loop so the hot off-diagonal loop has no per-pair branch. The
// cached-summing variant is selected at compile time. Both changes preserve
// the original left-to-right pair visitation and every floating-point
// operation, hence bitwise-identical results.
template <bool CACHED_SUMMING>
inline void update_me2_slm_body(
    const double* w, const double* me_real, std::size_t mr0, std::size_t mr1,
    const double* me_imag, std::size_t mi0, std::size_t mi1,
    double* me2, const double* colour_factors, int n_perm, double prefactor,
    int batch_size, sycl::nd_item<1> it,
    sycl::local_accessor<double, 1> cf_slm)
{
  const std::size_t lid = it.get_local_id(0);
  const std::size_t group = it.get_local_range(0);
  const int np = n_perm * (n_perm + 1) / 2;
  for (int j = static_cast<int>(lid); j < np; j += static_cast<int>(group))
    cf_slm[j] = colour_factors[j];
  sycl::group_barrier(it.get_group());
  const int i = static_cast<int>(it.get_global_id(0));
  if (i >= batch_size) return;
  if (w[i] == 0.0) return;
  const double* mr = me_real + static_cast<std::size_t>(i) * mr0;
  const double* mi = me_imag + static_cast<std::size_t>(i) * mi0;
  double me2_total = me2[i];
  int colour_counter = 0;
  for (int i1 = 0; i1 < n_perm; ++i1) {
    const std::size_t o1r = static_cast<std::size_t>(i1) * mr1;
    const std::size_t o1i = static_cast<std::size_t>(i1) * mi1;
    const double re1 = mr[o1r], im1 = mi[o1i];
    double are1 {0.0}, aim1 {0.0};
    if constexpr (CACHED_SUMMING) {
      const int a1 = n_perm + i1;
      are1 = mr[static_cast<std::size_t>(a1) * mr1];
      aim1 = mi[static_cast<std::size_t>(a1) * mi1];
    }
    // Diagonal term (i2 == i1).
    {
      const double c = cf_slm[colour_counter++];
      double m2 = 0.0;
      m2 += re1 * re1 * c;
      m2 += im1 * im1 * c;
      if constexpr (CACHED_SUMMING) {
        m2 += are1 * are1 * c;
        m2 += aim1 * aim1 * c;
      }
      me2_total += prefactor * m2;
    }
    // Off-diagonal terms, in the original i2 order.
    for (int i2 = i1 + 1; i2 < n_perm; ++i2) {
      const double c = cf_slm[colour_counter++];
      const double re2 = mr[static_cast<std::size_t>(i2) * mr1];
      const double im2 = mi[static_cast<std::size_t>(i2) * mi1];
      double m2 = 0.0;
      m2 += 2.0 * re1 * re2 * c;
      m2 += 2.0 * im1 * im2 * c;
      if constexpr (CACHED_SUMMING) {
        const int a2 = n_perm + i2;
        const double are2 = mr[static_cast<std::size_t>(a2) * mr1];
        const double aim2 = mi[static_cast<std::size_t>(a2) * mi1];
        m2 += 2.0 * are1 * are2 * c;
        m2 += 2.0 * aim1 * aim2 * c;
      }
      me2_total += prefactor * m2;
    }
  }
  me2[i] = me2_total;
}

// Computes, for every event i with w[i] != 0,
//   me2[i] += sum_{i2>=i1} prefactor * colour_factors[idx] * |me_i1|^2 or
//   2*Re(me_i1* conj(me_i2)),
// including the cached-summing ("alt") amplitudes stored at offset n_perm in
// the me_real/me_imag arrays. Math identical to update_me2_kernel.
inline void update_me2(const double* w,
                       const double* me_real, std::size_t mr0, std::size_t mr1,
                       const double* me_imag, std::size_t mi0, std::size_t mi1,
                       double* me2,
                       const double* colour_factors,
                       int n_perm, bool cached_summing, double prefactor,
                       int batch_size)
{
  auto& q = queue();
  const int n_pairs = n_perm * (n_perm + 1) / 2;
  constexpr std::size_t kSlmBudget = 24 * 1024;
  if (static_cast<std::size_t>(n_pairs) * sizeof(double) <= kSlmBudget) {
    // Stage the (event-invariant) colour-factor table in SLM once per
    // work-group; every event reuses the same table.
    const std::size_t group = 128;
    const std::size_t global =
        ((static_cast<std::size_t>(batch_size) + group - 1) / group) * group;
    const int np = static_cast<int>(n_pairs);
    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<double, 1> cf_slm(sycl::range<1>(static_cast<std::size_t>(np)), h);
      if (cached_summing) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(group)),
            [=](sycl::nd_item<1> it) {
              update_me2_slm_body<true>(w, me_real, mr0, mr1, me_imag, mi0,
                                        mi1, me2, colour_factors, n_perm,
                                        prefactor, batch_size, it, cf_slm);
            });
      } else {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(group)),
            [=](sycl::nd_item<1> it) {
              update_me2_slm_body<false>(w, me_real, mr0, mr1, me_imag, mi0,
                                         mi1, me2, colour_factors, n_perm,
                                         prefactor, batch_size, it, cf_slm);
            });
      }
    });
    return;
  }
  q.parallel_for(sycl::range<1>(static_cast<std::size_t>(batch_size)),
                 [=](sycl::id<1> idx) {
    const int i = static_cast<int>(idx[0]);
    if (w[i] == 0.0) return;
    const double* mr = me_real + static_cast<std::size_t>(i) * mr0;
    const double* mi = me_imag + static_cast<std::size_t>(i) * mi0;
    double me2_total = me2[i];
    int colour_counter = 0;
    for (int i1 = 0; i1 < n_perm; ++i1) {
      for (int i2 = i1; i2 < n_perm; ++i2, ++colour_counter) {
        const double c = colour_factors[colour_counter];
        const double re1 = mr[static_cast<std::size_t>(i1) * mr1];
        const double re2 = mr[static_cast<std::size_t>(i2) * mr1];
        const double im1 = mi[static_cast<std::size_t>(i1) * mi1];
        const double im2 = mi[static_cast<std::size_t>(i2) * mi1];
        double m2 = 0.0;
        if (i1 == i2) {
          m2 += re1 * re1 * c;
          m2 += im1 * im1 * c;
        } else {
          m2 += 2.0 * re1 * re2 * c;
          m2 += 2.0 * im1 * im2 * c;
        }
        if (cached_summing) {
          const int a1 = n_perm + i1;
          const int a2 = n_perm + i2;
          const double are1 = mr[static_cast<std::size_t>(a1) * mr1];
          const double are2 = mr[static_cast<std::size_t>(a2) * mr1];
          const double aim1 = mi[static_cast<std::size_t>(a1) * mi1];
          const double aim2 = mi[static_cast<std::size_t>(a2) * mi1];
          if (i1 == i2) {
            m2 += are1 * are1 * c;
            m2 += aim1 * aim1 * c;
          } else {
            m2 += 2.0 * are1 * are2 * c;
            m2 += 2.0 * aim1 * aim2 * c;
          }
        }
        me2_total += prefactor * m2;
      }
    }
    me2[i] = me2_total;
  });
}

// Zero-fill me2 on the in-order sycl_engine queue (replaces the legacy
// deep_copy in Colour_summer::reset_me2 so no extra device launch or host
// synchronization is required).
inline void zero_me2(double* me2, int batch_size)
{
  auto& q = queue();
  q.parallel_for(sycl::range<1>(static_cast<std::size_t>(batch_size)),
                 [=](sycl::id<1> idx) {
    me2[idx[0]] = 0.0;
  });
}

// Native SYCL port of select_leading_colour_configuration_kernel.
// NOTE: overwrites me_real/me_imag entries for masked permutations with the
// squared magnitudes, exactly like the reference kernel. r points at the
// flat _r array with element stride batch_size; r_lc_perm lives at index
// (n_phase_space_random_numbers + 2) * batch_size + i.
inline void select_leading_colour_configuration(
    const double* w,
    double* me_real, std::size_t mr0, std::size_t mr1,
    double* me_imag, std::size_t mi0, std::size_t mi1,
    const double* r, std::size_t r_stride, int n_phase_space_random_numbers,
    int* active_lc_conf_idx,
    const int* leading_colour_factors_mask,
    int n_perm, bool cached_summing, int batch_size)
{
  auto& q = queue();
  q.parallel_for(sycl::range<1>(static_cast<std::size_t>(batch_size)),
                 [=](sycl::id<1> idx) {
    const int i = static_cast<int>(idx[0]);
    if (w[i] == 0.0) return;
    double* mr = me_real + static_cast<std::size_t>(i) * mr0;
    double* mi = me_imag + static_cast<std::size_t>(i) * mi0;
    double sum {0.0};
    for (int j = 0; j < n_perm; ++j) {
      if (!leading_colour_factors_mask[j]) continue;
      double v = mr[static_cast<std::size_t>(j) * mr1] * mr[static_cast<std::size_t>(j) * mr1]
               + mi[static_cast<std::size_t>(j) * mi1] * mi[static_cast<std::size_t>(j) * mi1];
      if (cached_summing) {
        const int aj = n_perm + j;
        v += mr[static_cast<std::size_t>(aj) * mr1] * mr[static_cast<std::size_t>(aj) * mr1]
           + mi[static_cast<std::size_t>(aj) * mi1] * mi[static_cast<std::size_t>(aj) * mi1];
      }
      mr[static_cast<std::size_t>(j) * mr1] = v;
      sum += v;
    }
    const double r_lc = r[static_cast<std::size_t>(n_phase_space_random_numbers + 2) * r_stride + i];
    const double threshold {sum * r_lc};
    sum = 0.0;
    int active_perm {-1};
    for (int j = 0; j < n_perm; ++j) {
      if (!leading_colour_factors_mask[j]) continue;
      sum += mr[static_cast<std::size_t>(j) * mr1];
      if (threshold < sum) { active_perm = j; break; }
    }
    active_lc_conf_idx[i] = active_perm;
  });
}
#endif
} // namespace pepper::sycl_engine
