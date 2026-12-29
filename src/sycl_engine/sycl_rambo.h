#pragma once
// Native SYCL ports of the RAMBO phase-space kernels (massless_rambo_kernel.h,
// mass_dresser_kernel.h). Same math, same operation order, same loop structure
// as the Kokkos originals; operates directly on the device views via raw
// pointers, LayoutLeft assumed (index = p * stride(1) + i * stride(0)).

#include "sycl_context.h"
#include "sycl_launch_geometry.h"
#include "../math.h"  // PEPPER_PI, PEPPER_PI_2
#include <cmath>
#include <cstddef>

#if PEPPER_HAS_NATIVE_SYCL

namespace pepper::sycl_engine {

inline int rambo_factorial(int n)
{
  int f = 1;
  for (int i = 2; i <= n; ++i)
    f *= i;
  return f;
}

// Native equivalent of massless_rambo_fill_p_and_do_first_ps_w_update_kernel.
inline void massless_rambo_fill_p_and_do_first_ps_w_update(
    double* e, std::size_t e0, std::size_t e1,
    double* px, std::size_t px0, std::size_t px1,
    double* py, std::size_t py0, std::size_t py1,
    double* pz, std::size_t pz0, std::size_t pz1,
    const double* x1, const double* x2, const double* r,
    int n_ptcl, double e_cms, int batch_size)
{
  queue().parallel_for(wg64_nd_range(static_cast<std::size_t>(batch_size)),
                       [=](sycl::nd_item<1> item) {
    const std::size_t gi = item.get_global_linear_id();
    if (gi >= static_cast<std::size_t>(batch_size))
      return;
    const int i = static_cast<int>(gi);
    const double x1_i = x1[i];
    const double x2_i = x2[i];
    // Incoming particles
    e[static_cast<std::size_t>(0) * e1 + i * e0] = -x1_i * e_cms / 2.0;
    px[static_cast<std::size_t>(0) * px1 + i * px0] = 0.0;
    py[static_cast<std::size_t>(0) * py1 + i * py0] = 0.0;
    pz[static_cast<std::size_t>(0) * pz1 + i * pz0] = -x1_i * e_cms / 2.0;
    e[static_cast<std::size_t>(1) * e1 + i * e0] = -x2_i * e_cms / 2.0;
    px[static_cast<std::size_t>(1) * px1 + i * px0] = 0.0;
    py[static_cast<std::size_t>(1) * py1 + i * py0] = 0.0;
    pz[static_cast<std::size_t>(1) * pz1 + i * pz0] = x2_i * e_cms / 2.0;

    // In the cms frame, p1+p2 = (w,0,0,0).
    const double w = sqrt(x1_i * x2_i) * e_cms;

    // Apply trafo (3.1) in CPC 40 (1986) 359-373 and accumulate Q.
    double q0 = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
    for (int p = 2; p < n_ptcl; ++p) {
      const double* rp = r + static_cast<std::size_t>((p - 2) * 4) * batch_size + i;
      const double c = 2.0 * rp[0] - 1.0;
      const double phi = 2.0 * PEPPER_PI * rp[static_cast<std::size_t>(1) * batch_size];
      const double ep = -std::log(rp[static_cast<std::size_t>(2) * batch_size] *
                                  rp[static_cast<std::size_t>(3) * batch_size]);
      const double sinp = std::sqrt(1.0 - c * c);
      const double pxp = ep * sinp * std::cos(phi);
      const double pyp = ep * sinp * std::sin(phi);
      const double pzp = ep * c;
      e[static_cast<std::size_t>(p) * e1 + i * e0] = ep;
      px[static_cast<std::size_t>(p) * px1 + i * px0] = pxp;
      py[static_cast<std::size_t>(p) * py1 + i * py0] = pyp;
      pz[static_cast<std::size_t>(p) * pz1 + i * pz0] = pzp;
      q0 += ep;
      qx += pxp;
      qy += pyp;
      qz += pzp;
    }

    // Apply trafo (2.5) in CPC 40 (1986) 359-373
    const double M = std::sqrt(q0 * q0 - qx * qx - qy * qy - qz * qz);
    const double gamma = q0 / M;
    const double a = 1.0 / (1.0 + gamma);
    const double x = w / M;
    const double bx = qx / (-M), by = qy / (-M), bz = qz / (-M);

    // Apply trafo (2.4) in CPC 40 (1986) 359-373
    for (int p = 2; p < n_ptcl; ++p) {
      const double q0p = e[static_cast<std::size_t>(p) * e1 + i * e0];
      const double pxp = px[static_cast<std::size_t>(p) * px1 + i * px0];
      const double pyp = py[static_cast<std::size_t>(p) * py1 + i * py0];
      const double pzp = pz[static_cast<std::size_t>(p) * pz1 + i * pz0];
      const double bq = bx * pxp + by * pyp + bz * pzp;
      e[static_cast<std::size_t>(p) * e1 + i * e0] = x * (gamma * q0p + bq);
      px[static_cast<std::size_t>(p) * px1 + i * px0] =
          x * (pxp + bx * q0p + a * bq * bx);
      py[static_cast<std::size_t>(p) * py1 + i * py0] =
          x * (pyp + by * q0p + a * bq * by);
      pz[static_cast<std::size_t>(p) * pz1 + i * pz0] =
          x * (pzp + bz * q0p + a * bq * bz);
    }

    // Boost the momenta in the respective rest frame
    const double beta = -(x1_i - x2_i) / (x1_i + x2_i);
    const double gamma_factor = sqrt(1.0 / (1.0 - beta * beta));
    for (int p = 2; p < n_ptcl; ++p) {
      const double ep = e[static_cast<std::size_t>(p) * e1 + i * e0];
      const double pzp = pz[static_cast<std::size_t>(p) * pz1 + i * pz0];
      e[static_cast<std::size_t>(p) * e1 + i * e0] = gamma_factor * (ep - beta * pzp);
      pz[static_cast<std::size_t>(p) * pz1 + i * pz0] = gamma_factor * (pzp - beta * ep);
    }
  });
}

// Native equivalent of massless_rambo_do_second_ps_w_update_kernel.
inline void massless_rambo_do_second_ps_w_update(
    double* ps_w, const double* w, const double* x1, const double* x2,
    int n_ptcl, double e_cms, int batch_size)
{
  queue().parallel_for(wg64_nd_range(static_cast<std::size_t>(batch_size)),
                       [=](sycl::nd_item<1> item) {
    const std::size_t gi = item.get_global_linear_id();
    if (gi >= static_cast<std::size_t>(batch_size))
      return;
    const int i = static_cast<int>(gi);
    if (w[i] == 0.0)
      return;
    const int n = n_ptcl;
    const double wi = sqrt(x1[i] * x2[i]) * e_cms;
    const double dlips =
        pow(2.0 * PEPPER_PI, 4) * 1.0 / pow(2.0 * PEPPER_PI, 3 * (n - 2));
    const double gamma_product =
        static_cast<double>(rambo_factorial(n - 3) * rambo_factorial(n - 4));
    const double Vn = pow(PEPPER_PI_2, n - 3) * pow(wi, 2 * (n - 2) - 4) /
                          gamma_product * dlips;
    ps_w[i] *= Vn;
  });
}

// Native equivalent of mass_dresser_transform_momenta_kernel.
inline void mass_dresser_transform_momenta(
    double* e, std::size_t e0, std::size_t e1,
    double* px, std::size_t px0, std::size_t px1,
    double* py, std::size_t py0, std::size_t py1,
    double* pz, std::size_t pz0, std::size_t pz1,
    double* y, std::size_t y0, std::size_t y1,
    const int* ptcl, const double* masses,
    double e_cms, double chi_start, double accuracy, int itmax,
    int n_ptcl, int batch_size)
{
  queue().parallel_for(wg64_nd_range(static_cast<std::size_t>(batch_size)),
                       [=](sycl::nd_item<1> item) {
    const std::size_t gi = item.get_global_linear_id();
    if (gi >= static_cast<std::size_t>(batch_size))
      return;
    const int i = static_cast<int>(gi);
    // Transform initial-state momenta
    const int p0 = ptcl[0];
    const int p1 = ptcl[1];
    const double m0 = masses[p0 < 0 ? -p0 : p0];
    const double m1 = masses[p1 < 0 ? -p1 : p1];
    const double pz00 = pz[static_cast<std::size_t>(0) * pz1 + i * pz0];
    const double pz10 = pz[static_cast<std::size_t>(1) * pz1 + i * pz0];
    pz[static_cast<std::size_t>(0) * pz1 + i * pz0] = -std::sqrt(pz00 * pz00 - m0 * m0);
    pz[static_cast<std::size_t>(1) * pz1 + i * pz0] = std::sqrt(pz10 * pz10 - m1 * m1);

    // Stash final-state energies (they are recomputed below) into y.
    for (int p = 2; p < n_ptcl; ++p) {
      const double ep = e[static_cast<std::size_t>(p) * e1 + i * e0];
      y[static_cast<std::size_t>(p - 2) * y1 + i * y0] = ep * ep;
    }

    // Numerically determine chi of (4.2) in CPC 40 (1986) 359-373
    double chi = chi_start;
    int it = 0;
    while (true) {
      double f0 = -e_cms;
      double g0 = 0.0;
      const double chi2 = chi * chi;
      for (int p = 2; p < n_ptcl; ++p) {
        const int ptc = ptcl[p];
        const double m = masses[ptc < 0 ? -ptc : ptc];
        const double yp = y[static_cast<std::size_t>(p - 2) * y1 + i * y0];
        const double ep = std::sqrt(m * m + chi2 * yp);
        e[static_cast<std::size_t>(p) * e1 + i * e0] = ep;
        f0 += ep;
        g0 += yp / ep;
      }
      if (std::abs(f0) < accuracy)
        break;
      it++;
      if (it > itmax)
        break;
      chi -= f0 / (chi * g0);
    }

    // Transform massless momenta to massive momenta according to (4.2)
    for (int p = 2; p < n_ptcl; ++p) {
      px[static_cast<std::size_t>(p) * px1 + i * px0] *= chi;
      py[static_cast<std::size_t>(p) * py1 + i * py0] *= chi;
      pz[static_cast<std::size_t>(p) * pz1 + i * pz0] *= chi;
    }
  });
}

// Native equivalent of mass_dresser_update_ps_w_kernel.
inline void mass_dresser_update_ps_w(
    double* ps_w, const double* w,
    const double* e, std::size_t e0, std::size_t e1,
    const double* px, std::size_t px0, std::size_t px1,
    const double* py, std::size_t py0, std::size_t py1,
    const double* pz, std::size_t pz0, std::size_t pz1,
    double e_cms, int n_ptcl, int batch_size)
{
  queue().parallel_for(wg64_nd_range(static_cast<std::size_t>(batch_size)),
                       [=](sycl::nd_item<1> item) {
    const std::size_t gi = item.get_global_linear_id();
    if (gi >= static_cast<std::size_t>(batch_size))
      return;
    const int i = static_cast<int>(gi);
    if (w[i] == 0.0)
      return;
    // Eq. (4.11) in CPC 40 (1986) 359-373
    double ksum = 0.0;
    double kprod = 1.0;
    double k2sum = 0.0;
    for (int p = 2; p < n_ptcl; ++p) {
      const double pxp = px[static_cast<std::size_t>(p) * px1 + i * px0];
      const double pyp = py[static_cast<std::size_t>(p) * py1 + i * py0];
      const double pzp = pz[static_cast<std::size_t>(p) * pz1 + i * pz0];
      const double ep = e[static_cast<std::size_t>(p) * e1 + i * e0];
      const double k = std::sqrt(pxp * pxp + pyp * pyp + pzp * pzp);
      ksum += k;
      kprod *= k / ep;
      k2sum += k * k / ep;
    }
    ps_w[i] *= pow(ksum / e_cms, 2 * (n_ptcl - 2) - 3) * kprod / k2sum * e_cms;
  });
}

} // namespace pepper::sycl_engine

#endif // PEPPER_HAS_NATIVE_SYCL
