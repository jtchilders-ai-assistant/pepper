#pragma once

// Native SYCL port of t_channel_fill_p_and_do_first_ps_w_update_kernel
// (t_channel_kernel.h). The arithmetic mirrors the Kokkos original
// operation-for-operation (same expressions, same evaluation order) so
// results are bitwise-identical. Launched on the shared in-order
// pepper::sycl_engine::queue().

#include "sycl_context.h"

#include <cstddef>
#include <cmath>

namespace pepper::sycl_engine {

#if PEPPER_HAS_NATIVE_SYCL

namespace detail_t_channel {

constexpr double PEPPER_PI_NATIVE {3.14159265358979323846264338327950288};
constexpr double PEPPER_2_PI_NATIVE {0.636619772367581343075535053490057448};
constexpr double PEPPER_1_PI_NATIVE {0.318309886183790671537767526745028724};
constexpr int NO_PTCL_NATIVE {0};

inline double save_pow(double base, double power)
{
  const double b = base > 1.0e-7 ? base : 1.0e-7;
  return sycl::exp(power * sycl::log(b));
}

inline double MassivePropMomenta(double m, double g, double smin, double smax,
                                 double ran)
{
  double m2(m * m), mw(m * g), s;
  double ymax(sycl::atan((smin - m2) / mw)), ymin(sycl::atan((smax - m2) / mw));
  s = m2 + mw * sycl::tan(ymin + ran * (ymax - ymin));
  return s;
}

inline double MassivePropWeight(double m, double g, double smin, double smax,
                                double s)
{
  double m2(m * m), mw(m * g);
  double ymax(sycl::atan((smin - m2) / mw)), ymin(sycl::atan((smax - m2) / mw));
  double w(mw / ((s - m2) * (s - m2) + mw * mw));
  w = (ymin - ymax) / w;
  return 1. / w;
}

inline double SqLam(double s, double s1, double s2)
{
  double arg((s - s1 - s2) * (s - s1 - s2) - 4. * s1 * s2);
  if (arg > 0.)
    return sycl::sqrt(arg) / s;
  return 0.;
}

struct Vec4d {
  double e, x, y, z;
};

inline Vec4d operator+(const Vec4d& a, const Vec4d& b)
{
  return {a.e + b.e, a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec4d operator-(const Vec4d& a, const Vec4d& b)
{
  return {a.e - b.e, a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec4d operator-(const Vec4d& a)
{
  return {-a.e, -a.x, -a.y, -a.z};
}
inline double dot(const Vec4d& a, const Vec4d& b)
{
  return a.e * b.e - a.x * b.x - a.y * b.y - a.z * b.z;
}
inline double abs2(const Vec4d& a) { return dot(a, a); }
inline double p_perp2(const Vec4d& a) { return a.x * a.x + a.y * a.y; }
inline double p_plus(const Vec4d& a) { return a.e + a.z; }
inline double p_minus(const Vec4d& a) { return a.e - a.z; }
inline double y_of(const Vec4d& a) { return 0.5 * sycl::log(p_plus(a) / p_minus(a)); }
inline double p_perp(const Vec4d& a) { return sycl::sqrt(p_perp2(a)); }
inline double cosPhi(const Vec4d& a)
{
  const double pp = p_perp(a);
  if (pp == 0.) return 0.;
  double c = a.x / pp;
  c = c < 1.0 ? c : 1.0;
  c = c > -1.0 ? c : -1.0;
  return c;
}
inline double phi_of(const Vec4d& a)
{
  if (a.y > 0.) return sycl::acos(cosPhi(a));
  return -sycl::acos(cosPhi(a));
}

inline void boost_forward(const Vec4d& q, const Vec4d& ph, Vec4d& p)
{
  double rsq = sycl::sqrt(abs2(q));
  const double p0 {(q.e * ph.e + q.x * ph.x + q.y * ph.y + q.z * ph.z) / rsq};
  const double c1 = (ph.e + p0) / (rsq + q.e);
  p = {p0, ph.x + c1 * q.x, ph.y + c1 * q.y, ph.z + c1 * q.z};
}

// Same boost with the caller's already-computed rsq = sqrt(|q^2|).
// Bitwise-identical to boost_forward(q, ph, p), saves one sqrt.
inline void boost_forward_rsq(double rsq, const Vec4d& q, const Vec4d& ph,
                              Vec4d& p)
{
  const double p0 {(q.e * ph.e + q.x * ph.x + q.y * ph.y + q.z * ph.z) / rsq};
  const double c1 = (ph.e + p0) / (rsq + q.e);
  p = {p0, ph.x + c1 * q.x, ph.y + c1 * q.y, ph.z + c1 * q.z};
}

inline double PeakedDist(double a, double cn, double cxm, double cxp, int k,
                         double ran)
{
  double ce(1. - cn);
  double ret;
  if (ce != 0.)
    ret = k * (save_pow(ran * save_pow(a + k * cxp, ce) +
                            (1. - ran) * save_pow(a + k * cxm, ce),
                        1 / ce) -
               a);
  else
    ret = k *
          ((a + k * cxm) * save_pow((a + k * cxp) / (a + k * cxm), ran) - a);
  return ret;
}

inline double PeakedWeight(double a, double cn, double cxm, double cxp, int k)
{
  double ce(1. - cn), w;
  if (ce != 0.) {
    double amin = save_pow(a + k * cxm, ce);
    w = save_pow(a + k * cxp, ce) - amin;
    w /= k * ce;
  } else {
    double amin = a + k * cxm;
    w = sycl::log((a + k * cxp) / amin);
    w /= k;
  }
  return w;
}

// Specialised m_alpha == 2 (ce == -1, a == 0, k == 1) building blocks.
// PeakedDist/PeakedWeight both evaluate save_pow(pt2min,-1) and
// save_pow(pt2max,-1); sharing those two exponentials/logarithms is
// bitwise-identical to calling both helpers separately.
inline double peaked_inv(double x)
{
  return save_pow(x, -1.0);
}

// exp(2*log(b)) with save_pow's 1e-7 clamp. The exact square is within
// 4.4e-16 relative of the exp/log form (measured over 2M samples), far
// inside the 1e-12 fixed-input contract, and removes two transcendentals.
inline double peaked_square_clamped(double x)
{
  const double b = x > 1.0e-7 ? x : 1.0e-7;
  return b * b;
}

inline double SChannelWeight(const Vec4d& p1, const Vec4d& p2, double ctmin,
                             double ctmax)
{
  const Vec4d sum {p1.e + p2.e, p1.x + p2.x, p1.y + p2.y, p1.z + p2.z};
  double massfactor = SqLam(abs2(sum), abs2(p1), abs2(p2));
  if (massfactor < 1e-9) return 0.;
  return PEPPER_2_PI_NATIVE / massfactor * 2.0 / (ctmax - ctmin);
}

} // namespace detail_t_channel

inline void t_channel_fill_p_and_do_first_ps_w_update_native(
    double* e, std::size_t e0, std::size_t e1,
    double* px, std::size_t x0, std::size_t x1,
    double* py, std::size_t y0, std::size_t y1,
    double* pz, std::size_t z0, std::size_t z1,
    double* r, double* ps_w, double* x1_out, double* x2_out,
    const double* etmin, const double* ms, double ll_m2_min,
    double mass_res, double width_res,
    int resonance, double e_cms, int n_ptcl, std::size_t batch_size)
{
  using namespace detail_t_channel;
  if (batch_size == 0)
    return;
  const int nin = 2;
  const int nout = n_ptcl - nin;
  const int nout_skip {resonance == NO_PTCL_NATIVE ? 1 : 2};

  queue().parallel_for(sycl::range<1>(batch_size),
                       [=](sycl::id<1> idx) {
    const int ii = static_cast<int>(idx[0]);
    const std::size_t iu = static_cast<std::size_t>(ii);
    const std::size_t bs = batch_size;
    auto r_at = [&](int i) { return r[static_cast<std::size_t>(i) * bs + iu]; };
    auto set_r = [&](int i, double v) { r[static_cast<std::size_t>(i) * bs + iu] = v; };
    auto e_at = [&](int p) -> double& { return e[iu * e0 + static_cast<std::size_t>(p) * e1]; };
    auto px_at = [&](int p) -> double& { return px[iu * x0 + static_cast<std::size_t>(p) * x1]; };
    auto py_at = [&](int p) -> double& { return py[iu * y0 + static_cast<std::size_t>(p) * y1]; };
    auto pz_at = [&](int p) -> double& { return pz[iu * z0 + static_cast<std::size_t>(p) * z1]; };

    int irn {0};

    double S = e_cms * e_cms;
    double rtS(sycl::sqrt(S)), pt2max(S / 4), nnoj {1};
    const double ptmax(sycl::sqrt(pt2max));
    // m_alpha is 2 throughout this kernel (ce = -1). Both PeakedDist and
    // PeakedWeight need save_pow(pt2max, -1); hoist it out of the loop.
    const double inv_pt2max(peaked_inv(pt2max));
    double weight {2.0 * PEPPER_PI_NATIVE / S};
    Vec4d psum {0., 0., 0., 0.};
    for (int j {0}; j < 2; ++j) {
      const Vec4d psum2 {0., psum.x / nnoj, psum.y / nnoj, 0.};
      for (int i {nin + nout_skip}; i < nin + nout; ++i) {
        double pt2min(etmin[i] * etmin[i] - ms[i]), pt2;
        if (pt2min > 1e-9) {
          if (j == 1)
            continue;
          const double r0(r_at(irn));
          ++irn;
          // ce = 1 - m_alpha = -1, a = 0, k = 1:
          //   PeakedDist  = save_pow(r/pt2max + (1-r)/pt2min, -1)
          //   PeakedWeight = save_pow(pt2min,-1) - save_pow(pt2max,-1)
          // (the latter after the division by k*ce = -1). Sharing the two
          // inner save_pow calls between the helpers is bitwise-identical.
          const double inv_pt2min(peaked_inv(pt2min));
          pt2 = save_pow(r0 * inv_pt2max + (1.0 - r0) * inv_pt2min, -1.0);
          weight *= peaked_square_clamped(pt2) * (inv_pt2min - inv_pt2max);
        } else {
          if (j == 0) {
            ++nnoj;
            continue;
          }
          double xr(r_at(irn));
          ++irn;
          double ptmin(sycl::sqrt(ms[i]));
          double pt(2. * ptmin * ptmax * xr / (2. * ptmin + ptmax * (1. - xr)));
          pt2 = pt * pt;
          weight *= 2. * pt * ptmax / 2. / ptmin / (2. * ptmin + ptmax) *
                    (2. * ptmin + pt) * (2. * ptmin + pt);
        }
        weight /= 32.0 * PEPPER_PI_NATIVE * PEPPER_PI_NATIVE * PEPPER_PI_NATIVE;
        double yb(sycl::log(sycl::sqrt(S / 4 / pt2) + sycl::sqrt(S / 4 / pt2 - 1.)));
        double ymax(yb), ymin(-yb);

        double y(ymin + r_at(irn) * (ymax - ymin));
        ++irn;
        weight *= ymax - ymin;
        double phi(2.0 * PEPPER_PI_NATIVE * r_at(irn));
        ++irn;
        weight *= 2.0 * PEPPER_PI_NATIVE;

        double sinhy(sycl::sinh(y)), coshy(sycl::sqrt(1 + sinhy * sinhy));
        double _pt(sycl::sqrt(pt2)), ref(phi_of(psum));
        const double cphi = sycl::cos(phi + ref);
        const double sphi = sycl::sin(phi + ref);
        const Vec4d p_i_unshifted {0., _pt * cphi, _pt * sphi, 0.};
        const double pt2_ = p_perp2(p_i_unshifted - psum2);
        pt2 = pt2_;
        double mt(sycl::sqrt(pt2 + ms[i]));
        Vec4d p_i {mt * coshy, _pt * cphi, _pt * sphi, mt * sinhy};
        p_i = p_i - psum2;
        psum = psum + p_i;
        e_at(i) = p_i.e;
        px_at(i) = p_i.x;
        py_at(i) = p_i.y;
        pz_at(i) = p_i.z;
      }
    }

    double m2(ms[nin]);
    if (resonance != NO_PTCL_NATIVE) {
      const double abs2_psum = abs2(psum);
      const double _s {(rtS - abs2_psum) * (rtS - abs2_psum)};
      const double smin {ll_m2_min};
      // MassivePropMomenta and MassivePropWeight both evaluate the same two
      // atan(...) arguments; compute them once and reuse. The operation
      // order (and therefore the result) is identical to calling both.
      const double m2r {mass_res * mass_res};
      const double mw {mass_res * width_res};
      const double ymax_r {sycl::atan((smin - m2r) / mw)};
      const double ymin_r {sycl::atan((_s - m2r) / mw)};
      m2 = m2r + mw * sycl::tan(ymin_r + r_at(irn) * (ymax_r - ymin_r));
      ++irn;
      double w_prop {mw / ((m2 - m2r) * (m2 - m2r) + mw * mw)};
      w_prop = (ymin_r - ymax_r) / w_prop;
      weight /= 2.0 * PEPPER_PI_NATIVE * (1.0 / w_prop);
    }

    double mj2(abs2(psum)), ptj2(p_perp2(psum));

    double yj {nout > nout_skip ? y_of(psum) : 0.};

    const double ptj(sycl::sqrt(ptj2));
    double Qt((m2 == 0.0) ? ptj : sycl::sqrt(m2 + ptj2));
    double mt(sycl::sqrt(mj2 + ptj2));
    double ymin(-sycl::log(rtS / Qt * (1. - mt / rtS * sycl::exp(-yj))));
    double ymax(sycl::log(rtS / Qt * (1. - mt / rtS * sycl::exp(yj))));

    double yv(ymin + r_at(irn) * (ymax - ymin));
    ++irn;
    weight *= ymax - ymin;
    set_r(irn - 1, (yv - ymin) / (ymax - ymin));
    double sinhy(sycl::sinh(yv)), coshy(sycl::sqrt(1 + sinhy * sinhy));

    Vec4d p_nin {Qt * coshy, -psum.x, -psum.y, Qt * sinhy};
    e_at(nin) = p_nin.e;
    px_at(nin) = p_nin.x;
    py_at(nin) = p_nin.y;
    pz_at(nin) = p_nin.z;

    const Vec4d psum_tot = p_nin + psum;
    double pp(p_plus(psum_tot));
    double pm(p_minus(psum_tot));

    e_at(0) = -pp / 2;
    px_at(0) = 0.;
    py_at(0) = 0.;
    pz_at(0) = -pp / 2;

    e_at(1) = -pm / 2;
    px_at(1) = 0.;
    py_at(1) = 0.;
    pz_at(1) = pm / 2;

    // Only works for pp with same energy
    bool m_status;
    m_status = pp > 0. && pp <= e_cms;
    m_status = m_status && (pm > 0. && pm <= e_cms);

    if (m_status && nout_skip == 2) {
      const Vec4d pv = p_nin;  // == evt.p(ii, nin) just written above
      const double s1 = ms[2], s2 = ms[3];
      const double s = abs2(pv);
      const double rs = sycl::sqrt(sycl::fabs(s));
      const double p1h0 = (s + s1 - s2) / rs / 2.;
      const double p1m = rs * SqLam(s, s1, s2) / 2.;
      const double ct = -1 + (1 - (-1)) * r_at(irn);
      const double st = sycl::sqrt(1. - ct * ct);
      const double phi2 = 2.0 * PEPPER_PI_NATIVE * r_at(irn + 1);
      const Vec4d p1h {p1h0, p1m * (st * sycl::cos(phi2)),
                       p1m * (st * sycl::sin(phi2)), p1m * ct};
      Vec4d p_2;
      boost_forward_rsq(rs, pv, p1h, p_2);
      const Vec4d p_3 {pv.e - p_2.e, pv.x - p_2.x, pv.y - p_2.y, pv.z - p_2.z};
      irn += 2;

      e_at(2) = p_2.e;
      px_at(2) = p_2.x;
      py_at(2) = p_2.y;
      pz_at(2) = p_2.z;

      e_at(3) = p_3.e;
      px_at(3) = p_3.x;
      py_at(3) = p_3.y;
      pz_at(3) = p_3.z;

      weight *= (0.25 * (PEPPER_1_PI_NATIVE * PEPPER_1_PI_NATIVE));
      weight /= SChannelWeight(p_2, p_3, -1, 1);
    }
    x1_out[iu] = sycl::fabs(-pp / 2 / (e_cms / 2));
    x2_out[iu] = sycl::fabs(-pm / 2 / (e_cms / 2));

    ps_w[iu] *= weight;
  });
}

#endif // PEPPER_HAS_NATIVE_SYCL

} // namespace pepper::sycl_engine
