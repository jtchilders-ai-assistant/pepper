#ifndef MASS_DRESSER_KERNEL_H
#define MASS_DRESSER_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"
#include "rambo.h"
#include <cmath>
#include <vector>

CUDA_CALLABLE inline void
mass_dresser_transform_momenta_kernel(KERNEL_EVT_DATA_T& evt, int i,
                                      const detail::Mass_dresser_data& data)
{
  // Transform initial-state momenta
  evt.pz(i, 0) = -std::sqrt(evt.pz(i, 0) * evt.pz(i, 0) -
                            mass(evt.ptcl(0)) * mass(evt.ptcl(0)));
  evt.pz(i, 1) = std::sqrt(evt.pz(i, 1) * evt.pz(i, 1) -
                           mass(evt.ptcl(1)) * mass(evt.ptcl(1)));

  // Numerically determine chi of (4.2) in Computer Physics Communications 40
  // (1986) 359—373
  double chi = data.chi_start;
  int it {0};
  while (true) {
    double f0 {-data.e_cms};
    double g0 {0.0};
    const double chi2 {chi * chi};
    for (int p {2}; p < evt.n_ptcl(); p++) {
      const double massless_e2 {evt.e(i, p) * evt.e(i, p)};
      evt.e(i, p) =
          std::sqrt(mass(evt.ptcl(p)) * mass(evt.ptcl(p)) + chi2 * massless_e2);
      f0 += evt.e(i, p);
      g0 += massless_e2 / evt.e(i, p);
    }
    if (std::abs(f0) < data.accuracy)
      break;
    it++;
    if (it > data.itmax)
      break;
    chi -= f0 / (chi * g0);
  }

  // Transform massless momenta to massive momenta according to (4.2) in
  // Computer Physics Communications 40 (1986) 359—373
  for (int p {2}; p < evt.n_ptcl(); p++) {
    evt.px(i, p) *= chi;
    evt.py(i, p) *= chi;
    evt.pz(i, p) *= chi;
  }
}
DEFINE_CUDA_KERNEL_NARGS_1(mass_dresser_transform_momenta_kernel,
                           const detail::Mass_dresser_data&, data)

CUDA_CALLABLE inline void
mass_dresser_update_weights_kernel(KERNEL_EVT_DATA_T& evt, int i,
                                   const detail::Mass_dresser_data& data)
{
  if (evt.w(i) == 0.0)
    return;
  // Calculate terms of (4.11) in Computer Physics Communications 40 (1986)
  // 359—373
  double ksum {0.0};
  double kprod {0.0};
  double k2sum {0.0};
  for (int p {2}; p < evt.n_ptcl(); p++) {
    const double k {std::sqrt(evt.px(i, p) * evt.px(i, p) +
                              evt.py(i, p) * evt.py(i, p) +
                              evt.pz(i, p) * evt.pz(i, p))};
    ksum += k;
    kprod *= k / evt.e(i, p);
    k2sum += k * k / evt.e(i, p);
  }
  evt.w(i) *= pow(ksum / data.e_cms, 2 * (evt.n_ptcl() - 2) - 3) * kprod / k2sum;
}
DEFINE_CUDA_KERNEL_NARGS_1(mass_dresser_update_weights_kernel,
                           const detail::Mass_dresser_data&, data)

#endif
