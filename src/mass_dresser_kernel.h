#ifndef MASS_DRESSER_KERNEL_H
#define MASS_DRESSER_KERNEL_H

#include "cuda_utilities.h"
#include <cmath>
#include <vector>

template <typename T, typename U>
CUDA_CALLABLE inline void
mass_dresser_transform_momenta_kernel(T& evt, int i, int n, double e_cms,
                                      U& algo_data)
{
  // Transform initial-state momenta
  evt.pz(i, 0) = -std::sqrt(evt.pz(i, 0) * evt.pz(i, 0) -
                            mass(evt.ptcl(0)) * mass(evt.ptcl(0)));
  evt.pz(i, 1) = std::sqrt(evt.pz(i, 1) * evt.pz(i, 1) -
                           mass(evt.ptcl(1)) * mass(evt.ptcl(1)));

  // Numerically determine chi of (4.2) in Computer Physics Communications 40
  // (1986) 359—373
  double chi = algo_data.chi_start;
  int it {0};
  while (true) {
    double f0 {-e_cms};
    double g0 {0.0};
    const double chi2 {chi * chi};
    for (int p {2}; p < n; p++) {
      const double massless_e2 {evt.e(i, p) * evt.e(i, p)};
      evt.e(i, p) =
          std::sqrt(mass(evt.ptcl(p)) * mass(evt.ptcl(p)) + chi2 * massless_e2);
      f0 += evt.e(i, p);
      g0 += massless_e2 / evt.e(i, p);
    }
    if (std::abs(f0) < algo_data.accuracy)
      break;
    it++;
    if (it > algo_data.itmax)
      break;
    chi -= f0 / (chi * g0);
  }

  // Transform massless momenta to massive momenta according to (4.2) in
  // Computer Physics Communications 40 (1986) 359—373
  for (int p {2}; p < n; p++) {
    evt.px(i, p) *= chi;
    evt.py(i, p) *= chi;
    evt.pz(i, p) *= chi;
  }
}

#endif
