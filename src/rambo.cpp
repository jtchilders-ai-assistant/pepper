#include "rambo.h"
#include "event_data.h"
#include "massless_rambo_kernel.h"
#include "math.h"
#include "vec3.h"

#include <array>

Rambo::Rambo(int n, double e_cms, const std::vector<double>& _masses)
    : massless_rambo {n, e_cms}, mass_dresser {n, e_cms, _masses}
{
  is_massive_case = false;
  for (const auto m : _masses) {
    if (m != 0.0) {
      is_massive_case = true;
      break;
    }
  }
  _flux_factor = 1.0 / (2 * e_cms * e_cms);
}

void Rambo::fill_momenta(Event_data& evt) const
{
  if (!fixed_momenta.empty()) {
    fill_fixed_momenta(evt);
  } else {
    massless_rambo.fill_momenta(evt);
    if (is_massive_case)
      mass_dresser.transform_momenta(evt);
  }

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  evt.pull_momenta_from_device();
}

void Rambo::update_weights(Event_data& evt) const
{
  massless_rambo.update_weights(evt);
  if (is_massive_case)
    mass_dresser.update_weights(evt);
}

#if !CUDA_FOUND
void Rambo::fill_fixed_momenta(Event_data& evt) const
{
  const size_t n {fixed_momenta.size()};
  for (size_t p {0}; p < n; ++p) {
    for (int i {0}; i < evt.batch_size(); ++i) {
      evt.e(i, p) = fixed_momenta[p][0];
      evt.px(i, p) = fixed_momenta[p][1];
      evt.py(i, p) = fixed_momenta[p][2];
      evt.pz(i, p) = fixed_momenta[p][3];
    }
  }
}
#endif

Massless_rambo::Massless_rambo(int _n, double _e_cms)
    : n {_n}, e_cms {_e_cms}, gamma_product {static_cast<double>(
                                  factorial(n - 3) * factorial(n - 4))}
{
}

#if !CUDA_FOUND
void Massless_rambo::fill_momenta(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int i {0}; i < evt.batch_size(); ++i) {
    massless_rambo_fill_momenta_kernel(evt, i, n, e_cms);
  }
  const auto t1 = std::chrono::high_resolution_clock::now();
  fill_momenta_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}
#endif

void Massless_rambo::update_weights(Event_data& evt) const
{
  for (int i {0}; i < evt.batch_size(); ++i) {
    if (evt.w(i) == 0.0)
      continue;
    // Corresponds to (2.14) in Computer Physics Communications 40 (1986)
    // 359—373
    const double w = sqrt(evt.x1(i) * evt.x2(i)) * e_cms;
    const double dlips = pow(2 * M_PI, 4) * 1. / pow(2 * M_PI, 3 * (n - 2));
    const double Vn =
        pow(M_PI / 2., n - 3) * pow(w, 2 * (n - 2) - 4) / gamma_product * dlips;
    evt.w(i) *= Vn;
  }
}

Mass_dresser::Mass_dresser(int _n, double _e_cms,
                           const std::vector<double>& _masses)
    : n {_n}, e_cms {_e_cms}, accuracy {1e-14 * e_cms}, masses {_masses},
      energies(masses.size(), 0.0)
{
  // TODO: If we never need the incoming particle masses and energies, don't
  // store them.
  double m_total {0.0};
  for (int p {2}; p < n; p++) {
    m_total += masses[p];
  }
  chi_start = std::sqrt(1.0 - (m_total / e_cms) * (m_total / e_cms));
}

void Mass_dresser::transform_momenta(Event_data& evt) const
{
  for (int i {0}; i < evt.batch_size(); ++i) {

    // Transform initial-state momenta
    evt.pz(i, 0) = -std::sqrt(evt.pz(i, 0) * evt.pz(i, 0) - masses[0] * masses[0]);
    evt.pz(i, 1) = std::sqrt(evt.pz(i, 1) * evt.pz(i, 1) - masses[1] * masses[1]);

    // Numerically determine chi of (4.2) in Computer Physics Communications 40
    // (1986) 359—373
    double chi = chi_start;
    int it {0};
    while (true) {
      double f0 {-e_cms};
      double g0 {0.0};
      const double chi2 {chi * chi};
      for (int p {2}; p < n; p++) {
        const double massless_e2 {evt.e(i, p) * evt.e(i, p)};
        energies[p] = std::sqrt(masses[p] * masses[p] + chi2 * massless_e2);
        f0 += energies[p];
        g0 += massless_e2 / energies[p];
      }
      if (std::abs(f0) < accuracy)
        break;
      it++;
      if (it > itmax)
        break;
      chi -= f0 / (chi * g0);
    }

    // Transform massless momenta to massive momenta according to (4.2) in
    // Computer Physics Communications 40 (1986) 359—373
    for (int p {2}; p < n; p++) {
      evt.e(i, p) = energies[p];
      evt.px(i, p) *= chi;
      evt.py(i, p) *= chi;
      evt.pz(i, p) *= chi;
    }
  }
}

void Mass_dresser::update_weights(Event_data& evt) const
{
  for (int i {0}; i < evt.batch_size(); ++i) {
    if (evt.w(i) == 0.0)
      continue;
    // Calculate terms of (4.11) in Computer Physics Communications 40 (1986)
    // 359—373
    double ksum {0.0};
    double kprod {0.0};
    double k2sum {0.0};
    for (int p {2}; p < n; p++) {
      const double k {std::sqrt(evt.px(i, p) * evt.px(i, p) +
                                evt.py(i, p) * evt.py(i, p) +
                                evt.pz(i, p) * evt.pz(i, p))};
      ksum += k;
      kprod *= k / evt.e(i, p);
      k2sum += k * k / evt.e(i, p);
    }
    evt.w(i) *= pow(ksum / e_cms, 2 * (n - 2) - 3) * kprod / k2sum;
  }
}
