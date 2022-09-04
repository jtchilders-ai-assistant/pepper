#include "rambo.h"
#include "event_data.h"
#include "mass_dresser_kernel.h"
#include "massless_rambo_kernel.h"
#include "process.h"
#include "vec3.h"

#include <array>

Rambo::Rambo(Process& proc, double e_cms)
    : massless_rambo {e_cms}, mass_dresser {proc, e_cms}
{
  is_massive_case = false;
  for (int p {2}; p < proc.n_ptcl(); ++p) {
    const double m {mass(proc[p])};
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

  // TODO: Later, there will be no need to copy back into host memory,
  // but for now, we need this for our iterative porting.
  evt.pull_weights_from_device();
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

void Massless_rambo::fill_momenta(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int i {0}; i < evt.batch_size(); ++i) {
    massless_rambo_fill_momenta_kernel(evt, i, e_cms);
  }
  const auto t1 = std::chrono::high_resolution_clock::now();
  fill_momenta_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

void Massless_rambo::update_weights(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int i {0}; i < evt.batch_size(); ++i) {
    massless_rambo_update_weights_kernel(evt, i, e_cms);
  }
  const auto t1 = std::chrono::high_resolution_clock::now();
  update_weights_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

#endif

Mass_dresser::Mass_dresser(Process& proc, double e_cms)
{
  double m_total {0.0};
  for (int p {2}; p < proc.n_ptcl(); p++) {
    m_total += mass(proc[p]);
  }
  h.e_cms = e_cms;
  h.chi_start = std::sqrt(1.0 - (m_total / e_cms) * (m_total / e_cms));
  h.accuracy = 1e-14 * e_cms;
  initialise_device_data();
}

#if !CUDA_FOUND

Mass_dresser::~Mass_dresser()
{
  VERBOSE("Mass dressing loop duration: ", transform_momenta_duration.count() * 1e-6, " s");
}

void Mass_dresser::initialise_device_data() {}

void Mass_dresser::transform_momenta(Event_data& evt) const
{
  const auto t0 = std::chrono::high_resolution_clock::now();
  for (int i {0}; i < evt.batch_size(); ++i) {
    mass_dresser_transform_momenta_kernel(evt, i, h);
  }
  const auto t1 = std::chrono::high_resolution_clock::now();
  transform_momenta_duration +=
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0);
}

#endif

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
    for (int p {2}; p < evt.n_ptcl(); p++) {
      const double k {std::sqrt(evt.px(i, p) * evt.px(i, p) +
                                evt.py(i, p) * evt.py(i, p) +
                                evt.pz(i, p) * evt.pz(i, p))};
      ksum += k;
      kprod *= k / evt.e(i, p);
      k2sum += k * k / evt.e(i, p);
    }
    evt.w(i) *= pow(ksum / h.e_cms, 2 * (evt.n_ptcl() - 2) - 3) * kprod / k2sum;
  }
}
