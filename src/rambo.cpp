#include "rambo.h"
#include "cuda_utilities.h"
#include "event_data.h"
#include "kernel_macros.h"
#include "mass_dresser_kernel.h"
#include "massless_rambo_kernel.h"
#include "flavour_process.h"

#include <array>

Rambo::Rambo(const Flavour_process& proc, double _e_cms)
    : Phase_space_generator {_e_cms},
      massless_rambo {proc, _e_cms},
      mass_dresser {proc, _e_cms}
{
  is_massive_case = false;
  for (int p {2}; p < proc.n_ptcl(); ++p) {
    const double m {sm_properties::getInstance().hmass(proc[p])};
    if (m != 0.0) {
      is_massive_case = true;
      break;
    }
  }
}

void Rambo::fill_momenta(Event_handle& evt) const
{
  if (!fixed_momenta.empty()) {
    fill_fixed_momenta(evt);
  } else {
    massless_rambo.fill_momenta(evt);
    if (is_massive_case)
      mass_dresser.transform_momenta(evt);
  }
  CUDA_CALL(cudaDeviceSynchronize());
}

void Rambo::update_weights(Event_handle& evt) const
{
  massless_rambo.update_weights(evt);
  if (is_massive_case)
    mass_dresser.update_weights(evt);
}

#if !PEPPER_CUDA_FOUND

void Rambo::fill_fixed_momenta(Event_handle& evt) const
{
  const size_t n {fixed_momenta.size()};
  for (size_t p {0}; p < n; ++p) {
    for (int i {0}; i < evt.host.batch_size; ++i) {
      evt.host.e(i, p) = fixed_momenta[p][0];
      evt.host.px(i, p) = fixed_momenta[p][1];
      evt.host.py(i, p) = fixed_momenta[p][2];
      evt.host.pz(i, p) = fixed_momenta[p][3];
    }
  }
}

#endif

Massless_rambo::Massless_rambo(const Flavour_process& proc, double _e_cms)
    : Phase_space_generator {_e_cms},
      _n_ptcl {proc.n_ptcl()}
{
}

void Massless_rambo::fill_momenta(Event_handle& evt) const
{
  Timer timer;
  const auto& _e_cms = e_cms;
  RUN_TEST2_KERNEL(massless_rambo_fill_momenta_kernel, evt, _e_cms);
  fill_momenta_duration += timer.elapsed();
}

void Massless_rambo::update_weights(Event_handle& evt) const
{
  Timer timer;
  const auto& _e_cms = e_cms;
  RUN_TEST2_KERNEL(massless_rambo_update_weights_kernel, evt, _e_cms);
  update_weights_duration += timer.elapsed();
}

Mass_dresser::Mass_dresser(const Flavour_process& proc, double e_cms)
{
  detail::Mass_dresser_data _data;
  double m_total {0.0};
  for (int p {2}; p < proc.n_ptcl(); p++) {
    m_total += sm_properties::getInstance().hmass(proc[p]);
  }
  _data.e_cms = e_cms;
  _data.chi_start = std::sqrt(1.0 - (m_total / e_cms) * (m_total / e_cms));
  _data.accuracy = 1e-14 * e_cms;
#if PEPPER_CUDA_FOUND
  CUDA_CALL(cudaMalloc((void**)&data, sizeof(detail::Mass_dresser_data)));
  CUDA_CALL(cudaMemcpy(data, &_data, sizeof(detail::Mass_dresser_data),
                       cudaMemcpyHostToDevice));
#else
  data = std::make_unique<detail::Mass_dresser_data>(_data);
#endif
}

Mass_dresser::~Mass_dresser()
{
  CUDA_CALL(cudaFree(data));
  Timing::register_duration("Rambo massive momenta transformation",
                            transform_momenta_duration);
  Timing::register_duration("Rambo massive weight update",
                            update_weights_duration);
}

void Mass_dresser::transform_momenta(Event_handle& evt) const
{
  Timer timer;
  const auto& dd = *data;
  const auto& smprop = sm_properties::getInstance();
  RUN_TEST2_KERNEL(mass_dresser_transform_momenta_kernel, evt, dd, smprop);
  transform_momenta_duration += timer.elapsed();
}

void Mass_dresser::update_weights(Event_handle& evt) const
{
  Timer timer;
  const auto& dd = *data;
  RUN_TEST2_KERNEL(mass_dresser_update_weights_kernel, evt, dd);
  update_weights_duration += timer.elapsed();
}
