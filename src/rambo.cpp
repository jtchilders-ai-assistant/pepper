// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "rambo.h"
#include "citations.h"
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
  Citations::register_citation("Rambo", "Kleiss:1985gy");
  is_massive_case = false;
  for (int p {2}; p < proc.n_ptcl(); ++p) {
    const double m {mass(proc[p])};
    if (m != 0.0) {
      is_massive_case = true;
      break;
    }
  }
}

void Rambo::fill_momenta_and_weights(Event_data& evt) const
{
  if (!fixed_momenta.empty()) {
    fill_fixed_momenta(evt);
  } else {
    massless_rambo.fill_momenta_and_weights(evt);
    if (is_massive_case)
      mass_dresser.transform_momenta(evt);
  }
  CUDA_CALL(cudaDeviceSynchronize());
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
      evt.w(i) = 1;
    }
  }
}

#endif

Massless_rambo::Massless_rambo(const Flavour_process& proc, double _e_cms)
    : Phase_space_generator {_e_cms},
      _n_ptcl {proc.n_ptcl()}
{
}

void Massless_rambo::fill_momenta_and_weights(Event_data& evt) const
{
  RUN_KERNEL(massless_rambo_fill_momenta_and_weights_kernel, evt, e_cms);
}

void Massless_rambo::update_weights(Event_data& evt) const
{
  RUN_KERNEL(massless_rambo_update_weights_kernel, evt, e_cms);
}

Mass_dresser::Mass_dresser(const Flavour_process& proc, double e_cms)
{
  detail::Mass_dresser_data _data;
  double m_total {0.0};
  for (int p {2}; p < proc.n_ptcl(); p++) {
    m_total += mass(proc[p]);
  }
  _data.e_cms = e_cms;
  _data.chi_start = std::sqrt(1.0 - (m_total / e_cms) * (m_total / e_cms));
  _data.accuracy = 1e-14 * e_cms;
#if CUDA_FOUND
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
}

void Mass_dresser::transform_momenta(Event_data& evt) const
{
  RUN_KERNEL(mass_dresser_transform_momenta_kernel, evt, *data);
}

void Mass_dresser::update_weights(Event_data& evt) const
{
  RUN_KERNEL(mass_dresser_update_weights_kernel, evt, *data);
}
