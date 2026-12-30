// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "rambo.h"
#include "citations.h"
#include "event_handle.h"
#include "kernel_macros.h"
#include "mass_dresser_kernel.h"
#include "massless_rambo_kernel.h"
#include "flavour_process.h"
#include "sycl_engine/sycl_rambo.h"
#include "sycl_engine/sycl_context.h"

#include <array>

Rambo::Rambo(const Flavour_process& proc, double _e_cms)
    : Phase_space_generator {_e_cms},
      massless_rambo {proc, _e_cms},
      mass_dresser {proc, _e_cms}
{
  Citations::register_citation("Rambo", "Kleiss:1985gy");
  is_massive_case = false;
  for (int p {2}; p < proc.n_ptcl(); ++p) {
    const double m {sm_properties::getInstance().hmass(proc[p])};
    if (m != 0.0) {
      is_massive_case = true;
      break;
    }
  }
}

void Rambo::fill_p_and_do_first_ps_w_update(Event_handle& evt) const
{
  if (!fixed_momenta.empty()) {
    fill_fixed_momenta(evt);
  } else {
    massless_rambo.fill_p_and_do_first_ps_w_update(evt);
    if (is_massive_case)
      mass_dresser.transform_momenta(evt);
  }
  // No host-side fence: the default Kokkos/SYCL queue is in-order, so
  // subsequently enqueued work observes these writes without a host sync.
}

void Rambo::do_second_ps_w_update(Event_handle& evt) const
{
  massless_rambo.do_second_ps_w_update(evt);
  if (is_massive_case)
    mass_dresser.update_ps_w(evt);
}

void Rambo::fill_fixed_momenta(Event_handle& evt) const
{
  const size_t n {fixed_momenta.size()};
  for (size_t p {0}; p < n; ++p) {
    for (int i {0}; i < evt.h.batch_size; ++i) {
      evt.h.e(i, p) = fixed_momenta[p][0];
      evt.h.px(i, p) = fixed_momenta[p][1];
      evt.h.py(i, p) = fixed_momenta[p][2];
      evt.h.pz(i, p) = fixed_momenta[p][3];
    }
  }
  evt.push_momenta_to_device();
}

Massless_rambo::Massless_rambo(const Flavour_process& proc, double _e_cms)
    : Phase_space_generator {_e_cms},
      _n_ptcl {proc.n_ptcl()}
{
}

void Massless_rambo::fill_p_and_do_first_ps_w_update(Event_handle& evt) const
{
  const auto& _e_cms = e_cms;
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  pepper::sycl_engine::massless_rambo_fill_p_and_do_first_ps_w_update(
      d.e.data(), d.e.stride(0), d.e.stride(1),
      d.px.data(), d.px.stride(0), d.px.stride(1),
      d.py.data(), d.py.stride(0), d.py.stride(1),
      d.pz.data(), d.pz.stride(0), d.pz.stride(1),
      d.x1.data(), d.x2.data(), d._r.data(),
      _n_ptcl, _e_cms, static_cast<int>(d.e.extent(0)));
#else
  RUN_KERNEL(massless_rambo_fill_p_and_do_first_ps_w_update_kernel, evt,
             _e_cms);
#endif
}

void Massless_rambo::do_second_ps_w_update(Event_handle& evt) const
{
  const auto& _e_cms = e_cms;
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  pepper::sycl_engine::massless_rambo_do_second_ps_w_update(
      d.ps_w.data(), d.w.data(), d.x1.data(), d.x2.data(),
      _n_ptcl, _e_cms, static_cast<int>(d.ps_w.extent(0)));
#else
  RUN_KERNEL(massless_rambo_do_second_ps_w_update_kernel, evt, _e_cms);
#endif
}

Mass_dresser::Mass_dresser(const Flavour_process& proc, double e_cms):
    d_data("massdresser_data"),
    h_data(Kokkos::create_mirror_view(d_data))
{
  double m_total {0.0};
  for (int p {2}; p < proc.n_ptcl(); p++) {
    m_total += sm_properties::getInstance().hmass(proc[p]);
  }
  h_data().e_cms = e_cms;
  h_data().chi_start = std::sqrt(1.0 - (m_total / e_cms) * (m_total / e_cms));
  h_data().accuracy = 1e-14 * e_cms;
  Kokkos::deep_copy(d_data,h_data);
}

void Mass_dresser::transform_momenta(Event_handle& evt) const
{
  const auto& dd = d_data;
  const auto& smprop = sm_properties::getInstance();
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  pepper::sycl_engine::mass_dresser_transform_momenta(
      d.e.data(), d.e.stride(0), d.e.stride(1),
      d.px.data(), d.px.stride(0), d.px.stride(1),
      d.py.data(), d.py.stride(0), d.py.stride(1),
      d.pz.data(), d.pz.stride(0), d.pz.stride(1),
      d.y.data(), d.y.stride(0), d.y.stride(1),
      d.ptcl.data(), smprop.MASSES.data(),
      dd().e_cms, dd().chi_start, dd().accuracy, dd().itmax,
      d.n_ptcl, static_cast<int>(d.e.extent(0)));
#else
  RUN_KERNEL(mass_dresser_transform_momenta_kernel, evt, dd, smprop);
#endif
}

void Mass_dresser::update_ps_w(Event_handle& evt) const
{
  const auto& dd = d_data;
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  pepper::sycl_engine::mass_dresser_update_ps_w(
      d.ps_w.data(), d.w.data(),
      d.e.data(), d.e.stride(0), d.e.stride(1),
      d.px.data(), d.px.stride(0), d.px.stride(1),
      d.py.data(), d.py.stride(0), d.py.stride(1),
      d.pz.data(), d.pz.stride(0), d.pz.stride(1),
      dd().e_cms, d.n_ptcl, static_cast<int>(d.e.extent(0)));
#else
  RUN_KERNEL(mass_dresser_update_ps_w_kernel, evt, dd);
#endif
}
