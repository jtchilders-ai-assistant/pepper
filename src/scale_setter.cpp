// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "scale_setter.h"
#include "event_handle.h"
#include "math.h"
#include "scale_setter_kernel.h"
#include "sm.h"
#include "sycl_engine/sycl_scale_setter.h"


/// Scale setter factory function {{{

std::unique_ptr<Scale_setter> create_scale_setter(const std::string& spec)
{
  if (spec == "m_Z^2") {
    return std::make_unique<Fixed_scale_setter>(square(sm_properties::getInstance().hmass(Z)));
  }
  if (spec == "m_W^2") {
    return std::make_unique<Fixed_scale_setter>(square(sm_properties::getInstance().hmass(W)));
  }
  if (spec == "m_t^2") {
    return std::make_unique<Fixed_scale_setter>(square(sm_properties::getInstance().hmass(TOP_QUARK)));
  }
  if (spec == "H_Tp^2") {
    return std::make_unique<Htp2_scale_setter>();
  }
  if (spec == "H_Tp^2/2") {
    return std::make_unique<Htp2_2_scale_setter>();
  }
  if (spec == "H_T^2/2") {
    return std::make_unique<Ht2_2_scale_setter>();
  }
  if (spec == "H_TM^2/2") {
    return std::make_unique<Htm2_2_scale_setter>();
  }
  throw std::invalid_argument {"Unknown scale setter: " + spec};
}


/// Fixed scale setter implementation {{{

Fixed_scale_setter::Fixed_scale_setter(double _mu2) : mu2 {_mu2} {}

void Fixed_scale_setter::fill_scales(Event_handle& evt) const
{
  const auto& _mu2 = mu2;
#if PEPPER_HAS_NATIVE_SYCL
  pepper::sycl_engine::fixed_scale_setter(evt.device.mu2.data(),
                                          static_cast<std::size_t>(evt.h.batch_size),
                                          _mu2);
#else
  RUN_KERNEL(fixed_scale_setter_kernel, evt, _mu2);
#endif
}


/// H_Tp^2 scale setter implementation {{{

void Htp2_scale_setter::fill_scales(Event_handle& evt) const
{
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  pepper::sycl_engine::htp_scale_setter(
      d.e.data(), d.e.stride(0), d.e.stride(1),
      d.px.data(), d.px.stride(0), d.px.stride(1),
      d.py.data(), d.py.stride(0), d.py.stride(1),
      d.pz.data(), d.pz.stride(0), d.pz.stride(1),
      d.ptcl.data(), d.w.data(), d.mu2.data(),
      evt.h.n_ptcl, static_cast<std::size_t>(evt.h.batch_size), false);
#else
  RUN_KERNEL(htp2_scale_setter_kernel, evt);
#endif
}

/// H_Tp^2/2 scale setter implementation {{{


void Htp2_2_scale_setter::fill_scales(Event_handle& evt) const
{
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  pepper::sycl_engine::htp_scale_setter(
      d.e.data(), d.e.stride(0), d.e.stride(1),
      d.px.data(), d.px.stride(0), d.px.stride(1),
      d.py.data(), d.py.stride(0), d.py.stride(1),
      d.pz.data(), d.pz.stride(0), d.pz.stride(1),
      d.ptcl.data(), d.w.data(), d.mu2.data(),
      evt.h.n_ptcl, static_cast<std::size_t>(evt.h.batch_size), true);
#else
  RUN_KERNEL(htp2_2_scale_setter_kernel, evt);
#endif
}

/// H_T^2/2 scale setter implementation {{{


void Ht2_2_scale_setter::fill_scales(Event_handle& evt) const
{
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  pepper::sycl_engine::ht2_2_scale_setter(
      d.px.data(), d.px.stride(0), d.px.stride(1),
      d.py.data(), d.py.stride(0), d.py.stride(1),
      d.w.data(), d.mu2.data(),
      evt.h.n_ptcl, static_cast<std::size_t>(evt.h.batch_size));
#else
  RUN_KERNEL(ht2_2_scale_setter_kernel, evt);
#endif
}


/// H_{T,M}^2/2 scale setter implementation {{{

void Htm2_2_scale_setter::fill_scales(Event_handle& evt) const
{
#if PEPPER_HAS_NATIVE_SYCL
  const auto& d = evt.device;
  pepper::sycl_engine::htm2_2_scale_setter(
      d.e.data(), d.e.stride(0), d.e.stride(1),
      d.px.data(), d.px.stride(0), d.px.stride(1),
      d.py.data(), d.py.stride(0), d.py.stride(1),
      d.pz.data(), d.pz.stride(0), d.pz.stride(1),
      d.w.data(), d.mu2.data(),
      evt.h.n_ptcl, static_cast<std::size_t>(evt.h.batch_size));
#else
  RUN_KERNEL(htm2_2_scale_setter_kernel, evt);
#endif
}
