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
#include "print.h"
#include "scale_setter_kernel.h"
#include "sm.h"

#include <stdexcept>


/// Scale setter factory function {{{

std::unique_ptr<Scale_setter>
create_scale_setter(Pepper::Scale_setter_spec spec)
{
  INFO("Scale setter: ", to_string(spec));
  const double d {spec.divisor};
  switch (spec.kind) {
  case Pepper::Scale_setter_kind::m_Z2:
    return std::make_unique<Fixed_scale_setter>(
        square(sm_properties::getInstance().hmass(Z)) / d);
  case Pepper::Scale_setter_kind::m_W2:
    return std::make_unique<Fixed_scale_setter>(
        square(sm_properties::getInstance().hmass(W)) / d);
  case Pepper::Scale_setter_kind::m_t2:
    return std::make_unique<Fixed_scale_setter>(
        square(sm_properties::getInstance().hmass(TOP_QUARK)) / d);
  case Pepper::Scale_setter_kind::hadronic_H_T2:
    return std::make_unique<Hadronic_ht2_scale_setter>(d);
  case Pepper::Scale_setter_kind::inclusive_H_T2:
    return std::make_unique<Inclusive_ht2_scale_setter>(d);
  case Pepper::Scale_setter_kind::H_Tp2:
    return std::make_unique<Htp2_scale_setter>(d);
  case Pepper::Scale_setter_kind::H_TM2:
    return std::make_unique<Htm2_scale_setter>(d);
  case Pepper::Scale_setter_kind::H_TMp2:
    return std::make_unique<Htmp2_scale_setter>(d);
  case Pepper::Scale_setter_kind::Sherpa_default_hh:
    return std::make_unique<Sherpa_default_hh_scale_setter>(d);
  case Pepper::Scale_setter_kind::Sherpa_ttbar:
    return std::make_unique<Sherpa_ttbar_scale_setter>(d);
  }
  throw std::invalid_argument {"Unknown scale setter kind: "
                               + to_string(spec.kind)};
}

int scale_setter_n_random_numbers(Pepper::Scale_setter_spec spec)
{
  return (spec.kind == Pepper::Scale_setter_kind::Sherpa_ttbar) ? 1 : 0;
}


/// Fixed scale setter implementation {{{

Fixed_scale_setter::Fixed_scale_setter(double _mu2) : mu2 {_mu2} {}

void Fixed_scale_setter::fill_scales(Event_handle& evt) const
{
  const auto& _mu2 = mu2;
  RUN_KERNEL(fixed_scale_setter_kernel, evt, _mu2);
}


/// H_T family implementations {{{

void Htp2_scale_setter::fill_scales(Event_handle& evt) const
{
  const double d {divisor};
  RUN_KERNEL(htp2_scale_setter_kernel, evt, d);
}

void Htmp2_scale_setter::fill_scales(Event_handle& evt) const
{
  const double d {divisor};
  RUN_KERNEL(htmp2_scale_setter_kernel, evt, d);
}

void Hadronic_ht2_scale_setter::fill_scales(Event_handle& evt) const
{
  const double d {divisor};
  RUN_KERNEL(hadronic_ht2_scale_setter_kernel, evt, d);
}

void Inclusive_ht2_scale_setter::fill_scales(Event_handle& evt) const
{
  const double d {divisor};
  RUN_KERNEL(inclusive_ht2_scale_setter_kernel, evt, d);
}

void Htm2_scale_setter::fill_scales(Event_handle& evt) const
{
  const double d {divisor};
  RUN_KERNEL(htm2_scale_setter_kernel, evt, d);
}


/// Sherpa default core scale setter (hh) implementation {{{

void Sherpa_default_hh_scale_setter::fill_scales(Event_handle& evt) const
{
  const double d {divisor};
  RUN_KERNEL(sherpa_default_hh_scale_setter_kernel, evt, d);
}


/// Sherpa TTBar core scale setter implementation {{{

void Sherpa_ttbar_scale_setter::fill_scales(Event_handle& evt) const
{
  if (evt.h.n_scale_random_numbers < 1)
    throw std::logic_error {
        "The Sherpa_ttbar scale setter needs an event handle with a scale"
        " random number, see scale_setter_n_random_numbers()."};
  // Only used for gg -> QQbar, where it is the mass of the outgoing quarks.
  const double m2 {
      square(sm_properties::getInstance().hmass(evt.h.ptcl(2)))};
  const double d {divisor};
  RUN_KERNEL(sherpa_ttbar_scale_setter_kernel, evt, m2, d);
}
