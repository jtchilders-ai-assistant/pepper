/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_SCALE_SETTER_H
#define PEPPER_SCALE_SETTER_H

#include "pepper/policies.h"

#include <memory>

class Event_handle;

/// Abstract class defining the interface for setting scales.
class Scale_setter {
public:
  virtual ~Scale_setter() = default;

  /// Calculate (potentially phase-space dependent) scales for each event in a
  /// batch.
  virtual void fill_scales(Event_handle&) const = 0;

  /// Indicate if the scale is fixed, i.e. not phase-space dependent.
  /// Override in derived classes and return true if this is the case.
  /// This information can then be used by users for optimisations.
  /// fixed_mu2 should only be used if is_fixed returns true.
  virtual bool is_fixed() const { return false; }
  virtual double fixed_mu2() const { return -1.0; }
};

std::unique_ptr<Scale_setter>
create_scale_setter(Pepper::Scale_setter_spec spec);

/// Implement mu2 = const.
class Fixed_scale_setter : public Scale_setter {
public:
  Fixed_scale_setter(double mu2);
  void fill_scales(Event_handle&) const override;
  bool is_fixed() const override { return true; }
  double fixed_mu2() const override { return mu2; }

private:
  double mu2;
};

/// Base for the H_T family, which all share a divisor from `<kind>/<divisor>`.
class Divided_scale_setter : public Scale_setter {
public:
  explicit Divided_scale_setter(double _divisor) : divisor {_divisor} {}

protected:
  double divisor;
};

/// mu2 = H_T'^2 / divisor, H_T' = m_perp_ll + sum_rest p_perp. Sherpa H_Tp2.
class Htp2_scale_setter : public Divided_scale_setter {
public:
  using Divided_scale_setter::Divided_scale_setter;
  void fill_scales(Event_handle&) const override;
};

/// mu2 = H_TM'^2 / divisor, H_TM' = m_perp_ll + sum_rest m_perp.
/// Sherpa H_TMp2.
class Htmp2_scale_setter : public Divided_scale_setter {
public:
  using Divided_scale_setter::Divided_scale_setter;
  void fill_scales(Event_handle&) const override;
};

/// mu2 = (sum_strong p_perp)^2 / divisor. Sherpa hH_T2.
class Hadronic_ht2_scale_setter : public Divided_scale_setter {
public:
  using Divided_scale_setter::Divided_scale_setter;
  void fill_scales(Event_handle&) const override;
};

/// mu2 = (sum_ptcls p_perp)^2 / divisor. Sherpa H_T2.
class Inclusive_ht2_scale_setter : public Divided_scale_setter {
public:
  using Divided_scale_setter::Divided_scale_setter;
  void fill_scales(Event_handle&) const override;
};

/// mu2 = (sum_ptcls m_perp)^2 / divisor. Sherpa H_TM2.
class Htm2_scale_setter : public Divided_scale_setter {
public:
  using Divided_scale_setter::Divided_scale_setter;
  void fill_scales(Event_handle&) const override;
};

/// Reproduces Sherpa's Default_Core_Scale for hh collisions.
/// Higgs-specific scale modifications are not (yet) applied.
class Sherpa_default_hh_scale_setter : public Divided_scale_setter {
public:
  using Divided_scale_setter::Divided_scale_setter;
  void fill_scales(Event_handle&) const override;
};

#endif
