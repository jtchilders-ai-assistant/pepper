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
create_scale_setter(Pepper::Scale_setter_kind kind);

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

/// Implement mu2 = H_T'^2 = (m_perp_ll + sum_jets p_perp_jet)^2.
class Htp2_scale_setter : public Scale_setter {
public:
  void fill_scales(Event_handle&) const override;
};

/// Implement mu2 = H_T'^2 / 2 = (m_perp_ll + sum_jets p_perp_jet)^2 / 2.
class Htp2_2_scale_setter : public Scale_setter {
public:
  void fill_scales(Event_handle&) const override;
};

/// Implement mu2 = H_T^2 / 2 = (sum_jets p_perp_jet)^2 / 2.
class Ht2_2_scale_setter : public Scale_setter {
public:
  void fill_scales(Event_handle&) const override;
};

/// Implement mu2 = H_{T,M}^2 / 2 = (sum_ptcls m_perp_ptcl)^2 / 2.
class Htm2_2_scale_setter : public Scale_setter {
public:
  void fill_scales(Event_handle&) const override;
};

/// Reproduces Sherpa's Default_Core_Scale for hh collisions.
/// Higgs-specific scale modifications are not (yet) applied.
class Sherpa_default_hh_scale_setter : public Scale_setter {
public:
  void fill_scales(Event_handle&) const override;
};

#endif
