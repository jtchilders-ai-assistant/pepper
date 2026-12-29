/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 * SPDX-FileCopyrightText: © 2023 Max Knobbe
 * SPDX-FileCopyrightText: © 2023 Taylor Childers
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_HELICITY_CONFIGURATIONS_H
#define PEPPER_HELICITY_CONFIGURATIONS_H

#include "pepper/policies.h"
#include "compiler_warning_macros.h"
#include "cvec4.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include "bitmask/bitmask.h"
PEPPER_SUPPRESS_WARNINGS_POP
#include "helicity.h"
#include "sm.h"
#include <vector>

class Helicity_configurations_mask;

enum class Helicity_summing_option {
  simple = 0,
  cached = 1<<1,
  parity_symmetric = 1<<2
};
BITMASK_DEFINE_MAX_ELEMENT(Helicity_summing_option, parity_symmetric)
using Helicity_summing_options = bitmask::bitmask<Helicity_summing_option>;
Helicity_summing_options to_helicity_summing_options(const std::string&);

struct Helicity_settings {
  Pepper::Helicity_treatment treatment {Pepper::Helicity_treatment::sampled};
  Helicity_summing_options summing_options {Helicity_summing_option::simple};
  std::string fixed_helicities {""};
  // If you add a member variable, consider to also add it to serialize().
  bool cached_summing() const
  {
    return (treatment == Pepper::Helicity_treatment::summed) &&
           (summing_options & Helicity_summing_option::cached);
  }
  bool parity_symmetric_summing() const
  {
    return (treatment == Pepper::Helicity_treatment::summed) &&
           (summing_options & Helicity_summing_option::parity_symmetric);
  }
  template <class Archive> void serialize(Archive& ar)
  {
    ar(treatment, summing_options, fixed_helicities);
  }
};

class Event_handle;
class Permutations;
class Flavour_process;

enum class Scale_fusion_kind;

class Helicity_configurations {

public:
  Helicity_configurations(const Helicity_settings&, int n_ptcl);
  ~Helicity_configurations();

  const Helicity_settings& settings() const { return _settings; };

  void reset(Event_handle&);
  bool advance(Event_handle&, const Helicity_configurations_mask&);

  /// True when the sampled-helicity draw can be fused with external-state
  /// construction (native fast path only; fixed external currents need the
  /// generic path).
  bool can_fuse_sampled_state() const
  {
    return _settings.treatment == Pepper::Helicity_treatment::sampled &&
           fixed_pol_vec_idx < 0;
  }

  /// Sampled-mode fused replacement for advance() +
  /// precalculate_external_states() + Scale_setter::fill_scales().
  bool advance_fused_sampled(Event_handle&, const Helicity_configurations_mask&,
                             Scale_fusion_kind, double fixed_mu2);

  void precalculate_all_external_states(Event_handle&) const;
  void precalculate_external_states(Event_handle&) const;

  int n_helicities() const { return _n_helicities; }
  double sampling_factor(int n_active) const;

  void debug_current(const Event_handle& evt) const;

  void reset_diagnostics() const { kernel_duration = 0.0; }

  void set_fixed_current(int index, const CVec4&);
  void construct_external_state(Event_handle&,
                                Helicity helicity = Helicity::unset) const;
private:
  Helicity_settings _settings;
  int _n_helicities;
  int fixed_current;
  bool needs_reset;
  int fixed_pol_vec_idx {-1};
  CVec4 fixed_pol_vec;
  mutable double kernel_duration {0};
};

#endif
