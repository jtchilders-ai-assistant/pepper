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
#include <cstddef>
#include <vector>

class Helicity_configurations_mask;

/** \brief Helicities fixed for some legs.
 *
 *  Uses the bit convention of the helicity configuration indices: a bit of
 *  `legs` is set for each fixed leg, and the corresponding bit of `conf_bits`
 *  is set if the physical helicity of that leg is positive. This holds for
 *  both incoming and outgoing legs, since calculate_helicity() flips the bits
 *  of the incoming legs, giving the helicities of the corresponding outgoing
 *  (crossed) particles used internally.
 */
struct Fixed_helicities {
  std::size_t legs {0};
  std::size_t conf_bits {0};

  /// Parse the helicities of @p n_ptcl legs, given as one character per leg:
  /// '+' or '-' fix the physical helicity of the leg, while any other
  /// character (by convention '*') leaves it unfixed, i.e. summed over.
  static Fixed_helicities from_string(const char* helicities, int n_ptcl);

  bool operator<(const Fixed_helicities& rhs) const
  {
    return legs < rhs.legs || (legs == rhs.legs && conf_bits < rhs.conf_bits);
  }
};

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

/// A caller-provided current that replaces the external state of one leg
struct Fixed_external_current {
  int ptcl_idx {-1};
  /// Either a single current used for all events of a batch,
  /// or one current per event of the batch.
  std::vector<CVec4> currents;
};

class Helicity_configurations {

public:
  Helicity_configurations(const Helicity_settings&, int n_ptcl);
  ~Helicity_configurations();

  const Helicity_settings& settings() const { return _settings; };

  void reset(Event_handle&);
  bool advance(Event_handle&, const Helicity_configurations_mask&);

  void precalculate_all_external_states(Event_handle&) const;
  void precalculate_external_states(Event_handle&) const;

  int n_helicities() const { return _n_helicities; }
  double sampling_factor(int n_active) const;

  void debug_current(const Event_handle& evt) const;

  void reset_diagnostics() const { kernel_duration = 0.0; }

  /// Replace the external state of leg `index` by the given current for all
  /// events, removing any other fixed current.
  void set_fixed_current(int index, const CVec4&);
  /// Replace the external states of the given legs, see Fixed_external_current.
  void set_fixed_currents(std::vector<Fixed_external_current>);
  void clear_fixed_currents() { fixed_currents.clear(); }
  std::vector<Fixed_external_current>& fixed_external_currents()
  {
    return fixed_currents;
  }
  const std::vector<Fixed_external_current>& fixed_external_currents() const
  {
    return fixed_currents;
  }
  void construct_external_state(Event_handle&,
                                Helicity helicity = Helicity::unset) const;

  /// Restrict the helicity sum to the configurations in which the fixed legs
  /// have the given helicities.
  void set_fixed_helicities(const Fixed_helicities& f)
  {
    fixed_helicities = {f.legs, f.conf_bits & f.legs};
  }
  void clear_fixed_helicities() { fixed_helicities = {}; }

  /// Return the mask restricted to the configurations to be summed over, given
  /// the fixed currents and fixed helicities. With fixed currents, a
  /// configuration enables the sum over the fixed legs' bits, which are hence
  /// cleared.
  Helicity_configurations_mask
  restricted_mask(const Helicity_configurations_mask&) const;
private:
  Helicity_settings _settings;
  int _n_helicities;
  int fixed_current;
  bool needs_reset;
  std::vector<Fixed_external_current> fixed_currents;
  Fixed_helicities fixed_helicities;
  mutable double kernel_duration {0};
};

#endif
