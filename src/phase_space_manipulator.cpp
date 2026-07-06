// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2023 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "phase_space_manipulator.h"
#include "event_handle.h"
#include "phase_space_manipulator_kernel.h"
#include "utilities.h"

/// Phase space biasing factory function {{{

std::unique_ptr<Phase_space_manipulator>
create_phase_space_manipulator(std::string_view spec)
{
  std::string spec_lc {to_lowercase(spec)};

  // The various factors in the implementation
  // follow the biasing used in:
  // https://inspirehep.net/literature/2146367, Listings 1 and 2

  // The following factor corresponds to Sherpa notation:
  // VAR{PPerp2(p[2] + p[3])) / 400.0}
  if (spec_lc == "zpt2" || spec_lc == "wpt2" || spec_lc == "vpt2")
    return std::make_unique<Vpt_phase_space_biaser>();

  if (spec_lc.find("htp") != std::string::npos) {
    // Currently, there is no biasing function that uses H_T'^2.
    // However, accidentally we introduced `htp2` where `ht2` would have been
    // correct. So, let's accept this error, but correct the user.
    std::string fixed_spec_lc {spec_lc};
    replace_all(fixed_spec_lc, "htp2", "ht2");
    WARN_ONCE("Replacing `htp2` in the phase-space enhance function with `ht2`."
              " Use the correct enhance function `" +
              fixed_spec_lc + "` to remove this warning.");
    spec_lc = fixed_spec_lc;
  }

  // The following factor corresponds to Sherpa notation:
  // VAR{max(pow(sqrt(H_T2) - PPerp(p[2]) - PPerp(p[3]), 2),
  //         PPerp2(p[2] + p[3]))
  //     / 400.0}
  if (spec_lc == "max(ht2,zpt2)" || spec_lc == "max_ht2_zpt2" ||
      spec_lc == "max(ht2,wpt2)" || spec_lc == "max_ht2_wpt2" ||
      spec_lc == "max(ht2,vpt2)" || spec_lc == "max_ht2_vpt2")
    return std::make_unique<Max_ht_vpt_phase_space_biaser>();

  // The following factor corresponds to Sherpa notation:
  // VAR{log10(max(sqrt(H_T2) - PPerp(p[2]) - PPerp(p[3]),
  //               MPerp(p[2] + p[3])))}|1|3.3
  // The transverse scales enter linearly inside the logarithm (not squared),
  // so the biasing factor stays bounded and does not develop the heavy weight
  // tail that `max(ht2,vpt2)` produces for V+jets.
  if (spec_lc == "log(max(ht,zpt))" || spec_lc == "log_max_ht_zpt" ||
      spec_lc == "log(max(ht,wpt))" || spec_lc == "log_max_ht_wpt" ||
      spec_lc == "log(max(ht,vpt))" || spec_lc == "log_max_ht_vpt")
    return std::make_unique<Log_max_ht_vpt_phase_space_biaser>();

  // The following factor corresponds to Sherpa notation:
  // VAR{pow(max(sqrt(H_T2) - PPerp(p[2]) - PPerp(p[3]),
  //             (PPerp(p[2]) + PPerp(p[3])) / 2)
  //         / 30.0, 2)}
  if (spec_lc == "max(ht2,ttpt2)" || spec_lc == "max_ht2_ttpt2")
    return std::make_unique<Max_ht_ttpt_phase_space_biaser>();

  throw std::invalid_argument {"Unknown phase space biaser: " +
                               std::string {spec}};
}

void Vpt_phase_space_biaser::fill_biasing_factor(Event_handle& evt) const
{
  RUN_KERNEL(vpt_phase_space_bias, evt);
}

void Max_ht_vpt_phase_space_biaser::fill_biasing_factor(Event_handle& evt) const
{
  RUN_KERNEL(max_ht_vpt_phase_space_bias, evt);
}

void Log_max_ht_vpt_phase_space_biaser::fill_biasing_factor(
    Event_handle& evt) const
{
  RUN_KERNEL(log_max_ht_vpt_phase_space_bias, evt);
}

void Max_ht_ttpt_phase_space_biaser::fill_biasing_factor(Event_handle& evt) const
{
  RUN_KERNEL(max_ht_ttpt_phase_space_bias, evt);
}
