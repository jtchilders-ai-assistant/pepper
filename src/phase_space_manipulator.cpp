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

  // The following factor corresponds to Sherpa notation:
  // VAR{max(pow(sqrt(H_T2) - PPerp(p[2]) - PPerp(p[3]), 2),
  //         PPerp2(p[2] + p[3]))
  //     / 400.0}
  if (spec_lc == "max(htp2,zpt2)" || spec_lc == "max_htp2_zpt2" ||
      spec_lc == "max(htp2,wpt2)" || spec_lc == "max_htp2_wpt2" ||
      spec_lc == "max(htp2,vpt2)" || spec_lc == "max_htp2_vpt2")
    return std::make_unique<Max_htp_vpt_phase_space_biaser>();

  // The following factor corresponds to Sherpa notation:
  // VAR{pow(max(sqrt(H_T2) - PPerp(p[2]) - PPerp(p[3]),
  //             (PPerp(p[2]) + PPerp(p[3])) / 2)
  //         / 30.0, 2)}
  if (spec_lc == "max(htp2,ttpt2)" || spec_lc == "max_htp2_ttpt2")
    return std::make_unique<Max_htp_ttpt_phase_space_biaser>();

  throw std::invalid_argument {"Unknown phase space biaser: " +
                               std::string {spec}};
}

void Vpt_phase_space_biaser::fill_biasing_factor(Event_handle& evt) const
{
  RUN_KERNEL(vpt_phase_space_bias, evt);
}

void Max_htp_vpt_phase_space_biaser::fill_biasing_factor(Event_handle& evt) const
{
  RUN_KERNEL(max_htp_vpt_phase_space_bias, evt);
}

void Max_htp_ttpt_phase_space_biaser::fill_biasing_factor(Event_handle& evt) const
{
  RUN_KERNEL(max_htp_ttpt_phase_space_bias, evt);
}
