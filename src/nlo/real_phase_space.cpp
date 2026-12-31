// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-License-Identifier: GPL-3.0-or-later

// The real-emission phase-space helpers are header-only so that they can be
// used inside Kokkos device kernels.  This translation unit ensures that the
// header is compiled as part of pepperlib even when unit tests are disabled.

#include "real_phase_space.h"

namespace pepper::nlo {

double massless_3body_phase_space_volume(double s)
{
  return massless_3body_flat_weight(s);
}

} // namespace pepper::nlo