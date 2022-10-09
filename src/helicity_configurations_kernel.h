#ifndef BG2_HELICITY_CONFIGURATIONS_KERNEL_H
#define BG2_HELICITY_CONFIGURATIONS_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "external_state_builders.h"
#include "helicity.h"
#include "kernel_macros.h"
#include "sm.h"
#include "weyl.h"

CUDA_CALLABLE inline void
construct_external_state_kernel(KERNEL_EVT_DATA_T& evt, int i, int p,
                                Ptcl_num ptcl, Helicity fixed_helicity,
                                Helicity current_helicity)
{
  if (ptcl == GLUON) {
    const CVec4 j {
        build_massless_polarisation_vector(evt.p(i, p), current_helicity)};
    evt.set_c(i, p, j, fixed_helicity);
  }
  else {
    if (mass(ptcl) > 0.0) {
      const CVec4 s {build_massive_spinor(evt.p(i, p), current_helicity, ptcl)};
      evt.set_c(i, p, s, fixed_helicity);
    }
    else {
      const Weyl s {build_massless_spinor(evt.p(i, p), current_helicity, ptcl)};
      evt.c0(i, p, fixed_helicity) = s[0];
      evt.c1(i, p, fixed_helicity) = s[1];
    }
  }
}
DEFINE_CUDA_KERNEL_NARGS_4(construct_external_state_kernel,
                           int, p,
                           Ptcl_num, ptcl,
                           Helicity, fixed_helicity,
                           Helicity, current_helicity)

#endif
