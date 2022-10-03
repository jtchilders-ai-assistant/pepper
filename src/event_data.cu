#include "config.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "floating_point_comparisons.h"
#include "math.h"
#include "rng.h"

#include "compiler_warning_macros.h"
BG2_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/inner_product.h>
BG2_SUPPRESS_COMMON_WARNINGS_POP

void Event_data::initialise_device_data(const Process& proc,
                                        const Helicity_settings& hel_settings)
{
  // We can not use std::make_unique, because we use a custom deleter.
  d.reset(new Device_event_data {proc, hel_settings, h.n_perm, h.batch_size});
}

void Event_data::copy_device_data(const Event_data& evt)
{
  d.reset(new Device_event_data{*evt.d});
}

double Event_data::xs_sum() const
{
  return thrust::inner_product(d->w.begin(), d->w.end(), d->me2.begin(), 0.0);
}

double Event_data::xs2_sum() const
{
return thrust::inner_product(d->w.begin(), d->w.end(), d->me2.begin(), 0.0,
                             thrust::plus<double> {},
                             Squared_multiplies<double> {});
}

void Event_data::pull_momenta_from_device()
{
  thrust::copy(d->e.begin(), d->e.end(), &e(0, 0));
  thrust::copy(d->px.begin(), d->px.end(), &px(0, 0));
  thrust::copy(d->py.begin(), d->py.end(), &py(0, 0));
  thrust::copy(d->pz.begin(), d->pz.end(), &pz(0, 0));
}

void Event_data::pull_weights_from_device()
{
  thrust::copy(d->w.begin(), d->w.end(), &w(0));
}

void Event_data::pull_current_from_device(int c)
{
  thrust::copy(d->c0.begin() + (h.n_external_helicity_states + c) * h.batch_size,
               d->c0.begin() + (h.n_external_helicity_states + c + 1) * h.batch_size,
               &internal_c0(0, c));
  thrust::copy(d->c1.begin() + (h.n_external_helicity_states + c) * h.batch_size,
               d->c1.begin() + (h.n_external_helicity_states + c + 1) * h.batch_size,
               &internal_c1(0, c));
  thrust::copy(d->c2.begin() + (h.n_external_helicity_states + c) * h.batch_size,
               d->c2.begin() + (h.n_external_helicity_states + c + 1) * h.batch_size,
               &internal_c2(0, c));
  thrust::copy(d->c3.begin() + (h.n_external_helicity_states + c) * h.batch_size,
               d->c3.begin() + (h.n_external_helicity_states + c + 1) * h.batch_size,
               &internal_c3(0, c));
}

void Event_data::pull_currents_from_device()
{
  thrust::copy(d->c0.begin(), d->c0.end(), &c0(0, 0));
  thrust::copy(d->c1.begin(), d->c1.end(), &c1(0, 0));
  thrust::copy(d->c2.begin(), d->c2.end(), &c2(0, 0));
  thrust::copy(d->c3.begin(), d->c3.end(), &c3(0, 0));
}

void Event_data::pull_me_from_device(int perm)
{
  thrust::copy(d->me_real.begin() + perm * h.batch_size,
               d->me_real.begin() + (perm + 1) * h.batch_size,
               &me_real(0, perm));
  thrust::copy(d->me_imag.begin() + perm * h.batch_size,
               d->me_imag.begin() + (perm + 1) * h.batch_size,
               &me_imag(0, perm));
}

void Event_data::pull_alt_me_from_device(int perm)
{
  thrust::copy(d->me_real.begin() + (h.n_perm + perm) * h.batch_size,
               d->me_real.begin() + (h.n_perm + perm + 1) * h.batch_size,
               &alt_me_real(0, perm));
  thrust::copy(d->me_imag.begin() + (h.n_perm + perm) * h.batch_size,
               d->me_imag.begin() + (h.n_perm + perm + 1) * h.batch_size,
               &alt_me_imag(0, perm));
}

void Event_data::pull_me2_from_device()
{
  thrust::copy(d->me2.begin(), d->me2.end(), &me2(0));
}

void Event_data::pull_internal_particles_from_device()
{
  thrust::copy(d->ptcl.begin() + h.n_external_states,
               d->ptcl.begin() + h.n_external_states + h.n_internal_states,
               h.ptcl.begin() + h.n_external_states);
}

void Event_data::pull_helicities_from_device()
{
  thrust::copy(d->hels.begin(), d->hels.end(), h.hels.begin());
}

void Event_data::push_currents_to_device()
{
  thrust::copy(h.c0.begin(), h.c0.end(), d->c0.begin());
  thrust::copy(h.c1.begin(), h.c1.end(), d->c1.begin());
  thrust::copy(h.c2.begin(), h.c2.end(), d->c2.begin());
  thrust::copy(h.c3.begin(), h.c3.end(), d->c3.begin());
}

void Event_data::push_internal_particles_to_device()
{
  thrust::copy(h.ptcl.begin() + h.n_external_states,
               h.ptcl.begin() + h.n_external_states + h.n_internal_states,
               d->ptcl.begin() + h.n_external_states);
}

void Event_data::push_helicities_to_device()
{
  thrust::copy(h.hels.begin(), h.hels.end(), d->hels.begin());
}

int Event_data::n_nonzero() const
{
return thrust::count_if(d->w.begin(), d->w.end(), is_nonzero());
}

void Event_data::fill_r()
{
  rng.fill_d(d->r);
}

double Event_data::r_hel() const
{
  // TODO: Probably move helicity random number to Batch_data, such that we do
  // not need to copy D->H here.
  return d->r[(h.n_ptcl - 2) * 4 * h.batch_size];
}

void Event_data::reset_me(int perm)
{
  thrust::fill(d->me_real.begin() + perm * h.batch_size,
               d->me_real.begin() + (perm + 1) * h.batch_size, 0.0);
  thrust::fill(d->me_imag.begin() + perm * h.batch_size,
               d->me_imag.begin() + (perm + 1) * h.batch_size, 0.0);
}

void Event_data::reset_alt_me(int perm)
{
  thrust::fill(d->me_real.begin() + (h.n_perm + perm) * h.batch_size,
               d->me_real.begin() + (h.n_perm + perm + 1) * h.batch_size, 0.0);
  thrust::fill(d->me_imag.begin() + (h.n_perm + perm) * h.batch_size,
               d->me_imag.begin() + (h.n_perm + perm + 1) * h.batch_size, 0.0);
}
