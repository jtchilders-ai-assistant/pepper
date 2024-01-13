// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "config.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "floating_point_comparisons.h"
#include "helicity_configurations.h"
#include "math.h"
#include "timing.h"

#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <thrust/inner_product.h>
#include <thrust/functional.h>
#include <thrust/transform.h>
#include <thrust/copy.h>
#include <thrust/remove.h>
#include <thrust/count.h>
PEPPER_SUPPRESS_COMMON_WARNINGS_POP

using namespace thrust::placeholders;

void Event_data::initialise_device_data(const Process& proc_group,
                                        const Helicity_settings& hel_settings)
{
  // We can not use std::make_unique, because we use a custom deleter.
  d.reset(new Device_event_data {proc_group, hel_settings, h.batch_size,
                                 h.n_phase_space_random_numbers});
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

struct has_zero_product
{
  CUDA_CALLABLE
  bool operator()(const thrust::tuple<double, double> t)
  {
    return thrust::get<0>(t) == 0.0 || thrust::get<1>(t) == 0.0;
  }
};

void Event_data::pull_nonzero_events_from_device()
{
  detail::configure_momentum_storage(h);

  Timer timer;

  // Remove events that have a zero weight and Copy over events with a non-zero
  // weight. Note that the host data will be garbage beyond the number of
  // non-zero events.
  for (int p {0}; p < n_ptcl(); ++p) {
    timer.reset();
    auto end = thrust::remove_if(
        thrust::make_zip_iterator(thrust::make_tuple(
                                     d->e.begin() + p * h.batch_size,
                                     d->px.begin() + p * h.batch_size,
                                     d->py.begin() + p * h.batch_size,
                                     d->pz.begin() + p * h.batch_size)),
        thrust::make_zip_iterator(thrust::make_tuple(
                                     d->e.begin() + (p + 1) * h.batch_size,
                                     d->px.begin() + (p + 1) * h.batch_size,
                                     d->py.begin() + (p + 1) * h.batch_size,
                                     d->pz.begin() + (p + 1) * h.batch_size)),
        thrust::make_zip_iterator(thrust::make_tuple(d->w.begin(), d->me2.begin())),
        has_zero_product());
    filter_nonzero_events_duration += timer.elapsed();
    timer.reset();
    thrust::copy(
        thrust::make_zip_iterator(thrust::make_tuple(
                                     d->e.begin() + p * h.batch_size,
                                     d->px.begin() + p * h.batch_size,
                                     d->py.begin() + p * h.batch_size,
                                     d->pz.begin() + p * h.batch_size)),
        end,
        thrust::make_zip_iterator(thrust::make_tuple(
                                     h.e.begin() + p * h.batch_size,
                                     h.px.begin() + p * h.batch_size,
                                     h.py.begin() + p * h.batch_size,
                                     h.pz.begin() + p * h.batch_size)));
    pull_nonzero_events_duration += timer.elapsed();
  }
  if (required_nonzero_event_data_components &
      Event_data_component::leading_colour_configuration) {
    timer.reset();
    auto end = thrust::remove_if(
        thrust::make_zip_iterator(thrust::make_tuple(
            d->w.begin(), d->me2.begin(), d->mu2.begin(), d->alpha_s.begin(),
            d->active_lc_conf_idx.begin(), d->flav_channels.begin())),
        thrust::make_zip_iterator(thrust::make_tuple(
            d->w.end(), d->me2.end(), d->mu2.end(), d->alpha_s.end(),
            d->active_lc_conf_idx.end(), d->flav_channels.end())),
        thrust::make_zip_iterator(
            thrust::make_tuple(d->w.begin(), d->me2.begin())),
        has_zero_product());
    filter_nonzero_events_duration += timer.elapsed();
    timer.reset();
    thrust::copy(
        thrust::make_zip_iterator(thrust::make_tuple(
            d->w.begin(), d->me2.begin(), d->mu2.begin(), d->alpha_s.begin(),
            d->active_lc_conf_idx.begin(), d->flav_channels.begin())),
        end,
        thrust::make_zip_iterator(thrust::make_tuple(
            h.w.begin(), h.me2.begin(), h.mu2.begin(), h.alpha_s.begin(),
            h.active_lc_conf_idx.begin(), h.flav_channels.begin())));
    pull_nonzero_events_duration += timer.elapsed();
  }
  else {
    timer.reset();
    auto end = thrust::remove_if(
        thrust::make_zip_iterator(
            thrust::make_tuple(d->w.begin(), d->me2.begin(), d->mu2.begin(),
                               d->alpha_s.begin(), d->flav_channels.begin())),
        thrust::make_zip_iterator(
            thrust::make_tuple(d->w.end(), d->me2.end(), d->mu2.end(),
                               d->alpha_s.end(), d->flav_channels.end())),
        thrust::make_zip_iterator(
            thrust::make_tuple(d->w.begin(), d->me2.begin())),
        has_zero_product());
    filter_nonzero_events_duration += timer.elapsed();
    timer.reset();
    thrust::copy(thrust::make_zip_iterator(thrust::make_tuple(
                     d->w.begin(), d->me2.begin(), d->mu2.begin(),
                     d->alpha_s.begin(), d->flav_channels.begin())),
                 end,
                 thrust::make_zip_iterator(thrust::make_tuple(
                     h.w.begin(), h.me2.begin(), h.mu2.begin(),
                     h.alpha_s.begin(), h.flav_channels.begin())));
    pull_nonzero_events_duration += timer.elapsed();
  }
}

void Event_data::pull_random_numbers_from_device()
{
  h.r.resize(d->r.size());
  thrust::copy(d->r.begin(), d->r.end(), h.r.begin());
}

void Event_data::pull_weights_from_device()
{
  thrust::copy(d->w.begin(), d->w.end(), &w(0));
}

void Event_data::pull_x12_from_device()
{
  h.x1.resize(h.batch_size);
  thrust::copy(d->x1.begin(), d->x1.end(), &x1(0));
  h.x2.resize(h.batch_size);
  thrust::copy(d->x2.begin(), d->x2.end(), &x2(0));
}

void Event_data::pull_scales_from_device()
{
  thrust::copy(d->mu2.begin(), d->mu2.end(), &mu2(0));
}

void Event_data::pull_biases_from_device()
{
  h.ps_bias.resize(h.batch_size);
  thrust::copy(d->ps_bias.begin(), d->ps_bias.end(), &ps_bias(0));
}

void Event_data::pull_alpha_s_from_device()
{
  thrust::copy(d->alpha_s.begin(), d->alpha_s.end(), &alpha_s(0));
}

void Event_data::pull_momenta_from_device()
{
  detail::configure_momentum_storage(h);
  thrust::copy(d->e.begin(), d->e.end(), &e(0, 0));
  thrust::copy(d->px.begin(), d->px.end(), &px(0, 0));
  thrust::copy(d->py.begin(), d->py.end(), &py(0, 0));
  thrust::copy(d->pz.begin(), d->pz.end(), &pz(0, 0));
}

void Event_data::pull_internal_momenta_from_device()
{
  detail::configure_momentum_storage(h);
  thrust::copy(d->e.begin() + h.n_external_helicity_states * h.batch_size,
               d->e.end(),
               &internal_e(0, 0));
  thrust::copy(d->px.begin() + h.n_external_helicity_states * h.batch_size,
               d->px.end(),
               &internal_px(0, 0));
  thrust::copy(d->py.begin() + h.n_external_helicity_states * h.batch_size,
               d->py.end(),
               &internal_py(0, 0));
  thrust::copy(d->pz.begin() + h.n_external_helicity_states * h.batch_size,
               d->pz.end(),
               &internal_pz(0, 0));
}

void Event_data::pull_current_from_device(int c)
{
  detail::configure_current_storage(h);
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
  detail::configure_current_storage(h);
  thrust::copy(d->c0.begin(), d->c0.end(), &c0(0, 0));
  thrust::copy(d->c1.begin(), d->c1.end(), &c1(0, 0));
  thrust::copy(d->c2.begin(), d->c2.end(), &c2(0, 0));
  thrust::copy(d->c3.begin(), d->c3.end(), &c3(0, 0));
}

void Event_data::pull_me2_from_device()
{
  thrust::copy(d->me2.begin(), d->me2.end(), &me2(0));
}

void Event_data::pull_internal_particles_from_device()
{
  thrust::copy(d->ptcl.begin() + h.n_external_states,
               d->ptcl.end(),
               h.ptcl.begin() + h.n_external_states);
}

void Event_data::pull_helicities_from_device()
{
  thrust::copy(d->hels.begin(), d->hels.end(), h.hels.begin());
}

void Event_data::pull_active_helicity_configuration_indexes_from_device()
{
  thrust::copy(d->active_hel_conf_idx.begin(),
               d->active_hel_conf_idx.end(),
               h.active_hel_conf_idx.begin());
}

void Event_data::pull_flavour_channels()
{
  thrust::copy(d->flav_channels.begin(), d->flav_channels.end(),
               &h.flav_channels[0]);
}

void Event_data::pull_active_lc_conf_from_device()
{
  thrust::copy(d->active_lc_conf_idx.begin(), d->active_lc_conf_idx.end(),
               &h.active_lc_conf_idx[0]);
}

void Event_data::push_weights_to_device()
{
  thrust::copy(h.w.begin(), h.w.end(), d->w.begin());
}

void Event_data::push_x12_to_device()
{
  thrust::copy(h.x1.begin(), h.x1.end(), d->x1.begin());
  thrust::copy(h.x2.begin(), h.x2.end(), d->x2.begin());
}

void Event_data::push_alpha_s_to_device()
{
  thrust::copy(h.alpha_s.begin(), h.alpha_s.end(), d->alpha_s.begin());
}

void Event_data::push_momenta_to_device()
{
  thrust::copy(h.e.begin(), h.e.end(), d->e.begin());
  thrust::copy(h.px.begin(), h.px.end(), d->px.begin());
  thrust::copy(h.py.begin(), h.py.end(), d->py.begin());
  thrust::copy(h.pz.begin(), h.pz.end(), d->pz.begin());
}

void Event_data::push_currents_to_device()
{
  thrust::copy(h.c0.begin(), h.c0.end(), d->c0.begin());
  thrust::copy(h.c1.begin(), h.c1.end(), d->c1.begin());
  thrust::copy(h.c2.begin(), h.c2.end(), d->c2.begin());
  thrust::copy(h.c3.begin(), h.c3.end(), d->c3.begin());
}

void Event_data::push_particles_to_device()
{
  thrust::copy(h.ptcl.begin(),
               h.ptcl.begin() + h.n_external_states,
               d->ptcl.begin());
}

void Event_data::push_internal_particles_to_device()
{
  thrust::copy(h.ptcl.begin() + h.n_external_states,
               h.ptcl.end(),
               d->ptcl.begin() + h.n_external_states);
}

void Event_data::push_helicities_to_device()
{
  thrust::copy(h.hels.begin(), h.hels.end(), d->hels.begin());
}

void Event_data::push_helicity_configurations_to_device()
{
  thrust::copy(h.hel_conf_idx.begin(), h.hel_conf_idx.end(), d->hel_conf_idx.begin());
}

void Event_data::push_active_helicities_to_device()
{
  d->active_hels = h.active_hels;
  d->n_active_helicities = h.n_active_helicities;
  d->update_device_data();
}

void Event_data::push_helicity_selection_weights_to_device()
{
  thrust::copy(h.hel_selection_weights.begin(),
               h.hel_selection_weights.end(),
               d->hel_selection_weights.begin());
}

int Event_data::n_nonzero() const
{
  return thrust::count_if(d->w.begin(), d->w.end(), is_nonzero());
}

void Event_data::apply_weight_prefactor(double fac)
{
  thrust::transform(d->w.begin(), d->w.end(), d->w.begin(), fac * _1);
}

void Event_data::set_fixed_alpha_s(double alpha_s)
{
  thrust::fill(d->alpha_s.begin(), d->alpha_s.end(), alpha_s);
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
