#include "event_data.h"
#include "floating_point_comparisons.h"
#include "helicity_configurations.h"
#include "print.h"
#include "process.h"
#include "rng.h"

#include <array>
#include <iomanip>

Event_data::Event_data(const Process& proc,
                       const Helicity_settings& hel_settings, int n_perm,
                       int _batch_size)
{
  initialise_host_data(proc, hel_settings, n_perm, _batch_size);
  initialise_device_data(proc, hel_settings);
}

Event_data::Event_data(const Event_data& evt)
{
  h = evt.h;
  copy_device_data(evt);
}

Event_data& Event_data::operator=(const Event_data& evt)
{
  h = evt.h;
  copy_device_data(evt);
  return *this;
}

void Event_data::initialise_host_data(const Process& proc,
                                      const Helicity_settings& hel_settings,
                                      int n_perm, int _batch_size)
{
  h.batch_size = _batch_size;
  h.n_ptcl = proc.n_ptcl();
  h.n_perm = n_perm;

  h.n_internal_states = (h.n_ptcl * (h.n_ptcl - 1)) / 2;
  h.n_external_states = h.n_ptcl;

  // For helicity sampling, we need to hold the corresponding external
  // states only.  For helicity summing, we want to precalculate and hold
  // external states in both their "+" and "-" helicities.
  // Strictly speaking, we do not need one of 2*n_ptcl states when using
  // parity-symmetric summing, but its calculation time is negligible.
  h.n_external_helicity_states = h.n_ptcl;
  if (hel_settings.treatment == Helicity_treatment::summed)
    h.n_external_helicity_states *= 2;

  // For cached helicity summing, we need to store twice the number of
  // matrix elements, both for the "+" and the "-" helicity of the final
  // current.
  h.n_me = n_perm;
  if (hel_settings.cached_summing())
    h.n_me *= 2;

  h.w.resize(_batch_size, 1.0);

#if !CUDA_FOUND
  // Random numbers for sampling momenta
  int n_random_numbers {_batch_size * (4 * (h.n_ptcl - 2))};
  // Optionally add one random number for helicity sampling
  if (hel_settings.treatment == Helicity_treatment::sampled)
    n_random_numbers++;
  h.r.resize(n_random_numbers, -1.0);
#endif

  h.e.resize(_batch_size * (h.n_internal_states + h.n_external_states), 0.0);
  h.px.resize(_batch_size * (h.n_internal_states + h.n_external_states), 0.0);
  h.py.resize(_batch_size * (h.n_internal_states + h.n_external_states), 0.0);
  h.pz.resize(_batch_size * (h.n_internal_states + h.n_external_states), 0.0);

  h.x1.resize(_batch_size, 1.0);
  h.x2.resize(_batch_size, 1.0);

#if !CUDA_FOUND
  h.y.resize(_batch_size * (h.n_ptcl - 2));
  h.phi.resize(_batch_size * (h.n_ptcl - 2));
#endif

  h.c0.resize(_batch_size *
              (h.n_internal_states + h.n_external_helicity_states));
  h.c1.resize(_batch_size *
              (h.n_internal_states + h.n_external_helicity_states));
  h.c2.resize(_batch_size *
              (h.n_internal_states + h.n_external_helicity_states));
  h.c3.resize(_batch_size *
              (h.n_internal_states + h.n_external_helicity_states));

  // TODO: Consider to let Process fill external particle numbers instead of
  // asking Process here for the individual ones. As it is now, we break our
  // paradigm!
  // More generally, we should strice to extract `Process_data` and `Batch_data`
  // from `Event_data`.
  h.ptcl.resize(h.n_internal_states + h.n_external_states);
  for (int i {0}; i < h.n_ptcl; ++i) {
    ptcl(i) = proc.particle_all_outgoing(i);
  }
  h.hels.resize(h.n_internal_states);

  h.me_real.resize(_batch_size * h.n_me, 0.0);
  h.me_imag.resize(_batch_size * h.n_me, 0.0);
  h.me2.resize(_batch_size, 0.0);
}

#if !CUDA_FOUND
void Event_data::pull_momenta_from_device() {};
void Event_data::pull_weights_from_device() {};
void Event_data::pull_current_from_device(int) {};
void Event_data::pull_currents_from_device() {};
void Event_data::pull_me_from_device(int) {};
void Event_data::pull_alt_me_from_device(int) {};
void Event_data::pull_me2_from_device() {};
void Event_data::pull_internal_particles_from_device() {};
void Event_data::pull_helicities_from_device() {};

void Event_data::push_currents_to_device() {};
void Event_data::push_internal_particles_to_device() {};
void Event_data::push_helicities_to_device() {};

void Event_data::initialise_device_data(const Process&, const Helicity_settings&) {}
void Event_data::copy_device_data(const Event_data&) {}

double Event_data::xs_sum() const
{
  double sum {0.0};
  for (int i {0}; i < h.batch_size; ++i)
    sum += h.w[i] * h.me2[i];
  return sum;
}

double Event_data::xs2_sum() const
{
  double sum {0.0};
  for (int i {0}; i < h.batch_size; ++i)
    sum += h.w[i] * h.w[i] * h.me2[i] * h.me2[i];
  return sum;
}

int Event_data::n_nonzero() const
{
  return std::count_if(h.w.begin(), h.w.end(), is_nonzero());
}

void Event_data::fill_r()
{
  rng.fill_d(h.r);
  return;

  // Note: The below variant is designed for direct comparisons with BlockGen v1
  // irrespective of the batch size.

  for (int i {0}; i < h.batch_size; i++) {
    for (int p {2}; p < h.n_ptcl; ++p) {
      for (int c {0}; c < 4; ++c) {
        h.r[((p - 2) * 4 + c) * h.batch_size + i] = rng.d();
      }
    }
  }
  if (h.r.size() > static_cast<size_t>(((h.n_ptcl - 2) * 4) * h.batch_size))
    h.r[((h.n_ptcl - 2) * 4) * h.batch_size] = rng.d();
}

void Event_data::reset_me(int perm)
{
  for (int evt_idx {0}; evt_idx < h.batch_size; ++evt_idx) {
    if (w(evt_idx) == 0.0)
      continue;
    me_real(evt_idx, perm) = 0.0;
    me_imag(evt_idx, perm) = 0.0;
  }
}

void Event_data::reset_alt_me(int perm)
{
  for (int evt_idx {0}; evt_idx < h.batch_size; ++evt_idx) {
    if (w(evt_idx) == 0.0)
      continue;
    alt_me_real(evt_idx, perm) = 0.0;
    alt_me_imag(evt_idx, perm) = 0.0;
  }
}

#endif

void Event_data::debug_w(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if CUDA_FOUND
  DEBUG("Weight for evt ", evt + 1, "/", h.batch_size, " is on device");
#else
  DEBUG("Weight for evt ", evt + 1, "/", h.batch_size, " = ", w(evt));
#endif
}

void Event_data::debug_r(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
#if CUDA_FOUND
  DEBUG("Random numbers for evt ", evt + 1, "/", h.batch_size, " are on device");
#else
  DEBUG("Random numbers for evt ", evt + 1, "/", h.batch_size, ':');
  for (int ptcl {2}; ptcl < h.n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", r_mom(evt, ptcl, 0));
    DEBUG("p #", ptcl, " = ", r_mom(evt, ptcl, 1));
    DEBUG("p #", ptcl, " = ", r_mom(evt, ptcl, 2));
    DEBUG("p #", ptcl, " = ", r_mom(evt, ptcl, 3));
  }
  DEBUG("h #", 0, " = ", r_hel());
#endif
}

void Event_data::debug_p(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("External momenta for evt ", evt + 1, "/", h.batch_size, ':');
  for (int ptcl {0}; ptcl < h.n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", p(evt, ptcl), ", m = ", p(evt, ptcl).signed_abs());
  }
}

void Event_data::debug_c(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  if (h.n_external_helicity_states == h.n_ptcl) {
    // For each particle, only a single helicity has been stored. This means
    // that we are dealing with a random sample of helicities or a fixed
    // helicity.
    DEBUG("External currents for evt ", evt + 1, "/", h.batch_size, ':');
    for (int p {0}; p < h.n_ptcl; ++p) {
      CVec4 current {c(evt, p, Helicity::unset)};
      DEBUG("j #", p, " (", std::setw(2), ptcl(p), ") = ", current);
    }
  }
  else {
    // For each particle, several helicities have been stored. This means that
    // we are dealing with a full set of precalculated external states intended
    // for helicity summing.
    for (int hel {0}; hel < 2; ++hel) {
      DEBUG("External currents for evt ", evt + 1, "/", h.batch_size,
            ", helicity=", hel, ':');
      for (int p {0}; p < h.n_ptcl; ++p) {
        CVec4 current {c(evt, p, static_cast<Helicity>(hel))};
        DEBUG("j #", p, " (", std::setw(2), ptcl(p), ") = ", current);
      }
    }
  }
}

void Event_data::debug_internal_c(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Internal currents for evt ", evt + 1, "/", h.batch_size, ':');
  for (int c {0}; c < h.n_internal_states; ++c) {
    CVec4 current {internal_c(evt, c)};
    DEBUG("j #", c, " (", std::setw(2), internal_ptcl(c), ' ', helicity(c),
          ") = ", current);
  }
}

void Event_data::debug_me(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Matrix elements:");
  for (int p {0}; p < h.n_perm; ++p) {
    C me {me_real(evt, p), me_imag(evt, p)};
    DEBUG("perm #", p, " = ", me);
  }
}
