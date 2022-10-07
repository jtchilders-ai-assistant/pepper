#include "event_data.h"
#include "floating_point_comparisons.h"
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

  detail::configure_internal_state_count(h);
  h.n_external_states = h.n_ptcl;

  detail::configure_helicity_state_counts(h, hel_settings);

  detail::configure_matrix_element_counts(h, hel_settings);

#if !CUDA_FOUND
  detail::configure_storage(h, hel_settings);
#endif

  detail::configure_particle_and_helicity_storage(h, proc);

  h.me2.resize(_batch_size, 0.0);
}

#if !CUDA_FOUND
void Event_data::pull_momenta_from_device() {};
void Event_data::pull_current_from_device(int) {};
void Event_data::pull_currents_from_device() {};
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
#if CUDA_FOUND
  DEBUG("Currents for evt ", evt + 1, "/", h.batch_size, " are on device");
#else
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
#endif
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
#if CUDA_FOUND
  DEBUG("Matrix elements for evt ", evt + 1, "/", h.batch_size, " are on device");
#else
  DEBUG("Matrix elements:");
  for (int p {0}; p < h.n_perm; ++p) {
    C me {me_real(evt, p), me_imag(evt, p)};
    DEBUG("perm #", p, " = ", me);
  }
#endif
}
