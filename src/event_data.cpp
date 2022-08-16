#include "event_data.h"
#include "print.h"
#include "rng.h"

#include <array>
#include <iomanip>

double Event_data::xs_sum() const
{
  double sum {0.0};
  for (int i {0}; i < _batch_size; ++i)
    sum += _w[i] * _me2[i];
  return sum;
}

double Event_data::xs2_sum() const
{
  double sum {0.0};
  for (int i {0}; i < _batch_size; ++i)
    sum += _w[i] * _w[i] * _me2[i] * _me2[i];
  return sum;
}

#if !CUDA_FOUND
void Event_data::fill_r()
{
  //size_t size = _r.size();
  //for (size_t i {0}; i < size; ++i)
  //  r()[i] = rd();

  // TODO: Reinstate the above fill variant, which is more efficient.  The
  // temporary method below is designed for direct comparisons with BlockGen v1
  // irrespective of the batch size.

  for (int i {0}; i < _batch_size; i++) {
    for (int p {2}; p < _n_ptcl; ++p) {
      for (int c {0}; c < 4; ++c) {
        _r[((p - 2) * 4 + c) * _batch_size + i] = rng.d();
      }
    }
  }
  if (_r.size() > static_cast<size_t>(((_n_ptcl - 2) * 4) * _batch_size))
    _r[((_n_ptcl - 2) * 4) * _batch_size] = rng.d();
}
#endif

void Event_data::debug_r(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Random numbers for evt ", evt + 1, "/", _batch_size, ':');
  for (int ptcl {2}; ptcl < _n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", r_mom(evt, ptcl, 0));
    DEBUG("p #", ptcl, " = ", r_mom(evt, ptcl, 1));
    DEBUG("p #", ptcl, " = ", r_mom(evt, ptcl, 2));
    DEBUG("p #", ptcl, " = ", r_mom(evt, ptcl, 3));
  }
  DEBUG("h #", 0, " = ", r_hel());
}

void Event_data::debug_p(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("External momenta for evt ", evt + 1, "/", _batch_size, ':');
  for (int ptcl {0}; ptcl < _n_ptcl; ++ptcl) {
    DEBUG("p #", ptcl, " = ", p(evt, ptcl));
  }
}

void Event_data::debug_c(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  if (n_external_helicity_states == _n_ptcl) {
    // For each particle, only a single helicity has been stored. This means
    // that we are dealing with a random sample of helicities or a fixed
    // helicity.
    DEBUG("External currents for evt ", evt + 1, "/", _batch_size, ':');
    for (int p {0}; p < _n_ptcl; ++p) {
      CVec4 current {c(evt, p, Helicity::unset)};
      DEBUG("j #", p, " (", std::setw(2), ptcl(p), ") = ", current);
    }
  }
  else {
    // For each particle, several helicities have been stored. This means that
    // we are dealing with a full set of precalculated external states intended
    // for helicity summing.
    for (int h {0}; h < 2; ++h) {
      DEBUG("External currents for evt ", evt + 1, "/", _batch_size,
            ", helicity=", h, ':');
      for (int p {0}; p < _n_ptcl; ++p) {
        CVec4 current {c(evt, p, static_cast<Helicity>(h))};
        DEBUG("j #", p, " (", std::setw(2), ptcl(p), ") = ", current);
      }
    }
  }
}

void Event_data::debug_internal_c(int evt)
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Internal currents for evt ", evt + 1, "/", _batch_size, ':');
  for (int c {0}; c < n_internal_states; ++c) {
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
  for (int p {0}; p < n_perm; ++p) {
    C me {me_real(evt, p), me_imag(evt, p)};
    DEBUG("perm #", p, " = ", me);
  }
}
