#include "event_data.h"
#include "print.h"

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

void Event_data::debug_p(int evt)
{
  (void)evt;
#if !NDEBUG
  println("[DEBUG] Internal momenta:");
  for (int i {0}; i < n_internal_states; ++i) {
    Vec4 current {internal_p(evt, i)};
    println("[DEBUG] Evt ", evt + 1, "/", _batch_size, " j #", i, " = ",
            current);
  }
  for (int ptcl {0}; ptcl < _n_ptcl; ++ptcl) {
    println("[DEBUG] Evt ", evt + 1, "/", _batch_size, " p #", ptcl, " = ",
            p(evt, ptcl));
  }
#endif
}

void Event_data::debug_c(int evt)
{
  (void)evt;
#if !NDEBUG
  println("[DEBUG] Internal currents for evt ", evt + 1, "/", _batch_size, ':');
  for (int c {0}; c < n_internal_states; ++c) {
    CVec4 current {internal_c(evt, c)};
    println("[DEBUG] j #", c, " (", std::setw(2), internal_ptcl(c),
            ") = ", current);
  }
  if (n_external_helicity_states == _n_ptcl) {
    // For each particle, only a single helicity has been stored. This means
    // that we are dealing with a random sample of helicities or a fixed
    // helicity.
    println("[DEBUG] External currents for evt ", evt + 1, "/", _batch_size,
            ':');
    for (int p {0}; p < _n_ptcl; ++p) {
      CVec4 current {c(evt, p, Helicity::unset)};
      println("[DEBUG] j #", p, " (", std::setw(2), ptcl(p), ") = ", current);
    }
  }
  else {
    // For each particle, several helicities have been stored. This means that
    // we are dealing with a full set of precalculated external states intended
    // for helicity summing.
    for (int h {0}; h < 2; ++h) {
      println("[DEBUG] External currents for evt ", evt + 1, "/", _batch_size,
              ", helicity=", h, ':');
      for (int p {0}; p < _n_ptcl; ++p) {
        CVec4 current {c(evt, p, static_cast<Helicity>(h))};
        println("[DEBUG] j #", p, " (", std::setw(2), ptcl(p), ") = ", current);
      }
    }
  }
#endif
}

void Event_data::debug_me(int evt)
{
  (void)evt;
#if !NDEBUG
  println("[DEBUG] Matrix elements:");
  for (int p {0}; p < n_perm; ++p) {
    C me {me_real(evt, p), me_imag(evt, p)};
    println("[DEBUG] perm #", p, " = ", me);
  }
#endif
}
