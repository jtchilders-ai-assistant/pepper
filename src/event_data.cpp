#include "event_data.h"
#include "print.h"

#include <array>

Vec4 Event_data::p(int evt, int ptcl) const
{
  return {e(evt, ptcl), px(evt, ptcl), py(evt, ptcl), pz(evt, ptcl)};
}

void Event_data::debug_p(int evt)
{
  (void)evt;
#if !NDEBUG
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
  println("[DEBUG] Internal currents:");
  for (int c {0}; c < n_currents; ++c) {
    std::vector<C> current {c0(evt, c)};
    println("[DEBUG] Evt ", evt + 1, "/", _batch_size, " j #", c, " = ",
            current);
  }
  const int n_external_currents = int(_c0.size() / _batch_size - n_currents);
  if (n_external_currents == _n_ptcl) {
    // For each particle, only a single helicity has been stored. This means
    // that we are dealing with a random sample of helicities.
    println("[DEBUG] External currents for evt ", evt + 1, "/", _batch_size,
            ':');
    for (int p {0}; p < _n_ptcl; ++p) {
      CVec4 current {external_c(evt, p, Helicity::random)};
      println("[DEBUG] Evt ", evt + 1, "/", _batch_size, " j_ext for ptcl #", p,
              " = ", current);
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
        CVec4 current {external_c(evt, p, static_cast<Helicity>(h))};
        println("[DEBUG] ptcl #", p, " = ", current);
      }
    }
  }
#endif
}
