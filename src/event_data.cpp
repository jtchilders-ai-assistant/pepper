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
    println("[DEBUG] Event ", evt + 1, "/", _batch_size, " momentum #", ptcl,
            " = ", p(evt, ptcl));
  }
#endif
}

void Event_data::debug_c(int evt)
{
  (void)evt;
#if !NDEBUG
  println("[DEBUG] Internal currents:");
  for (int c {0}; c < n_currents; ++c) {
    std::vector<std::complex<double>> current {c0(evt, c)};
    println("[DEBUG] Event ", evt + 1, "/", _batch_size, " current #", c,
            " = ", current);
  }
  println("[DEBUG] External currents (omitting possible alternates):");
  for (size_t c {0}; c < _c0.size() / _batch_size - n_currents; ++c) {
    std::vector<std::complex<double>> current {external_c0(evt, c, -1)};
    println("[DEBUG] Event ", evt + 1, "/", _batch_size, " external current #", c,
            " = ", current);
  }
#endif
}
