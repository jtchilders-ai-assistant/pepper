#include "event_data.h"
#include "print.h"

#include <array>

void Event_data::debug_p(int evt, int ptcl)
{
  (void)evt;
  (void)ptcl;
#if !NDEBUG
  std::vector<double> p {e(evt, ptcl), px(evt, ptcl), py(evt, ptcl),
                         pz(evt, ptcl)};
  println("[DEBUG] Event ", evt + 1, "/", _batch_size, " momentum #", ptcl,
          " = ", p);
#endif
}
