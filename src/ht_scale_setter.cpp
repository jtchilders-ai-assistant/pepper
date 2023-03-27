#include "ht_scale_setter.h"
#include "event_data.h"

void Ht_scale_setter::fill_scales(Event_data& evt) const
{
  const int batch_size {evt.batch_size()};
  const int n_ptcl {evt.n_ptcl()};
  for (int i {0}; i < batch_size; ++i) {
    if (evt.w(i) == 0.0)
      continue;
    double h_t {0.0};
    Vec4 z_mom {0.0, 0.0, 0.0, 0.0};
    for (int p {2}; p < n_ptcl; p++) {
      if (is_lepton(evt.ptcl(p)))
        z_mom += evt.p(i, p);
      else
        h_t += evt.p(i, p).p_perp();
    }
    h_t += z_mom.m_perp();
    evt.mu2(i) = h_t * h_t;
  }
}
