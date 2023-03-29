#ifndef PEPPER_HT_SCALE_SETTER_H
#define PEPPER_HT_SCALE_SETTER_H

#include "scale_setter.h"

/// Implement mu2 = H_T'^2 = (m_perp_ll + sum_jets p_perp_jet)^2.
class Ht_scale_setter : public Scale_setter {
public:
  void fill_scales(Event_data&) const override;
};

#endif
