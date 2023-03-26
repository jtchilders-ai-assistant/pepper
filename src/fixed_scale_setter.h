#ifndef PEPPER_FIXED_SCALE_SETTER_H
#define PEPPER_FIXED_SCALE_SETTER_H

#include "scale_setter.h"

/// Abstract class defining the interface for setting scales.
class Fixed_scale_setter : public Scale_setter {
public:
  Fixed_scale_setter(double mu2);
  void fill_scales(Event_data&) const override;
  bool is_fixed() const override { return true; }
  double fixed_mu2() const override { return mu2; }

private:
  double mu2;
};

#endif
