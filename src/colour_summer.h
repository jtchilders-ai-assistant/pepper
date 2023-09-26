#ifndef BG_COLOUR_SUMMER_H
#define BG_COLOUR_SUMMER_H

#include "colour_factors.h"

class Event_handle;
class Flavour_process;
struct Helicity_settings;

class Colour_summer {
public:
  Colour_summer(const Flavour_process&, int _n_perm, const Settings&);

  void reset_me2(Event_handle& evt) const;
  void update_me2(Event_handle& evt, const Helicity_settings& hel_settings,
                  double prefactor) const;

  bool has_nonzero_leading_colour(int perm) const
  {
    return cf.has_nonzero_leading_colour(perm);
  }

private:
  int n_perm;
  Colour_factors cf;
};

#endif
