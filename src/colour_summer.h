#ifndef BG_COLOUR_SUMMER_H
#define BG_COLOUR_SUMMER_H

#include "colour_factors.h"

class Event_data;
struct Helicity_settings;

class Colour_summer {
public:
  Colour_summer(const std::string& qcd_only_proc_uid, int _n_perm,
                const Settings& s)
      : n_perm {_n_perm}, cf {qcd_only_proc_uid, n_perm, s}
  {
  }

  void reset_me2(Event_data& evt) const;
  void update_me2(Event_data& evt, const Helicity_settings& hel_settings,
                  double prefactor) const;

private:
  int n_perm;
  Colour_factors cf;
};

#endif
