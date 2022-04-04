#ifndef GENERATOR_H
#define GENERATOR_H

#include "colour_summer.h"
#include "cuts.h"
#include "event_data.h"
#include "helicity_configurations.h"
#include "melia_permutations.h"
#include "process.h"
#include "rambo.h"
#include "recursion.h"

struct Settings;

struct MC_result {
  double mean {0.0};
  double sigma {0.0};
  int n_nonzero {0};
};

class Generator {
public:
  Generator(const Settings&);
  MC_result generate_batches(int);
  const Event_data& event_data() const { return evt; }
  const Melia_permutations& permutations() const { return perm; }
  const Helicity_configurations& helicity_configurations() const
  {
    return hel_conf;
  }
  const BG_recursion& bg_recursion() const { return bg; }
  const Process& process() const { return proc; }
  Massless_rambo& ps_generator() { return rambo; }

private:
  Process proc;
  Melia_permutations perm;
  Colour_summer colour_summer;
  Event_data evt;
  Massless_rambo rambo;
  Cuts cuts;
  Helicity_configurations hel_conf;
  BG_recursion bg;
  bool me2_only;
};

#endif
