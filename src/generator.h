#ifndef BG2_GENERATOR_H
#define BG2_GENERATOR_H

#include "colour_summer.h"
#include "config.h"
#include "cuts.h"
#include "event_data.h"
#include "helicity_configurations.h"
#include "permutations.h"
#include "process.h"
#include "rambo.h"
#include "recursion.h"

#if HepMC3_FOUND
#include "hepmc3_writer.h"
#include <memory>
#endif

struct Settings;
struct SM_parameters;

struct MC_result {
  double mean {0.0};
  double sigma {0.0};
  int n_nonzero {0};
};

class Generator {
public:
  Generator(const Settings&, const SM_parameters&, Process);
  void optimise();
  MC_result generate_batches(int);
  const Event_data& event_data() const { return evt; }
  const Permutations& permutations() const { return perm; }
  const BG_recursion& bg_recursion() const { return bg; }
  const Process& process() const { return proc; }
  Helicity_configurations& helicity_configurations() { return hel_conf; }
  Rambo& ps_generator() { return rambo; }

private:
  Process proc;
  Permutations perm;
  Colour_summer colour_summer;
  Event_data evt;
  Rambo rambo;
  Cuts cuts;
  Helicity_configurations hel_conf;
  BG_recursion bg;
  bool me2_only;
  std::vector<Ptcl_num> active_neutral_gauge_bosons {PHOTON};

#if HepMC3_FOUND
  std::unique_ptr<Hepmc3_writer> hepmc3_writer;
#endif
};

#endif
