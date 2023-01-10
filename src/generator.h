#ifndef BG2_GENERATOR_H
#define BG2_GENERATOR_H

#include "colour_summer.h"
#include "config.h"
#include "cuts.h"
#include "event_data.h"
#include "event_writer.h"
#include "helicity_configurations.h"
#include "math.h"
#include "permutations.h"
#include "process.h"
#include "phase_space.h"
#include "rambo.h"
#include "apes_interface.h"
#include "lhapdf_interface.h"
#include "recursion.h"
#include "rng.h"
#include "unweighter.h"
#include <memory>

struct Settings;
struct SM_parameters;

class Generator {
public:
  Generator(const Settings&, const SM_parameters&, Process);
  ~Generator();
  void optimise();
  void setup_unweighting();
  MC_result generate_batches(int);
  const Event_data& event_data() const { return evt; }
  const Permutations& permutations() const { return perm; }
  const BG_recursion& bg_recursion() const { return bg; }
  const Process& process() const { return proc; }
  Helicity_configurations& helicity_configurations() { return hel_conf; }
  Phase_Space_Generator& ps_generator() { return *rambo; }

private:
  void perform_colour_sum(Event_data&, Helicity_configurations&);
  double prefactor() const;
  Process proc;
  Permutations perm;
  Colour_summer colour_summer;
  // TODO: use std::unique_ptr for the PS-Generator
  Phase_Space_Generator* rambo;
  Rng rng;
  Cuts cuts;
  Helicity_configurations hel_conf;
  bool should_precalculate_all_external_states;
  Event_data evt;
  BG_recursion bg;
  Unweighter unweighter;
  bool me2_only;
  bool diagnostic_output_enabled;
  std::vector<Ptcl_num> active_neutral_gauge_bosons {PHOTON};
  std::unique_ptr<Event_writer> event_writer;

  PDF pdf;
  mutable double write_events_duration {0};
};

#endif
