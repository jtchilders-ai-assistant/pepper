#ifndef BG2_GENERATOR_H
#define BG2_GENERATOR_H

#include "colour_summer.h"
#include "config.h"
#include "cuts.h"
#include "event_data.h"
#include "event_writer.h"
#include "helicity_configurations.h"
#include "lhapdf_interface.h"
#include "math.h"
#include "permutations.h"
#include "phase_space.h"
#include "process.h"
#include "rambo.h"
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
  Phase_space_generator& ps_generator() { return *ps_gen; }

private:
  void perform_colour_sum(Event_data&, Helicity_configurations&);
  double prefactor() const;
  Process proc;
  Permutations perm;
  Colour_summer colour_summer;
  std::unique_ptr<Phase_space_generator> ps_gen;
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
  std::unique_ptr<parameter::Integration_settings> integration_params;
  mutable double write_events_duration {0};
};

#endif
