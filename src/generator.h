#ifndef BG2_GENERATOR_H
#define BG2_GENERATOR_H

#include "config.h"
#include "cuts.h"
#include "event_data.h"
#include "event_writer.h"
#include "helicity_configurations.h"
#include "lhapdf_interface.h"
#include "math.h"
#include "process.h"
#include "recursion.h"
#include "rng.h"
#include "unweighter.h"
#include <memory>

struct Settings;
struct SM_parameters;

enum Generation_Phase {
  // TODO: include these in the generator methods to make the code easier to
  // read
  initialisation,
  optimisation,
  integration,
  generation
};

class Generator {
public:
  Generator(const Settings&, const SM_parameters&);
  ~Generator();
  void optimise();
  void setup_unweighting();
  MC_result generate_batches(int);
  const Event_data& event_data() const { return evt; }
  const BG_recursion& bg_recursion() const { return bg; }
  Process& process_group() { return proc; }
  Helicity_configurations& helicity_configurations() { return hel_conf; }

private:
  void evaluate_points(Event_data&);
  void perform_colour_sum(Event_data&, Helicity_configurations&);
  double prefactor() const;
  Process proc;
  Rng rng;
  Cuts cuts;
  Helicity_configurations hel_conf;
  bool should_precalculate_all_external_states;
  Event_data evt;
  BG_recursion bg;

  // Todo, either use vector of unweighter or allow the unweighter to have
  // multiple weight maxima
  std::vector<Unweighter> unweighter;
  bool me2_only;
  bool diagnostic_output_enabled;
  std::vector<Ptcl_num> active_neutral_gauge_bosons {PHOTON};
  std::unique_ptr<Event_writer> event_writer;

  PDF pdf;
  Integration_settings integration_settings;
  mutable double write_events_duration {0};
};

#endif
