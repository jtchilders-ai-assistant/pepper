#ifndef BG2_GENERATOR_H
#define BG2_GENERATOR_H

#include "config.h"
#include "cuts.h"
#include "event_data.h"
#include "event_writer.h"
#include "helicity_configurations.h"
#include "lhapdf_interface.h"
#include "math.h"
#include "process_group.h"
#include "recursion.h"
#include "rng.h"
#include "unweighter.h"
#include <memory>

struct Settings;
struct SM_parameters;

class Generator {
public:
  Generator(const Settings&, const SM_parameters&);
  ~Generator();
  void optimise();
  void setup_unweighting();
  MC_result generate_batches(int);
  const Event_data& event_data() const { return evt; }
  const BG_recursion& bg_recursion() const { return bg; }
  Flavour_process_group& process_group() { return proc_group; }
  Helicity_configurations& helicity_configurations() { return hel_conf; }

private:
  void perform_colour_sum(Event_data&, Helicity_configurations&);
  double prefactor() const;
  Flavour_process_group proc_group;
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
  Integration_settings integration_settings;
  mutable double write_events_duration {0};
};

#endif
