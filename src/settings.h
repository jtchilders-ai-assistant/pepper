#ifndef BG2_SETTINGS_H
#define BG2_SETTINGS_H

#include "helicity_configurations.h"
#include "cuts.h"
#include "print.h"
#include <filesystem>
#include <memory>
#include <mini/ini.h>
#include <string>
#include <unordered_map>
#include <vector>

struct Integration_settings {
  int n_iter_phase_opt {10};
  int n_iter_phase_int {3};
  double n_nonzero_min_growth_factor_phase_opt {1.0};
  double n_nonzero_min_growth_factor_phase_int {1.0};
  double n_nonzero_min_phase_opt {10000.0};
  double n_nonzero_min_phase_int {10000.0};
  bool use_cached_results_if_possible {true};
  bool process_summing_phase_opt {false};
  bool process_summing_phase_int {false};
};

struct Apes_settings {
  int n_s_channels {1};
  int start_vegas_bins {20};
  int max_vegas_bins {200};
};

// user options (set to their default values)
struct Settings {

  Settings();
  void read(int argc, char** argv);
  void write_resolved_settings();
  std::filesystem::path ini_path {"bg2.ini"};

  // main settings
  std::vector<std::string> process_specs {"d u -> d u"};
  bool process_summing_enabled {false};
  std::string process {"d u -> d u"};
  int batch_size {1};
  int n_batches {1};
  Helicity_settings helicity_settings;
  Msg::Colourfulness msg_colourfulness {Msg::colourfulness};
  Msg::Verbosity msg_verbosity {Msg::verbosity};
  int device_id {0};

  // dev settings
  bool me2_only {false};
  bool dummy_colour_factors_allowed {false};
  bool diagnostic_output_enabled {false};

  // events settings
  std::string event_output_path {""};
  bool event_output_disabled {false};
  bool zero_weight_event_output_enabled {false};
  // TODO: I have accidentally removed the `-w' switch, it seems. Re-add this
  // and also add a corresponding ini file switch.
  bool unweighting_disabled {false};

  // phase-space settings
  Integration_settings integration;
  std::string ps_generator {"Rambo"};
  Apes_settings ps_generator_settings;

  // PDF settings
  bool pdf_disabled {false};
  std::string pdfset {"NNPDF30_nlo_as_0118"};
  int pdfmember {0};

  // selector settings
  detail::Cuts_data cuts;

  // other settings
  std::string data_path {"."};
  double e_cms {14000};

private:
  std::shared_ptr<mINI::INIFile> ini_file;
  mINI::INIStructure ini_structure;

};

#endif
