#ifndef BG2_SETTINGS_H
#define BG2_SETTINGS_H

#include "helicity_configurations.h"
#include "print.h"
#include <filesystem>
#include <memory>
#include <mini/ini.h>
#include <string>
#include <unordered_map>

// user options (set to their default values)
struct Settings {
  Settings();
  void read(int argc, char** argv);
  void write_resolved_settings();
  std::filesystem::path ini_path {"bg2.ini"};
  std::string process {"d u -> d u"};
  double e_cms {14000};
  std::string data_path {"."};
  int batch_size {1};
  int n_batches {1};
  Helicity_settings helicity_settings;
  bool me2_only {false};
  bool pdf_disabled {false};
  bool dummy_colour_factors_allowed {false};
  Msg::Colourfulness msg_colourfulness {Msg::colourfulness};
  Msg::Verbosity msg_verbosity {Msg::verbosity};
  int device_id {0};
  std::string event_output_path {""};
  bool event_output_disabled {false};
  bool zero_weight_event_output_enabled {false};
  bool unweighting_disabled {false};
  bool diagnostic_output_enabled {false};
  std::string ps_generator {"Rambo"};

  // PDF Settings
  std::string pdfset {"NNPDF30_nlo_as_0118"};
  int pdfmember {0};

private:
  std::shared_ptr<mINI::INIFile> ini_file;
  mINI::INIStructure ini_structure;
};

#endif
