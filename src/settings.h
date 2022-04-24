#ifndef SETTINGS_H
#define SETTINGS_H

#include "helicity_configurations.h"
#include "print.h"
#include <string>
#include <unordered_map>

// user options (set to their default values)
struct Settings {
  Settings();
  void read(int argc, char** argv);
  std::string process {"d u -> d u"};
  std::string data_path {"."};
  int batch_size {1};
  int n_batches {1};
  Helicity_mode helicity_mode {Helicity_mode::sampling};
  std::string fixed_helicities;
  bool me2_only {false};
  bool dummy_colour_factors_allowed {false};
  bool msg_coloured {true};
  Msg::Verbosity msg_verbosity {Msg::verbosity};

private:
  int print_short_help_and_exit(int argc, char** argv);
};

#endif
